# Neural 3D Render (Scene Builder)

Scene Builder renders a 3D scene programmatically in Blender, then refines
every frame through SDXL + ControlNet (depth + canny). The Blender render
provides deterministic motion and locked geometry; the diffusion pass
paints on photorealistic surfaces.

This replaces the 12-GB-VRAM-blocked I2V engines (LTX-2.3, Hunyuan 1.5
class drift, Wan 2.2 14B OOM, VACE 1.3B ~30 min per 3 s clip) with a
~35 min pipeline for a 30 s reel.

## Stack

| Stage | Module | Default settings |
|-------|--------|------------------|
| Scene build | `blender_renderer.py` | 16 Cycles samples (preview quality), portrait 544×960 |
| Depth + normal AOV | Blender compositor | `_depth.png` + `_normal.png` siblings next to each RGB |
| Frame refine | `imagegen.neural_refine_frame` | SDXL + ControlNet depth (0.7) + canny (0.5), 25 steps, guidance 6.5, strength 0.5 |
| Temporal consistency | `imagegen.neural_refine_chunk` | `per_frame` default (fixed seed + strong CN); `animatediff` optional |
| Driver | `neural_render.py` | Progress buckets: Blender 0-30 %, Refine 30-90 %, Encode 90-100 % |
| API | `POST /api/v1/scene/render` | Pydantic `SceneRenderRequest` |
| UI | `web/components/panels/SceneBuilderPanel.tsx` | Template picker + R3F proxy viewport + per-scene presets |

## Prerequisites

- `pip install bpy==4.2.0` (~500 MB wheel, Python 3.11 win_amd64) — direct
  Blender API, no subprocess serialization. Fallback: install Blender 4.2
  as a system app and set `BLENDER_EXE`.
- ControlNet weights download lazily on first render: `diffusers/controlnet-depth-sdxl-1.0`
  (~5 GB) + `diffusers/controlnet-canny-sdxl-1.0` (~5 GB) + optional
  `guoyww/animatediff-motion-adapter-sdxl-beta` (~1.6 GB).
- 12 GB VRAM minimum; SDXL + 2 ControlNets fit with `enable_model_cpu_offload`.

## Scene spec

```json
{
  "duration": 3.0,
  "fps": 16,
  "resolution": [544, 960],
  "camera_track": [
    {"t": 0.0, "loc": [0, -5, 1.5], "target": [0, 0, 1], "fov": 45},
    {"t": 3.0, "loc": [3, -2, 2.2], "target": [0, 0, 1.5], "fov": 45}
  ],
  "objects": [
    {
      "name": "plane",
      "template": "paper_plane",
      "material": "paper_white",
      "keyframes": [
        {"t": 0.0, "loc": [0, 0, 1], "rot_euler": [0, 0, 0], "scale": [1, 1, 1]},
        {"t": 3.0, "loc": [2, 3, 2], "rot_euler": [0.1, 0, 0.5], "scale": [1, 1, 1]}
      ]
    }
  ],
  "lights": [
    {"kind": "sun", "loc": [3, -3, 10], "energy": 2.0, "color": [1, 0.75, 0.55]}
  ],
  "world_color": [0.02, 0.03, 0.06],
  "cycles_samples": 16,
  "engine": "CYCLES"
}
```

Templates (via `blender_renderer.list_templates`):
`paper_plane_city`, `forest_walk`, `product_shot`, `room_interior`. Each
can be loaded with overrides: `load_template("paper_plane_city", duration=4.0, fps=24)`.

## Object templates

Built-in primitives swap in for any `template` value:

| id | geometry | notes |
|----|----------|-------|
| `cube` / `box` | Cube | Default fallback for unknown ids |
| `plane` / `floor` | Plane | Use `scale=(10,10,1)` for a ground plane |
| `sphere` / `uv_sphere` | UV Sphere | |
| `cylinder` | Cylinder | |
| `paper_plane` | 3-sided cone | Cheap stand-in; swap for a real mesh via `asset_path` |
| `city_block` | 5×5 cube grid, random heights | Deterministic seed `42` |
| `tree_grove` | 12 cones scattered | Deterministic seed `7` |
| `room_shell` | Inverted cube (interior) | Flipped normals so walls receive light |

For custom meshes, set `asset_path` to a `.blend` / `.obj` / `.glb` file;
this is reserved and not yet wired into `_make_primitive`.

## API

### `POST /api/v1/scene/render`

```json
{
  "template": "paper_plane_city",
  "template_overrides": {"duration": 3.0},
  "prompt": "A paper plane gliding over a rainy neon city at dusk...",
  "negative_prompt": "low quality, blurry, watermark",
  "refine_strength": 0.5,
  "seed": 42,
  "steps": 25,
  "guidance_scale": 6.5,
  "cn_depth_scale": 0.7,
  "cn_canny_scale": 0.5,
  "temporal_mode": "per_frame",
  "chunk_size": 16,
  "chunk_overlap": 2
}
```

Returns a `JobResponse`; poll `/api/v1/jobs/{id}` for status. Final mp4
path lands in `result.video_path`.

### `GET /api/v1/scene/templates`

Returns `{"templates": [{"id", "description"}, ...]}`.

### `POST /api/v1/scene/preview`

Resolves `template` + `template_overrides` into a full `SceneSpec` dict
without running Blender or diffusers. UI uses this to draw the R3F
proxy viewport before you commit to a render.

## CLI quick start

```powershell
# Install bpy once
pip install bpy==4.2.0

# Render a 3 s paper plane reel to .mp\test_reel.mp4
python neural_render.py --template paper_plane_city `
    --prompt "paper plane over rainy neon city" `
    --duration 3 --w 544 --h 960 `
    --strength 0.5 --seed 42 `
    --out .mp\test_reel.mp4
```

## Temporal modes

### `per_frame` (default, robust)

- Fixed seed for every frame — same initial noise pattern frame-to-frame.
- Depth + canny ControlNet — composition locked by Blender geometry.
- Strength ≤ 0.5 — SDXL re-paints surfaces, doesn't move things.
- No AnimateDiff motion adapter required.

Reliable baseline. Flicker is low because the geometry is already stable.

### `animatediff` (experimental)

Uses `AnimateDiffSDXLPipeline` with the motion adapter and ControlNet.
Processes frames in `chunk_size` (default 16) batches with `chunk_overlap`
frames of continuation between chunks. Requires the motion adapter
weights and more VRAM.

Fallback is automatic — if the pipe fails to load, the panel surfaces
the error and the user can retry with `per_frame`.

## Testing

```powershell
pytest tests/test_blender_renderer.py tests/test_neural_refine.py tests/test_neural_render.py
```

All GPU-dependent and Blender-dependent paths are monkeypatched so these
run on CI without CUDA or a Blender install.

## Known limitations

1. Proxy meshes (`paper_plane`, `city_block`, `tree_grove`, `room_shell`)
   are deliberately low-detail — the neural refine pass is what gives the
   final look. For hero shots, provide a real mesh via `asset_path`.
2. AnimateDiff-SDXL beta can flicker at `strength > 0.5` or on scenes with
   fast camera moves. Lower the strength or stay on `per_frame`.
3. The R3F preview is a geometry-faithful proxy, not a Cycles render — it
   won't show emissive materials, HDRI lighting, or depth of field.
4. 12 GB VRAM is tight for SDXL + 2 ControlNets + AnimateDiff. If OOM,
   drop to `per_frame`, enable VAE tiling, or lower resolution.
