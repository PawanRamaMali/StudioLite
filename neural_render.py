"""
Neural 3D Render: Blender render -> ControlNet refine -> mp4.

End-to-end driver for the Scene Builder feature. The API server's
``_run_neural_render`` job runner calls ``generate_neural_render``; the
orchestration module itself has no FastAPI or job-registry dependency so
it can be used from CLI, tests, or notebooks.

Pipeline:

1. ``blender_renderer.render_subprocess`` writes RGB + depth + normal PNG
   sequences into ``work_dir/frames/``.
2. For each RGB frame, ``imagegen.neural_refine_frame`` (or the chunked
   ``neural_refine_chunk`` with AnimateDiff) produces a photoreal variant.
3. The refined PNG sequence is written to ``work_dir/refined/``.
4. ffmpeg encodes an mp4 at ``out_path``.

The refined frames use a fixed per-scene seed. Combined with the depth +
canny ControlNet conditioning, this keeps composition locked frame-to-frame
even in the baseline per-frame mode (no AnimateDiff motion adapter needed
for first-pass quality).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(ROOT_DIR, ".mp")


def _ffmpeg_png_sequence_to_mp4(
    frames_glob: str,
    out_mp4: str,
    fps: int,
    crf: int = 18,
    runner: Optional[Callable] = None,
) -> str:
    """Encode a PNG sequence into an h264 mp4. ``runner`` lets tests stub
    subprocess.run."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps),
        "-i", frames_glob,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "medium", "-crf", str(crf),
        out_mp4,
    ]
    (runner or subprocess.run)(cmd, check=True)
    return out_mp4


def _depth_sibling(rgb_path: str) -> Optional[str]:
    """Blender's compositor writes ``f_00001_depth.png`` next to
    ``f_00001.png``. Return the depth path if it exists, else None."""
    p = Path(rgb_path)
    cand = p.with_name(p.stem + "_depth.png")
    return str(cand) if cand.exists() else None


def _mask_sibling(rgb_path: str) -> Optional[str]:
    """Hero mask companion. White where the hero object(s) are visible, black
    elsewhere. Returned only if the file exists AND actually contains any
    hero pixels — an all-black mask means no hero in the scene and we skip
    the composite entirely so the refined pixels flow through unchanged."""
    p = Path(rgb_path)
    cand = p.with_name(p.stem + "_mask.png")
    if not cand.exists():
        return None
    try:
        from PIL import Image
        import numpy as np
        if np.asarray(Image.open(cand).convert("L")).max() == 0:
            return None
    except Exception:
        pass
    return str(cand)


def _composite_hero_mask(raw_path: str, refined_img, mask_path: str,
                         close_px: int = 9, feather_px: int = 3,
                         blur_px: int = 2, raw_weight: float = 0.65):
    """Blend the raw Blender pixels over the SDXL-refined image inside the
    hero mask. The Blender IDMask pass is stippled (per-sample hit test with
    coincident mesh faces → pinholes inside the hero silhouette), so we:
      1. binarize to kill grey/antialiased pixels,
      2. morphologically close by `close_px` (max-filter then min-filter) to
         fill interior holes without growing the silhouette,
      3. dilate by `feather_px` to cover the outer silhouette after resize,
      4. Gaussian-blur by `blur_px` to feather the seam.
    Inside the mask, output = raw_weight·raw + (1-raw_weight)·refined. Keeping
    raw_weight at 0.75 locks the hero's shape/color but lets 25% of SDXL's
    atmospheric treatment (haze, rim light, neon bounce, rain streaks) bleed
    onto the hero so it reads as living in the scene instead of pasted on.
    Returns a new PIL.Image the same size as `refined_img`."""
    from PIL import Image, ImageFilter
    import numpy as np
    try:
        raw = Image.open(raw_path).convert("RGB").resize(refined_img.size,
                                                         Image.LANCZOS)
        mask = Image.open(mask_path).convert("L").resize(refined_img.size,
                                                         Image.NEAREST)
        # 1. Binarize — a grey sample from Cycles IDMask antialiasing/dither
        #    turns into either full-in (hero wins) or full-out (refined wins).
        mask = mask.point(lambda v: 255 if v > 32 else 0)
        # 2. Morphological close: dilate then erode. Fills interior pinholes
        #    without inflating the silhouette.
        if close_px > 0:
            k = 2 * close_px + 1
            mask = mask.filter(ImageFilter.MaxFilter(k))
            mask = mask.filter(ImageFilter.MinFilter(k))
        # 3. Edge dilate so the silhouette's outer anti-alias zone stays
        #    covered by raw, instead of leaking refined pixels onto the hero
        #    outline.
        if feather_px > 0:
            k = 2 * feather_px + 1
            mask = mask.filter(ImageFilter.MaxFilter(k))
        # 4. Blur to feather the edge so the raw/refined seam is smooth.
        if blur_px > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_px))
        m = (np.asarray(mask).astype("float32") / 255.0)[..., None]
        raw_arr = np.asarray(raw).astype("float32")
        ref_arr = np.asarray(refined_img.convert("RGB")).astype("float32")

        # Env color bounce: sample the SDXL-refined pixels in a RING around
        # the hero mask (dilated by 40 px, minus the hero itself), average
        # the colour, and push the raw hero pixels 25% toward it. Kills the
        # "cold white plane against warm orange street" mismatch that made
        # the plane read as a sticker in v5–v12. Uses PIL max-filter so no
        # scipy dependency.
        bounce_ring = (mask.filter(ImageFilter.MaxFilter(81))
                           .point(lambda v: 255 if v > 32 else 0))
        hero_solid = mask.point(lambda v: 255 if v > 32 else 0)
        ring = np.asarray(bounce_ring).astype("float32") / 255.0
        hero_m = np.asarray(hero_solid).astype("float32") / 255.0
        rim_mask = (ring > 0.5) & (hero_m < 0.5)
        if rim_mask.sum() > 200 and hero_m.sum() > 200:
            target = ref_arr[rim_mask].mean(axis=0)              # (3,)
            current = raw_arr[hero_m > 0.5].mean(axis=0)         # (3,)
            shift = (target - current) * 0.25                    # 25% pull
            raw_arr = raw_arr + shift[None, None, :]

        # Inside mask: raw_weight raw + (1-raw_weight) refined → hero keeps
        # its shape/color but the SDXL atmospheric treatment bleeds through
        # so it reads as scene-integrated.
        hero_blend = raw_arr * raw_weight + ref_arr * (1.0 - raw_weight)
        out = hero_blend * m + ref_arr * (1.0 - m)
        return Image.fromarray(out.clip(0, 255).astype("uint8"))
    except Exception as e:
        logger.warning("hero-mask composite failed (%s); using refined as-is", e)
        return refined_img


def generate_neural_render(
    scene_spec: dict,
    prompt: str,
    negative_prompt: str = "",
    style_ref_path: Optional[str] = None,       # reserved for IP-Adapter wiring
    refine_strength: float = 0.5,
    seed: Optional[int] = 42,
    steps: int = 25,
    guidance_scale: float = 6.5,
    cn_depth_scale: float = 0.7,
    cn_canny_scale: float = 0.5,
    temporal_mode: str = "per_frame",
    chunk_size: int = 16,
    chunk_overlap: int = 2,
    work_dir: Optional[str] = None,
    out_path: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    # Injection points for tests and alternate impls.
    _renderer=None,       # callable(spec, out_dir, progress_cb) -> list[str]
    _refiner=None,        # callable(frames, **kw) -> list[PIL.Image]
    _encoder=None,        # callable(frames_glob, out_mp4, fps) -> path
) -> str:
    """Full Blender-render + SDXL-refine + mp4 encode pipeline.

    Returns the absolute path to the encoded mp4.

    Progress buckets (percent of overall job):
    - 0-30: Blender render
    - 30-90: SDXL refine
    - 90-100: ffmpeg encode
    """
    # Lazy imports: these modules pull in heavy deps (torch, diffusers).
    # imagegen is deferred further, down to the one place it is used.
    import blender_renderer as br

    spec = br.SceneSpec.from_dict(scene_spec)
    work_dir = work_dir or os.path.join(OUTPUT_DIR, f"neural_render_{os.getpid()}_work")
    frames_dir = os.path.join(work_dir, "frames")
    refined_dir = os.path.join(work_dir, "refined")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(refined_dir, exist_ok=True)

    if out_path is None:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(OUTPUT_DIR, f"neural_render_{Path(work_dir).name}.mp4")

    # ----- 1. Blender render -----
    def render_cb(cur, total, msg):
        if progress_callback:
            progress_callback(int(cur / total * 30), 100, f"Blender: {msg}")

    renderer = _renderer or br.render_subprocess
    rgb_frames = renderer(spec, frames_dir, progress_callback=render_cb)
    if not rgb_frames:
        raise RuntimeError("Blender produced no frames")

    # ----- 2. Build frame dicts for refine -----
    frame_dicts = [
        {"rgb": p, "depth": _depth_sibling(p)}
        for p in rgb_frames
    ]

    # ----- 3. SDXL refine -----
    def refine_cb(i, n, msg):
        if progress_callback:
            progress_callback(30 + int(i / max(n, 1) * 60), 100, f"Refine: {msg}")

    if _refiner is None:
        # Only the default refiner needs imagegen, and imagegen imports
        # torch at module load. A caller that injects its own refiner (the
        # tests, and any alternate impl) must not be made to install the
        # whole inference stack to get here.
        import imagegen
        refiner = imagegen.neural_refine_chunk
    else:
        refiner = _refiner
    refined_imgs = refiner(
        frame_dicts,
        prompt=prompt,
        negative_prompt=negative_prompt,
        strength=refine_strength,
        seed=seed,
        cn_depth_scale=cn_depth_scale,
        cn_canny_scale=cn_canny_scale,
        steps=steps,
        guidance_scale=guidance_scale,
        chunk_size=chunk_size,
        overlap=chunk_overlap,
        temporal_mode=temporal_mode,
        progress_callback=refine_cb,
    )

    # ----- 4. Write refined PNG sequence (with hero-mask composite) -----
    # For each refined frame, if Blender wrote a non-empty hero mask, blend
    # the raw Blender pixels back over the refined image inside that mask.
    # That keeps SDXL from recoloring, repositioning, or duplicating the hero
    # (the "teal / pink paper plane, two of them" failure the first renders
    # showed) while still letting the refine pass resurface everything else.
    for i, img in enumerate(refined_imgs, start=1):
        raw_path = rgb_frames[i - 1] if i - 1 < len(rgb_frames) else None
        mask_path = _mask_sibling(raw_path) if raw_path else None
        if mask_path and raw_path:
            img = _composite_hero_mask(raw_path, img, mask_path)
        img.save(os.path.join(refined_dir, f"r_{i:05d}.png"))

    # ----- 5. ffmpeg encode -----
    if progress_callback:
        progress_callback(90, 100, "Encoding mp4")
    frames_glob = os.path.join(refined_dir, "r_%05d.png")
    encoder = _encoder or _ffmpeg_png_sequence_to_mp4
    encoder(frames_glob, out_path, fps=spec.fps)

    if progress_callback:
        progress_callback(100, 100, "Done")
    return out_path


# ---------------------------------------------------------------------------
# Tiny CLI for manual testing
# ---------------------------------------------------------------------------

def _cli():
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="paper_plane_city")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--neg", default="low quality, blurry, watermark")
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--w", type=int, default=544)
    ap.add_argument("--h", type=int, default=960)
    ap.add_argument("--strength", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import blender_renderer as br
    spec = br.load_template(
        args.template, duration=args.duration, fps=args.fps,
        resolution=(args.w, args.h),
    )
    out = generate_neural_render(
        scene_spec=spec.to_dict(),
        prompt=args.prompt,
        negative_prompt=args.neg,
        refine_strength=args.strength,
        seed=args.seed,
        out_path=args.out,
        progress_callback=lambda c, t, m: print(f"[{c:3d}/{t}] {m}"),
    )
    print(f"ok: {out}")


if __name__ == "__main__":
    _cli()
