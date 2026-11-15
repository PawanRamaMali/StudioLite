"""
Blender scene renderer for the Neural 3D Render pipeline.

Renders a ``SceneSpec`` (declarative JSON) into a directory of PNG frames
plus matching depth and normal AOV passes, which later get fed to
``imagegen.neural_refine_chunk`` for photorealistic refinement.

Three usage modes:

1. As a library imported by the API server. ``SceneSpec``, template factories,
   and validation work without bpy installed. Rendering raises if bpy is
   unavailable.
2. As a subprocess invoked by ``render_subprocess`` — imports bpy in a
   separate Python process, prints ``PROGRESS k/n`` to stdout so the caller
   can stream progress, and isolates bpy from the diffusers GPU state.
3. As the entry point of a headless Blender call:
   ``blender --background --python blender_renderer.py -- --spec spec.json
   --out out_dir`` — same as (2) but uses a system-wide Blender install when
   the pip ``bpy`` wheel is missing.

The subprocess pattern is what the API uses in production — it means the
server never imports bpy, so a Blender crash can't take the server down.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
_ASSETS_DIR = os.path.join(ROOT_DIR, ".blender_assets")


def _hdri_path(slug: str, res: str = "2k") -> Optional[str]:
    """Absolute path to a cached Poly Haven HDRI, or None if not downloaded."""
    p = os.path.join(_ASSETS_DIR, "hdris", slug, f"{slug}_{res}.hdr")
    return p if os.path.isfile(p) else None


def _model_path(slug: str, res: str = "1k") -> Optional[str]:
    """Absolute path to a cached Poly Haven model, or None if missing.

    Prefers .gltf (best Blender script support), falls back through
    .glb → .fbx → .blend for assets Poly Haven didn't publish as gltf.
    """
    for fname in (
        f"{slug}_{res}.gltf", f"{slug}.gltf", f"{slug}.glb",
        f"{slug}_{res}.fbx", f"{slug}.fbx",
        f"{slug}_{res}.blend", f"{slug}.blend",
    ):
        p = os.path.join(_ASSETS_DIR, "models", slug, fname)
        if os.path.isfile(p):
            return p
    return None

# ---------------------------------------------------------------------------
# Scene spec dataclasses
# ---------------------------------------------------------------------------

Vec3 = Tuple[float, float, float]


@dataclass
class CameraKeyframe:
    t: float                # seconds
    loc: Vec3 = (0.0, -6.0, 2.0)
    target: Vec3 = (0.0, 0.0, 1.0)
    fov: float = 50.0       # vertical FoV in degrees
    focus_distance: float = 0.0  # 0 = no DoF


@dataclass
class ObjectKeyframe:
    t: float
    loc: Vec3 = (0.0, 0.0, 0.0)
    rot_euler: Vec3 = (0.0, 0.0, 0.0)  # radians
    scale: Vec3 = (1.0, 1.0, 1.0)


@dataclass
class SceneObject:
    name: str
    template: str                               # primitive or asset key
    material: str = "principled_white"
    keyframes: List[ObjectKeyframe] = field(default_factory=list)
    # When template is "mesh_from_file": path to a .blend / .obj / .glb
    asset_path: Optional[str] = None
    # When True, this object is flagged as the scene's "hero" asset: its
    # Blender `pass_index` is set so the compositor can emit a per-frame
    # white-on-black mask (`f_#####_mask.png`) next to the RGB. The neural
    # refine pass then composites the raw Blender pixels back over the
    # refined image inside that mask, so SDXL can't re-paint the hero
    # into a different color, pose, or duplicate it elsewhere. Multiple
    # hero objects share the same mask (all drawn white).
    hero: bool = False


@dataclass
class Light:
    kind: str = "sun"                           # sun | point | spot | area
    loc: Vec3 = (5.0, 5.0, 10.0)
    rot_euler: Vec3 = (0.0, 0.0, 0.0)
    energy: float = 5.0
    color: Vec3 = (1.0, 1.0, 1.0)
    size: float = 1.0                           # area/spot radius


@dataclass
class SceneSpec:
    """Declarative 3D scene description.

    Serialises cleanly to JSON for the subprocess worker and for the UI's
    live preview. Every unit is SI (metres, seconds, degrees for FoV, radians
    for rotations because that's what Blender uses internally).
    """
    duration: float = 3.0
    fps: int = 16
    resolution: Tuple[int, int] = (544, 960)
    camera_track: List[CameraKeyframe] = field(default_factory=list)
    objects: List[SceneObject] = field(default_factory=list)
    lights: List[Light] = field(default_factory=list)
    hdri: Optional[str] = None                  # absolute path
    world_color: Vec3 = (0.02, 0.02, 0.03)
    cycles_samples: int = 16                    # preview quality
    engine: str = "CYCLES"                      # CYCLES | BLENDER_EEVEE_NEXT
    denoiser: str = "OPENIMAGEDENOISE"
    # Sky setup: "color" (flat world_color), "sky_dusk", "sky_night",
    # "sky_golden_hour", "sky_overcast", "studio_white". The procedural
    # options build a Nishita sky via the world shader tree.
    sky: str = "color"
    # Volumetric density in the world medium. 0 = none. ~0.02 = subtle haze.
    world_volume_density: float = 0.0
    world_volume_color: Vec3 = (0.9, 0.93, 1.0)
    # Film exposure stops (+ brightens, - darkens). Applied as
    # `scene.view_settings.exposure`. Templates with heavy world volume or
    # a deliberately low sun can set this +1..+2.
    exposure: float = 0.0
    # Tone-mapping view transform. "AgX" is Blender 4.x's modern default with
    # better hue preservation in highlights and the single biggest fix for
    # the "plasticine CG" look. "Filmic" is the legacy option; "Standard" is
    # linear sRGB (no tonemap). Switching to AgX is Tier 1 realism change #1.
    view_transform: str = "AgX"
    # AgX "Look" preset: "AgX - Base Contrast" (neutral), "AgX - Punchy"
    # (narrative pop), "None" (flat for downstream LUT grading). When the
    # view transform is Filmic/Standard this falls back to "None".
    look: str = "AgX - Base Contrast"
    # Depth of field. When focus_target is a named object in the scene, its
    # location is used as the focus distance (follows motion automatically).
    # Full-frame 36mm sensor with a cinematic f/2.8 by default.
    dof_fstop: float = 2.8
    dof_focus_target: Optional[str] = None  # object name, or None = disable DoF
    dof_sensor_width: float = 36.0  # mm; full-frame 35mm
    # Motion blur shutter angle (fraction of frame time). 0.25 is a half-
    # film-standard at our 16fps: the full 0.5 (180°) that film uses at 24fps
    # over-smears at our lower frame rate because each frame covers 50% more
    # wall-clock time. 0.25 keeps the "photographed motion" feel without
    # smearing fast subject movements into illegibility.
    motion_blur_shutter: float = 0.25
    # Compositor bloom: enables the Glare FOG_GLOW pass on the final image.
    # size=7, mix=-0.85 is the research consensus for subtle highlight bloom.
    bloom: bool = True
    bloom_size: int = 7
    bloom_threshold: float = 1.0
    bloom_mix: float = -0.85

    # ---------- serialisation ----------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SceneSpec":
        spec = cls()
        for k, v in data.items():
            if not hasattr(spec, k):
                continue
            if k == "camera_track":
                spec.camera_track = [CameraKeyframe(**kf) for kf in v]
            elif k == "objects":
                spec.objects = [
                    SceneObject(
                        **{kk: vv for kk, vv in obj.items() if kk != "keyframes"},
                        keyframes=[ObjectKeyframe(**kf) for kf in obj.get("keyframes", [])],
                    )
                    for obj in v
                ]
            elif k == "lights":
                spec.lights = [Light(**lt) for lt in v]
            elif k == "resolution":
                spec.resolution = tuple(v)
            else:
                setattr(spec, k, v)
        return spec

    @property
    def num_frames(self) -> int:
        return max(1, int(round(self.duration * self.fps)))


# ---------------------------------------------------------------------------
# Template registry
# ---------------------------------------------------------------------------

def _city_street_object(name: str = "street", y_center: float = 4.0,
                        scale=(14.0, 18.0, 1.0)) -> SceneObject:
    """Helper: shared wet-asphalt street for every city shot."""
    return SceneObject(
        name=name, template="plane", material="asphalt_wet",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, y_center, 0), scale=scale)],
    )


def _city_block_objects(prefix: str) -> List[SceneObject]:
    """Three city_block instances with distinct names so each shot's skyline
    looks different. `prefix` seeds the per-block name; different prefixes
    across shots produce visually distinct arrangements."""
    return [
        SceneObject(
            name=f"{prefix}_north", template="city_block", material="concrete",
            keyframes=[ObjectKeyframe(t=0.0, loc=(0, 18, 0))],
        ),
        SceneObject(
            name=f"{prefix}_left", template="city_block", material="concrete",
            keyframes=[ObjectKeyframe(t=0.0, loc=(-16, 10, 0),
                                       rot_euler=(0, 0, math.pi / 2))],
        ),
        SceneObject(
            name=f"{prefix}_right", template="city_block", material="concrete",
            keyframes=[ObjectKeyframe(t=0.0, loc=(16, 10, 0),
                                       rot_euler=(0, 0, -math.pi / 2))],
        ),
    ]


def _city_lights() -> List[Light]:
    """Shared lighting rig for the city shots: warm dusk sun from camera
    right, cool overhead fill, magenta billboard kicker. Tuned for Filmic
    view transform (default) which rolls off building highlights nicely
    while preserving the emissive window spill."""
    return [
        Light(kind="sun", loc=(12, 8, 8), rot_euler=(1.0, 0.0, -0.9),
              energy=4.5, color=(1.0, 0.72, 0.42)),
        Light(kind="area", loc=(0, 10, 18),
              rot_euler=(0, 0, 0),
              energy=450.0, size=20.0, color=(0.55, 0.68, 1.0)),
        Light(kind="area", loc=(10, 10, 6),
              rot_euler=(1.4, 0, -1.2),
              energy=300.0, size=5.0, color=(1.0, 0.35, 0.65)),
    ]


# Flat dusk sky colour, bright enough to read through Filmic's log encoding
# so the top of a city flyby frame doesn't go pitch black. Hits display grey
# ~0.4 after Filmic, which is the right value for "deep blue dusk sky above".
_CITY_SKY_COLOR: Vec3 = (0.6, 0.72, 1.1)


def _city_neon_accents(prefix: str) -> List[SceneObject]:
    """Hero neon signs for the city shots, parented into the frame."""
    return [
        SceneObject(
            name=f"{prefix}_neon_cyan", template="neon_sign",
            material="emissive_cyan",
            keyframes=[ObjectKeyframe(t=0.0, loc=(5.0, 9.0, 4.5),
                                       rot_euler=(math.pi / 2, 0, -math.pi / 2),
                                       scale=(1.5, 0.08, 0.4))],
        ),
        SceneObject(
            name=f"{prefix}_neon_warm", template="neon_sign",
            material="emissive_amber",
            keyframes=[ObjectKeyframe(t=0.0, loc=(-5.0, 11.0, 3.2),
                                       rot_euler=(math.pi / 2, 0, math.pi / 2),
                                       scale=(1.2, 0.08, 0.3))],
        ),
    ]


def _tpl_city_establish(**kw) -> SceneSpec:
    """Shot 1 of the city reel: ground-level wide establishing shot. The
    camera sits low and pulled far back so the whole urban canyon reads;
    the paper plane enters from frame-left and tracks diagonally through
    the mid-ground."""
    duration = kw.get("duration", 6.0)
    objects = [
        SceneObject(
            name="plane", template="paper_plane", material="paper_white", hero=True,
            keyframes=[
                ObjectKeyframe(t=0.0, loc=(-7.0, 0.0, 3.5),
                               rot_euler=(0.0, 0.0, -0.6), scale=(0.8,)*3),
                ObjectKeyframe(t=duration * 0.5, loc=(-2.0, 5.0, 4.2),
                               rot_euler=(0.1, 0.0, -0.3), scale=(0.8,)*3),
                ObjectKeyframe(t=duration, loc=(4.0, 10.0, 5.0),
                               rot_euler=(0.15, 0.0, 0.0), scale=(0.8,)*3),
            ],
        ),
        _city_street_object(),
    ] + _city_block_objects("estA") + _city_neon_accents("estA")
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Low wide push-in along the avenue
            CameraKeyframe(t=0.0, loc=(0.0, -16.0, 2.5),
                           target=(-1.0, 8.0, 4.0), fov=58.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.5, -12.0, 2.8),
                           target=(0.0, 10.0, 4.5), fov=55.0),
            CameraKeyframe(t=duration, loc=(1.5, -8.0, 3.2),
                           target=(1.5, 12.0, 5.0), fov=52.0),
        ],
        objects=objects,
        lights=_city_lights(),
        sky="color",
        world_color=_CITY_SKY_COLOR,
        world_volume_density=0.008,
        world_volume_color=(0.75, 0.82, 1.0),
        cycles_samples=kw.get("cycles_samples", 48),
    )


def _tpl_city_track(**kw) -> SceneSpec:
    """Shot 2 of the city reel: low tracking shot following the plane as
    it weaves between skyscrapers. Different block seeds (prefix `trk`)
    so the skyline is distinct from the establishing shot."""
    duration = kw.get("duration", 6.0)
    # Plane arcs through the middle of the frame
    plane_kfs = [
        ObjectKeyframe(t=0.0, loc=(-2.0, -4.0, 3.0),
                       rot_euler=(0.0, 0.0, 0.5), scale=(0.8,)*3),
        ObjectKeyframe(t=duration * 0.5, loc=(0.0, 2.0, 4.0),
                       rot_euler=(0.1, 0.0, 0.3), scale=(0.8,)*3),
        ObjectKeyframe(t=duration, loc=(2.0, 8.0, 5.0),
                       rot_euler=(0.15, 0.0, 0.1), scale=(0.8,)*3),
    ]
    objects = [
        SceneObject(name="plane", template="paper_plane", hero=True,
                    material="paper_white", keyframes=plane_kfs),
        _city_street_object(),
    ] + _city_block_objects("trk") + _city_neon_accents("trk")
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        # Camera trails the plane, framing it low-centre; buildings blur past
        camera_track=[
            CameraKeyframe(t=0.0, loc=(-4.5, -8.0, 3.5),
                           target=(-2.0, -4.0, 3.0), fov=60.0),
            CameraKeyframe(t=duration * 0.5, loc=(-2.0, -2.0, 4.5),
                           target=(0.0, 2.0, 4.0), fov=58.0),
            CameraKeyframe(t=duration, loc=(1.0, 4.0, 5.5),
                           target=(2.0, 8.0, 5.0), fov=56.0),
        ],
        objects=objects,
        lights=_city_lights(),
        sky="color",
        world_color=_CITY_SKY_COLOR,
        world_volume_density=0.01,   # a little more haze for speed feel
        world_volume_color=(0.75, 0.82, 1.0),
        cycles_samples=kw.get("cycles_samples", 48),
    )


def _tpl_city_overhead(**kw) -> SceneSpec:
    """Shot 4 of the city reel: high-angle drone shot looking down. The
    plane reads as a bright paper silhouette over a sprawl of lit windows
    and wet streets below. Third distinct city seed (prefix `oh`)."""
    duration = kw.get("duration", 6.0)
    plane_kfs = [
        ObjectKeyframe(t=0.0, loc=(-6.0, 0.0, 5.0),
                       rot_euler=(0.0, 0.0, 0.2), scale=(1.0,)*3),
        ObjectKeyframe(t=duration * 0.5, loc=(-2.0, 6.0, 5.5),
                       rot_euler=(0.1, 0.0, 0.4), scale=(1.0,)*3),
        ObjectKeyframe(t=duration, loc=(2.0, 12.0, 6.0),
                       rot_euler=(0.15, 0.0, 0.6), scale=(1.0,)*3),
    ]
    objects = [
        SceneObject(name="plane", template="paper_plane", hero=True,
                    material="paper_white", keyframes=plane_kfs),
        _city_street_object(y_center=6.0, scale=(18.0, 22.0, 1.0)),
    ] + _city_block_objects("oh") + _city_neon_accents("oh")
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        # Drone pull-back: from high over the north block rotating behind
        camera_track=[
            CameraKeyframe(t=0.0, loc=(2.0, 5.0, 16.0),
                           target=(-2.0, 4.0, 4.0), fov=65.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.0, 0.0, 18.0),
                           target=(0.0, 7.0, 4.0), fov=62.0),
            CameraKeyframe(t=duration, loc=(-2.5, -5.0, 20.0),
                           target=(2.0, 10.0, 4.0), fov=58.0),
        ],
        objects=objects,
        lights=_city_lights(),
        sky="color",
        world_color=_CITY_SKY_COLOR,
        world_volume_density=0.012,
        world_volume_color=(0.75, 0.82, 1.0),
        cycles_samples=kw.get("cycles_samples", 48),
    )


def _tpl_paper_plane_city(**kw) -> SceneSpec:
    """Paper plane gliding over a rainy neon cityscape at dusk.

    Composition: wet asphalt plaza in the foreground, two blocks of
    detailed buildings (tall/midrise/glass) framing the shot, scattered
    neon signs, a row of streetlamps lining each side of the avenue,
    world-level haze so neon spills bloom and sun rays stay soft."""
    duration = kw.get("duration", 3.0)
    objects = [
        # Paper plane — arcs across the frame
        SceneObject(
            name="plane",
            template="paper_plane",
            material="paper_white",
            hero=True,
            # Medium tracking shot: plane arcs LEFT→RIGHT across the frame
            # at MID-ALTITUDE (Z=4.5-5.5): above the streetlamp heads (~3m)
            # and below the rooftops (~8m). This "clear-air corridor" was
            # unreachable at street level (merged with lamps v7-v13) and at
            # sky level (merged with rooftops v3-v6). The horizontal arc is
            # ~6 units wide so the plane clearly crosses the frame rather
            # than hovering in place.
            keyframes=[
                ObjectKeyframe(t=0.0, loc=(-3.0, 3.0, 4.5),
                               rot_euler=(0.08, 0.18, 0.0),
                               scale=(1.3, 1.3, 1.3)),
                ObjectKeyframe(t=duration * 0.5, loc=(0.0, 6.0, 5.0),
                               rot_euler=(0.05, 0.0, 0.0),
                               scale=(1.3, 1.3, 1.3)),
                ObjectKeyframe(t=duration, loc=(3.0, 9.0, 5.5),
                               rot_euler=(0.02, -0.18, 0.0),
                               scale=(1.3, 1.3, 1.3)),
            ],
        ),
        # Wet-asphalt plaza + street
        SceneObject(
            name="street",
            template="plane",
            material="asphalt_wet",
            keyframes=[ObjectKeyframe(t=0.0, loc=(0, 4, 0),
                                       scale=(14.0, 18.0, 1.0))],
        ),
        # North block (the main wall of buildings the camera flies toward)
        SceneObject(
            name="block_north",
            template="city_block",
            material="concrete",  # recursed to children; buildings have their own
            keyframes=[ObjectKeyframe(t=0.0, loc=(0, 18, 0))],
        ),
        # Side blocks to the left and right so the avenue reads properly
        SceneObject(
            name="block_left",
            template="city_block",
            material="concrete",
            keyframes=[ObjectKeyframe(t=0.0, loc=(-16, 10, 0),
                                       rot_euler=(0, 0, math.pi / 2))],
        ),
        SceneObject(
            name="block_right",
            template="city_block",
            material="concrete",
            keyframes=[ObjectKeyframe(t=0.0, loc=(16, 10, 0),
                                       rot_euler=(0, 0, -math.pi / 2))],
        ),
        # Hero neon on the right-side building face — not blocking the camera
        SceneObject(
            name="hero_neon",
            template="neon_sign",
            material="emissive_cyan",
            keyframes=[ObjectKeyframe(t=0.0, loc=(5.0, 9.0, 4.5),
                                       rot_euler=(math.pi / 2, 0, -math.pi / 2),
                                       scale=(1.5, 0.08, 0.4))],
        ),
        # A second warm sign on the left building for colour variety
        SceneObject(
            name="hero_neon_warm",
            template="neon_sign",
            material="emissive_amber",
            keyframes=[ObjectKeyframe(t=0.0, loc=(-5.0, 11.0, 3.2),
                                       rot_euler=(math.pi / 2, 0, math.pi / 2),
                                       scale=(1.2, 0.08, 0.3))],
        ),
        # Atmospheric haze comes from world_volume_density below — no mesh.
    ]
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Camera tracks the plane in its mid-altitude corridor from
            # ~3m camera height (pedestrian eye-line). Looking UP slightly
            # at the plane gives it sky backdrop and wet-asphalt reflection
            # beneath — two scene elements that read "flying" rather than
            # "street fixture".
            CameraKeyframe(t=0.0, loc=(-2.0, -4.0, 3.0),
                           target=(-3.0, 3.0, 4.5), fov=46.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.0, -1.0, 3.2),
                           target=(0.0, 6.0, 5.0), fov=46.0),
            CameraKeyframe(t=duration, loc=(2.0, 2.0, 3.4),
                           target=(3.0, 9.0, 5.5), fov=46.0),
        ],
        objects=objects,
        lights=[
            # Dusk sun — low and warm, grazes the right-side block
            Light(kind="sun", loc=(12, 8, 8), rot_euler=(1.0, 0.0, -0.9),
                  energy=3.5, color=(1.0, 0.72, 0.42)),
            # Cold ambient fill from the sky
            Light(kind="area", loc=(0, 10, 15),
                  rot_euler=(0, 0, 0),
                  energy=350.0, size=15.0, color=(0.55, 0.68, 1.0)),
            # Magenta kicker from the right side (feels like billboard spill)
            Light(kind="area", loc=(10, 10, 6),
                  rot_euler=(1.4, 0, -1.2),
                  energy=250.0, size=5.0, color=(1.0, 0.35, 0.65)),
        ],
        sky="sky_dusk",
        world_color=(0.02, 0.03, 0.06),
        world_volume_density=0.012,
        world_volume_color=(0.75, 0.82, 1.0),
        cycles_samples=kw.get("cycles_samples", 48),
        # DoF focus-pulls to the plane: plane stays sharp, city falls into
        # bokeh. Zero render cost (ray-bending, not samples). Finally gives
        # the hero visual priority instead of fighting every background edge
        # for attention.
        dof_focus_target="plane",
        # AgX Punchy pushes shadows deeper and lifts neon saturation — the
        # exact mood shift needed for rainy-dusk; free vs. Base Contrast.
        look="AgX - Punchy",
    )


def _tpl_paper_plane_sky(**kw) -> SceneSpec:
    """Paper plane gliding across a cloudy sunset sky — no architecture.

    The deliberate contrast to paper_plane_city: nothing in the scene for
    SDXL to re-interpret the plane silhouette as. Sky background only, with
    a soft cloud layer and low warm sun as the only environment cues. The
    hero plane has freedom to just read as "a paper plane in flight"."""
    duration = kw.get("duration", 3.0)
    objects = [
        # Paper plane — arcs L→R across the sky, catching warm sunset on top
        # surface. Scale 1.6 so it's a bigger silhouette against the sky
        # (no architecture to compete with means we can let it fill more
        # frame without reading as pasted).
        SceneObject(
            name="plane",
            template="paper_plane",
            material="paper_white",
            hero=True,
            keyframes=[
                ObjectKeyframe(t=0.0, loc=(-4.0, 2.0, 5.0),
                               rot_euler=(0.08, 0.22, 0.0),
                               scale=(1.6, 1.6, 1.6)),
                ObjectKeyframe(t=duration * 0.5, loc=(0.0, 4.5, 5.6),
                               rot_euler=(0.04, 0.0, 0.0),
                               scale=(1.6, 1.6, 1.6)),
                ObjectKeyframe(t=duration, loc=(4.0, 7.0, 6.2),
                               rot_euler=(0.0, -0.22, 0.0),
                               scale=(1.6, 1.6, 1.6)),
            ],
        ),
        # Low cloud bank below the plane's flight path — gives depth cue
        # and a sense of altitude without putting anything in front of the
        # plane. Mist-volume template renders as a soft fluffy cloud layer.
        SceneObject(
            name="cloud_bank",
            template="mist_volume",
            material="mist_volume",
            keyframes=[ObjectKeyframe(t=0.0, loc=(0, 6, 1.5),
                                       scale=(2.5, 3.0, 0.4))],
        ),
    ]
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Camera tracks the plane with sky-only backdrop. Low camera,
            # pointing up and slightly ahead, so the plane silhouettes
            # against sky — never against clouds, never against anything
            # architectural.
            CameraKeyframe(t=0.0, loc=(-2.0, -3.0, 3.5),
                           target=(-4.0, 2.0, 5.0), fov=50.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.0, -1.0, 3.8),
                           target=(0.0, 4.5, 5.6), fov=50.0),
            CameraKeyframe(t=duration, loc=(2.0, 1.0, 4.1),
                           target=(4.0, 7.0, 6.2), fov=50.0),
        ],
        lights=[
            # Strong warm sun — v17 showed sun energy 4.5 wasn't enough to
            # rim-light the hero plane; this is tuned for AgX Punchy which
            # crushes shadows hard.
            Light(kind="sun", loc=(8, 4, 3), rot_euler=(1.2, 0.0, -1.0),
                  energy=10.0, color=(1.0, 0.72, 0.42)),
            # Big bright sky-dome fill: the plane's shadow side gets lifted
            # by this; v17 at 180 produced an invisible plane.
            Light(kind="area", loc=(0, 0, 20),
                  rot_euler=(0, 0, 0),
                  energy=900.0, size=25.0, color=(0.60, 0.75, 1.0)),
        ],
        # Nishita dusk sky at strength 4.5 is bright enough to survive AgX
        # Punchy without going to black (v17 used golden_hour at 1.8 which
        # crushed to pure black). The same preset that makes the city
        # template look lit.
        sky="sky_dusk",
        # Lighter world_color as fallback — if the sky dome is dark the
        # world color leaks through and makes the sky read as "dusk sky",
        # not "black void".
        world_color=(0.25, 0.18, 0.12),
        # Thin warm volume for atmospheric perspective.
        world_volume_density=0.004,
        world_volume_color=(0.95, 0.72, 0.52),
        # Lift exposure by 1 stop — compensates for AgX Punchy's aggressive
        # highlight roll-off so the sky actually reads as "sky" not "night".
        exposure=1.0,
        cycles_samples=kw.get("cycles_samples", 48),
        dof_focus_target="plane",
        look="AgX - Punchy",
    )


def _tpl_forest_walk(**kw) -> SceneSpec:
    """Dolly through a mossy pine forest at golden hour with god rays.

    Composition: grass ground, scattered rocks, 16 trees (mix of pine/oak),
    shallow mist settling in the undergrowth so backlit shafts of sun read
    clearly, low warm sun coming in from frame-right."""
    duration = kw.get("duration", 3.0)
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            CameraKeyframe(t=0.0, loc=(0.0, -9.0, 1.6),
                           target=(0.0, 0.0, 1.6), fov=55.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.2, -5.0, 1.7),
                           target=(0.0, 1.0, 1.6), fov=55.0),
            CameraKeyframe(t=duration, loc=(0.4, -1.0, 1.8),
                           target=(0.0, 3.0, 1.6), fov=55.0),
        ],
        objects=[
            # Ground plane with grass material
            SceneObject(
                name="ground",
                template="plane",
                material="grass",
                keyframes=[ObjectKeyframe(t=0.0, scale=(20, 20, 1))],
            ),
            # Grove (recursive; trees have their own trunk/canopy materials)
            SceneObject(
                name="grove",
                template="tree_grove",
                material="foliage_green",
            ),
            # Fallen log in the foreground for depth
            SceneObject(
                name="log",
                template="cylinder",
                material="wood_pine",
                keyframes=[ObjectKeyframe(t=0.0, loc=(-2.5, -3.0, 0.3),
                                           rot_euler=(0, math.pi / 2, 0.4),
                                           scale=(0.3, 0.3, 2.5))],
            ),
            # A couple of boulders visible between the trunks
            SceneObject(
                name="boulder_a",
                template="rock",
                material="rock",
                keyframes=[ObjectKeyframe(t=0.0, loc=(2.8, 2.0, 0.0),
                                           scale=(1.2, 1.2, 0.8))],
            ),
            SceneObject(
                name="boulder_b",
                template="rock",
                material="rock",
                keyframes=[ObjectKeyframe(t=0.0, loc=(-3.0, 4.0, 0.0),
                                           scale=(0.8, 0.9, 0.7))],
            ),
            # Ground mist — light world volume handles the rest
            SceneObject(
                name="ground_mist",
                template="mist_volume",
                material="mist_volume",
                keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, 0.8),
                                           scale=(0.6, 0.6, 0.06))],
            ),
        ],
        lights=[
            # Strong, physical sun — Standard view transform below doesn't
            # roll off highlights the way Filmic does, so we don't need the
            # 10+ energy we used with Filmic.
            Light(kind="sun", loc=(12, 8, 6), rot_euler=(1.1, 0.0, -0.9),
                  energy=6.0, color=(1.0, 0.85, 0.6)),
            # Big overhead sky-dome fill: this is what lifts shadows off
            # pitch black in a plain-color world (no Nishita).
            Light(kind="area", loc=(0, 0, 16),
                  rot_euler=(0, 0, 0),
                  energy=1200.0, size=25.0, color=(0.75, 0.85, 1.0)),
            # Warm backlight from the opposite side for rim
            Light(kind="area", loc=(-10, -2, 4),
                  rot_euler=(1.3, 0, 0.7),
                  energy=250.0, size=8.0, color=(1.0, 0.82, 0.55)),
        ],
        # Nishita golden-hour sky: the only way to get a real scattered sky
        # dome that reads as "outdoor light" after AgX. The strong sun above
        # is tuned to cut through the warm volume as visible shafts.
        sky="sky_golden_hour",
        world_color=(0.70, 0.82, 0.95),
        # Thin warm volume: scatters the sun into visible god rays through
        # the canopy gaps — the single biggest thing missing from v16's
        # cartoon look. Density low enough that shadows don't go muddy.
        world_volume_density=0.015,
        world_volume_color=(1.0, 0.82, 0.55),
        # AgX Punchy: matches the city template, pulls shadows deeper and
        # saturates the warm backlight so the forest reads as "cinematic
        # golden hour" instead of "daylight render".
        view_transform="AgX",
        look="AgX - Punchy",
        exposure=0.0,
        cycles_samples=kw.get("cycles_samples", 56),
    )


def _tpl_product_shot(**kw) -> SceneSpec:
    """Premium turntable around a ceramic hero vase on a seamless cyc.

    Composition: infinity-cyc backdrop, a pedestal at origin, a hero vase
    on the pedestal, classic three-point lighting (key/fill/rim). Camera
    orbits 120° so the vase shows three distinct profiles."""
    duration = kw.get("duration", 3.0)
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (960, 960)),
        camera_track=[
            # 180° orbit with a vertical rise + subtle FoV push-in so the
            # subject reads as moving even though it's rotationally symmetric.
            # Start low-right, pass through dead-centre low, end high-left.
            CameraKeyframe(t=0.0, loc=(3.0, -1.0, 0.8),
                           target=(0, 0, 1.0), fov=40.0),
            CameraKeyframe(t=duration * 0.33, loc=(1.5, -3.0, 1.2),
                           target=(0, 0, 1.0), fov=37.0),
            CameraKeyframe(t=duration * 0.66, loc=(-1.5, -3.0, 1.8),
                           target=(0, 0, 1.1), fov=35.0),
            CameraKeyframe(t=duration, loc=(-3.0, -1.0, 2.2),
                           target=(0, 0, 1.1), fov=33.0),
        ],
        objects=[
            # Seamless studio cyc
            SceneObject(name="cyc", template="studio_backdrop",
                        material="studio_white"),
            # Dark pedestal for contrast against the white vase
            SceneObject(
                name="pedestal",
                template="pedestal",
                material="wood_oak",
                keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, 0.15),
                                           scale=(1.1, 1.1, 1.0))],
            ),
            # Hero vase: full rotation so one face of the brass rim
            # catches a specular hit at the mid-point of the shot.
            SceneObject(
                name="vase",
                template="hero_vase",
                material="studio_white",
                keyframes=[
                    ObjectKeyframe(t=0.0, loc=(0, 0, 0.3),
                                   rot_euler=(0, 0, 0)),
                    ObjectKeyframe(t=duration, loc=(0, 0, 0.3),
                                   rot_euler=(0, 0, math.pi)),
                ],
            ),
        ],
        lights=[
            # Key: large soft area from camera-left
            Light(kind="area", loc=(2.5, -2.5, 3.2),
                  rot_euler=(1.0, 0.0, 0.7),
                  energy=350.0, size=2.5, color=(1.0, 0.98, 0.95)),
            # Fill: dimmer area from camera-right
            Light(kind="area", loc=(-2.0, -2.0, 2.4),
                  rot_euler=(1.0, 0.0, -0.6),
                  energy=120.0, size=2.5, color=(0.9, 0.95, 1.0)),
            # Rim: behind the subject, slightly above, carves silhouette
            Light(kind="area", loc=(0.0, 2.5, 2.6),
                  rot_euler=(1.5, 0.0, 0.0),
                  energy=220.0, size=1.8, color=(1.0, 0.92, 0.82)),
            # Kicker from directly above
            Light(kind="area", loc=(0.0, 0.0, 4.0),
                  rot_euler=(0.0, 0.0, 0.0),
                  energy=120.0, size=3.0, color=(1.0, 1.0, 1.0)),
        ],
        sky="studio_white",
        world_color=(0.95, 0.95, 0.95),
        world_volume_density=0.0,
        cycles_samples=kw.get("cycles_samples", 64),
    )


def _tpl_room_interior(**kw) -> SceneSpec:
    """Golden-hour living room: window-lit, practical lamp on, rotating
    hero object on the coffee table.

    Composition: proper wall/floor/ceiling shell with a glowing window,
    a sofa, a coffee table with a vase on it, a floor lamp in the corner,
    a rug on the floor. Camera stays still for a composed interior shot."""
    duration = kw.get("duration", 3.0)
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            CameraKeyframe(t=0.0, loc=(0.0, -3.0, 1.5),
                           target=(0.0, 2.0, 1.1), fov=48.0),
            CameraKeyframe(t=duration, loc=(0.4, -3.2, 1.5),
                           target=(0.3, 2.0, 1.1), fov=48.0),
        ],
        objects=[
            # Room shell with window on the back wall
            SceneObject(name="room", template="room_shell",
                        material="warm_wall"),
            # Rug on the floor
            SceneObject(
                name="rug",
                template="rug",
                material="fabric_beige",
                keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0.5, 0.01),
                                           scale=(2.0, 1.4, 1.0))],
            ),
            # Sofa against the +Y wall
            SceneObject(
                name="sofa",
                template="sofa",
                material="fabric_beige",
                keyframes=[ObjectKeyframe(t=0.0, loc=(0, 1.8, 0),
                                           rot_euler=(0, 0, math.pi))],
            ),
            # Coffee table between sofa and camera
            SceneObject(
                name="table",
                template="coffee_table",
                material="wood_oak",
                keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0.5, 0))],
            ),
            # Hero vase on the table — slow rotation
            SceneObject(
                name="hero",
                template="hero_vase",
                material="studio_white",
                keyframes=[
                    ObjectKeyframe(t=0.0, loc=(0, 0.5, 0.45),
                                   rot_euler=(0, 0, 0),
                                   scale=(0.6, 0.6, 0.6)),
                    ObjectKeyframe(t=duration, loc=(0, 0.5, 0.45),
                                   rot_euler=(0, 0, math.pi),
                                   scale=(0.6, 0.6, 0.6)),
                ],
            ),
            # Floor lamp in the far corner
            SceneObject(
                name="lamp",
                template="floor_lamp",
                material="brass",
                keyframes=[ObjectKeyframe(t=0.0, loc=(-2.3, 2.5, 0))],
            ),
        ],
        lights=[
            # Window light (sun-like, strong warm) — placed OUTSIDE the window,
            # shoots inward
            Light(kind="area", loc=(0, 5.5, 1.5),
                  rot_euler=(-math.pi / 2, 0, 0),
                  energy=350.0, size=2.0, color=(1.0, 0.72, 0.42)),
            # Soft ambient fill
            Light(kind="area", loc=(0, 0, 3.0),
                  rot_euler=(0, 0, 0),
                  energy=30.0, size=3.5, color=(1.0, 0.92, 0.82)),
            # Practical lamp bulb (short range, warm)
            Light(kind="point", loc=(-2.3, 2.5, 1.75),
                  energy=25.0, color=(1.0, 0.78, 0.45)),
        ],
        sky="sky_night",   # dim sky; window light dominates the interior
        world_color=(0.02, 0.03, 0.05),
        world_volume_density=0.004,
        world_volume_color=(1.0, 0.85, 0.6),
        cycles_samples=kw.get("cycles_samples", 64),
    )


# ---------------------------------------------------------------------------
# "An Idea Takes Flight" — 5-shot paper-plane story using real HDRIs + glbs
# ---------------------------------------------------------------------------

def _story_desk_launch(**kw) -> SceneSpec:
    """Shot 1: Paper plane sits on a desk by a window, then lifts and arcs out
    of frame. Interior HDRI (pine_attic) supplies the cozy wooden room look;
    a plain wood floor + back wall close the view so there's no outdoor horizon
    bleeding through. Camera is anchored *behind* the plane's exit path so the
    subject never crashes into the near-clip zone.
    """
    duration = kw.get("duration", 6.0)
    objects: List[SceneObject] = []

    # Wood floor + back wall so the HDRI doesn't read as "desk floating in
    # the open." Small noise bump scale keeps the floor from aliasing to
    # the wavy-dune pattern seen in previous rework.
    objects.append(SceneObject(
        name="floor", template="plane", material="wood_pine",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, -0.01),
                                   scale=(6, 6, 1))],
    ))
    # No back_wall: pine_attic HDRI is itself an interior room, so there's
    # no outdoor horizon to close. Prior versions used a 6m × 2.8m or
    # 3m × 1.6m panel that read as a floating whiteboard once the camera
    # pulled back. The HDRI alone is the backdrop.

    # Simple cube desk at a KNOWN height. The metal_office_desk gltf was
    # 1.4m tall at scale 1.4 — the notebook z=0.78 was clipping *inside* the
    # desk the whole time, making it invisible. Here the cube's top face is
    # at z=0.74 (loc_z + scale_z = 0.37 + 0.37), with the notebook sitting
    # 2mm above at z=0.76.
    objects.append(SceneObject(
        name="desk", template="cube", material="wood_oak",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0.0, 0.3, 0.37),
                                   rot_euler=(0, 0, 0),
                                   scale=(0.95, 0.55, 0.37))],
    ))
    # Open notebook sitting ON TOP of the desk (z=0.76 = desk_top + 2mm).
    book = _model_path("binder_notebook")
    if book:
        objects.append(SceneObject(
            name="notebook", template="gltf_asset", material="",
            asset_path=book,
            keyframes=[ObjectKeyframe(t=0.0, loc=(0.1, 0.25, 0.76),
                                       rot_euler=(0, 0, 0.3), scale=(1.6,)*3)],
        ))
    # Paper plane sits on the notebook for the first ~2 seconds (clear hero
    # moment), then lifts STRAIGHT UP (not forward) so it clears the notebook
    # without blocking it, then banks right and away. Smaller scale (0.55) so
    # it doesn't visually dominate the notebook at the start.
    objects.append(SceneObject(
        name="plane", template="paper_plane", material="paper_white", hero=True,
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(0.15, 0.25, 0.83),
                           rot_euler=(0.0, 0.0, 0.1), scale=(0.55,)*3),
            ObjectKeyframe(t=duration * 0.35, loc=(0.15, 0.25, 0.83),
                           rot_euler=(0.0, 0.0, 0.1), scale=(0.55,)*3),
            # Lift straight up, nose-down pitch so top face is visible as
            # the camera (rising faster) looks down on it.
            ObjectKeyframe(t=duration * 0.55, loc=(0.2, 0.3, 1.15),
                           rot_euler=(-0.2, 0.05, 0.15), scale=(0.6,)*3),
            # Bank right and climb away, maintaining nose-down attitude.
            ObjectKeyframe(t=duration * 0.8, loc=(0.6, 0.7, 1.55),
                           rot_euler=(-0.25, 0.15, 0.3), scale=(0.7,)*3),
            ObjectKeyframe(t=duration, loc=(1.1, 1.3, 1.95),
                           rot_euler=(-0.3, 0.1, 0.5), scale=(0.8,)*3),
        ],
    ))

    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Camera stays well back of the back_wall (y=2.5) throughout —
            # v10 ended at y=-0.5 which put the wall (3m away) right in frame.
            # Here y stays ≤ -0.8 so the wall is ≥ 3.3m away and crops to an
            # out-of-focus background slab, not the hero.
            CameraKeyframe(t=0.0, loc=(-0.35, -0.7, 1.1),
                           target=(0.1, 0.25, 0.78), fov=42.0),
            CameraKeyframe(t=duration * 0.5, loc=(-0.15, -1.1, 1.6),
                           target=(0.35, 0.5, 1.15), fov=42.0),
            # End: camera pulled WAY back (y=-1.6) and lifted modestly. Plane
            # sits mid-upper frame, desk+notebook visible in lower frame, wall
            # fills background. Composition reads as "plane leaving the desk".
            CameraKeyframe(t=duration, loc=(0.1, -1.6, 2.0),
                           target=(0.7, 0.9, 1.6), fov=42.0),
        ],
        objects=objects,
        lights=[
            # Warm "window" sun coming from behind back wall direction; the
            # HDRI carries the fill. Area light sidelights the desk.
            Light(kind="sun", loc=(2, 4, 6), rot_euler=(1.2, 0, 0.3),
                  energy=3.0, color=(1.0, 0.86, 0.68)),
            Light(kind="area", loc=(-2, -2, 2.5), rot_euler=(1.0, 0, 0.6),
                  energy=150.0, size=2.5, color=(1.0, 0.92, 0.82)),
        ],
        hdri=_hdri_path("pine_attic"),
        world_color=(0.55, 0.42, 0.30),
        cycles_samples=kw.get("cycles_samples", 64),
    )


def _story_city_glide(**kw) -> SceneSpec:
    """Shot 2: Paper plane glides left-to-right across a real skyline. The old
    `hotel_rooftop_balcony` HDRI read as a corporate patio — no visible city.
    Now we use a clean puresky HDRI and *build* the skyline out of procedural
    tall + midrise buildings arranged on the horizon at Y=18-28m. Buildings
    have emissive windows so dusk-blue sky contrasts with warm interiors.
    """
    duration = kw.get("duration", 6.0)
    import random
    rng = random.Random(42)
    objects: List[SceneObject] = []

    # Street ground — big dark asphalt plane extending well past the buildings
    # so they don't appear to float on a flat blue band. Low roughness picks
    # up tiny HDRI reflections, giving the pavement a plausible sheen.
    objects.append(SceneObject(
        name="street", template="plane", material="asphalt_wet",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 10, 0),
                                   scale=(40, 40, 1))],
    ))

    # Skyline laid out so a camera at street-level (z=1.2) tilted upward reads
    # a real urban canyon, not a close-packed alley. Previous version had the
    # front towers so close (X=±5.5) they formed concrete walls filling the
    # frame. Here front towers pushed to X=±10 (wide street), scales doubled
    # to 3-5x (serious skyscrapers), and camera below tilts up to catch sky.
    # Hero front towers: 4 very tall ones flanking a wide street. Mix of
    # tall_building (concrete + recessed windows) and glass_tower (reflective
    # glass skin) so left and right sides of the canyon don't read as
    # identical twin slabs.
    tower_kinds = ["tall_building", "glass_tower", "tall_building", "glass_tower"]
    for i in range(4):
        side = -1 if i % 2 == 0 else 1
        x = side * (9.0 + rng.uniform(0, 2.0))
        y = 12 + (i // 2) * 4.0 + rng.uniform(-1, 1)
        z_rot = rng.uniform(-0.3, 0.3)
        s = rng.uniform(3.0, 5.0)  # big: real skyscraper scale
        objects.append(SceneObject(
            name=f"tower_{i}", template=tower_kinds[i], material="",
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0),
                                       rot_euler=(0, 0, z_rot),
                                       scale=(s, s, s))],
        ))
    # Mid-distance cluster: fills the gap between front towers at Y=18-24
    for i in range(6):
        x = rng.uniform(-14, 14)
        # Avoid blocking the central sky wedge (keep |x| > 4 or |x| < -4)
        if abs(x) < 4:
            x = (4 + rng.uniform(0, 4)) * (1 if x >= 0 else -1)
        y = 20 + (i % 3) * 2.0 + rng.uniform(-1, 1)
        z_rot = rng.uniform(-0.5, 0.5)
        s = rng.uniform(1.5, 2.5)
        objects.append(SceneObject(
            name=f"midtower_{i}", template="tall_building", material="",
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0),
                                       rot_euler=(0, 0, z_rot),
                                       scale=(s, s, s))],
        ))
    # Deep background: small midrises on the horizon line
    for i in range(10):
        x = -20 + (i / 9.0) * 40 + rng.uniform(-1, 1)
        y = 30 + rng.uniform(-2, 4)
        z_rot = rng.uniform(-0.6, 0.6)
        s = rng.uniform(0.8, 1.4)
        objects.append(SceneObject(
            name=f"midrise_{i}", template="midrise_building", material="",
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0),
                                       rot_euler=(0, 0, z_rot),
                                       scale=(s, s, s))],
        ))

    # Plane glides through the skyscraper canyon well above street level
    # (z=6-7) so it reads at the camera's upward tilt angle (target z=8-10).
    # Scaled up (1.6) to stay prominent at that distance. Slight bank + climb
    # so it feels like a real glide between the towers.
    objects.append(SceneObject(
        name="plane", template="paper_plane", material="paper_white", hero=True,
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(-2.5, 2.5, 6.0),
                           rot_euler=(-0.1, 0.1, -0.5), scale=(1.6,)*3),
            ObjectKeyframe(t=duration * 0.5, loc=(0.0, 2.3, 6.8),
                           rot_euler=(-0.08, -0.05, -0.2), scale=(1.6,)*3),
            ObjectKeyframe(t=duration, loc=(2.5, 2.1, 7.5),
                           rot_euler=(-0.05, 0.08, 0.0), scale=(1.6,)*3),
        ],
    ))

    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Camera at street level (z=1.2) tilted MUCH more upward
            # (target z=8-10 vs previous 2.5) so the massive new skyscrapers
            # fill the vertical frame leaning in, with sky visible above the
            # plane. Wider FOV (62°) lets the canyon walls lean into frame
            # for the "looking up at skyscrapers" perspective.
            CameraKeyframe(t=0.0, loc=(-0.5, -1.5, 1.2),
                           target=(-1.5, 3.0, 8.0), fov=62.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.0, -1.5, 1.3),
                           target=(0.0, 3.0, 9.0), fov=62.0),
            CameraKeyframe(t=duration, loc=(0.5, -1.5, 1.4),
                           target=(1.5, 3.0, 10.0), fov=62.0),
        ],
        objects=objects,
        lights=[
            Light(kind="sun", loc=(4, 4, 10), rot_euler=(0.9, 0, -0.7),
                  energy=2.5, color=(1.0, 0.9, 0.78)),
        ],
        hdri=_hdri_path("kloppenheim_06_puresky"),
        world_color=(0.55, 0.65, 0.85),
        cycles_samples=kw.get("cycles_samples", 48),
    )


def _scatter_grass_tufts(count: int, x_range: Tuple[float, float],
                          y_range: Tuple[float, float], seed: int = 101,
                          exclude_radius: float = 0.0,
                          exclude_center: Tuple[float, float] = (0.0, 0.0),
                          scale_range: Tuple[float, float] = (0.35, 0.65),
                          prefix: str = "grass",
                          include_shrubs: bool = False) -> List[SceneObject]:
    """Scatter real Poly Haven grass clumps across the given XY box.

    Fixes the "flat procedural green plane" problem: a single ground plane
    plus even hundreds of grass_medium_01 instances is still cheaper than
    one geometry-nodes particle system, and renders as actual grass tufts
    that cast real shadows (the single biggest visual tell in v19). The
    grass asset ships at ~0.6m tall, so scale 0.35-0.65 gives realistic
    lawn-height clumps.

    exclude_radius lets the hero/camera corridor stay clear of tufts; any
    sample within that radius of exclude_center is nudged outward.
    include_shrubs=True adds a ~15% chance of a bigger shrub_01 clump for
    foreground midground variety.
    """
    import random as _rng
    rng = _rng.Random(seed)
    # Use both grass varieties for mesh variation (prevents the "same clump
    # repeated" look every scatter system has to fight). Also optionally
    # mix in shrubs for larger foliage clumps.
    paths = []
    for slug in ("grass_medium_01", "grass_medium_02", "grass_bermuda_01"):
        p = _model_path(slug)
        if p:
            paths.append(p)
    shrub_path = _model_path("shrub_01") if include_shrubs else None
    sorrel_path = _model_path("shrub_sorrel_01") if include_shrubs else None
    if not paths:
        return []
    out: List[SceneObject] = []
    for i in range(count):
        x = rng.uniform(*x_range)
        y = rng.uniform(*y_range)
        if exclude_radius > 0:
            dx, dy = x - exclude_center[0], y - exclude_center[1]
            d = (dx * dx + dy * dy) ** 0.5
            if d < exclude_radius:
                # Push the sample outward along its vector.
                if d < 1e-6:
                    dx, dy, d = 1.0, 0.0, 1.0
                k = (exclude_radius + rng.uniform(0.1, 0.6)) / d
                x = exclude_center[0] + dx * k
                y = exclude_center[1] + dy * k
        # 15% shrub, 85% grass if shrubs allowed.
        if include_shrubs and shrub_path and rng.random() < 0.08:
            asset = shrub_path
            s = rng.uniform(0.6, 1.1)
        elif include_shrubs and sorrel_path and rng.random() < 0.07:
            asset = sorrel_path
            s = rng.uniform(0.5, 0.9)
        else:
            asset = rng.choice(paths)
            s = rng.uniform(*scale_range)
        out.append(SceneObject(
            name=f"{prefix}_{i}", template="gltf_asset", material="",
            asset_path=asset,
            keyframes=[ObjectKeyframe(
                t=0.0, loc=(x, y, 0.0),
                rot_euler=(0, 0, rng.uniform(0, 6.283)),
                scale=(s, s, s * rng.uniform(0.85, 1.15)),
            )],
        ))
    return out


def _story_forest_fly(**kw) -> SceneSpec:
    """Shot 3: Plane flies through a real forest/garden. HDRI backdrop
    provides the distant scenery; a local ground plane anchors the hero
    pines (without it their root balls appear to float in mid-air — fixed
    core issue v10). Pine assets are sunk z=-0.4 so the gltf root ball
    geometry hides beneath the ground.
    """
    duration = kw.get("duration", 6.0)
    objects: List[SceneObject] = []
    # Local ground plane so foreground geometry (pines, rocks) always has
    # something to sit on. Slight z-offset so the HDRI horizon still reads.
    objects.append(SceneObject(
        name="ground", template="ground_plane", material="grass_bright",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, 0.0),
                                   rot_euler=(0, 0, 0),
                                   scale=(1.0, 1.0, 1.0))],
    ))
    pine = _model_path("pine_tree_01")
    fir = _model_path("fir_tree_01")
    sap = _model_path("fir_sapling")
    fern = _model_path("fern_02")
    rocks = _model_path("rock_moss_set_01")
    import random as _rng_mod
    _trng = _rng_mod.Random(19)
    # Hero conifers flank the camera corridor. Mix pine + fir so trees
    # don't look like duplicates. z=-0.4 sinks root geometry below ground.
    hero_pairs = [
        ((-4.5, 2.5, -0.4), 0.6, 0.55),
        (( 4.2, 3.5, -0.4), -0.4, 0.5),
        ((-2.0, 7.0, -0.4), 1.2, 0.45),
        (( 3.0, 7.5, -0.4), -1.1, 0.55),
        ((-6.0, 5.5, -0.4), 0.3, 0.6),
    ]
    for i, (loc, rot_z, s) in enumerate(hero_pairs):
        pool = [a for a in (pine, fir, sap) if a]
        if not pool:
            continue
        asset = _trng.choice(pool)
        objects.append(SceneObject(
            name=f"conifer_{i}", template="gltf_asset", material="",
            asset_path=asset,
            keyframes=[ObjectKeyframe(t=0.0, loc=loc,
                                       rot_euler=(0, 0, rot_z),
                                       scale=(s, s, s))],
        ))
    # Fern undergrowth along the camera corridor (Poly Haven photoscan;
    # replaces the "oak bush" spheres that gave the scene its game-asset
    # look). Placed outside the |x|<1 near-camera cone.
    if fern:
        for i in range(10):
            x = _trng.uniform(-6, 6)
            if abs(x) < 1.3:
                x = (1.3 + _trng.uniform(0, 1.5)) * (1 if x >= 0 else -1)
            y = _trng.uniform(-2, 7)
            s = _trng.uniform(0.9, 1.5)
            objects.append(SceneObject(
                name=f"fern_{i}", template="gltf_asset", material="",
                asset_path=fern,
                keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0.0),
                                           rot_euler=(0, 0, _trng.uniform(0, 6.28)),
                                           scale=(s, s, s))],
            ))
    if rocks:
        objects.append(SceneObject(
            name="rocks_fg", template="gltf_asset", material="",
            asset_path=rocks,
            keyframes=[ObjectKeyframe(t=0.0, loc=(-1.0, -1.5, 0.02),
                                       rot_euler=(0, 0, 0.6),
                                       scale=(0.7, 0.7, 0.7))],
        ))
    _urng = _rng_mod.Random(37)
    # Scatter rocks across the mid-ground for subtle shadow casting.
    for i in range(10):
        x = _urng.uniform(-7, 7)
        y = _urng.uniform(-2, 7)
        s = _urng.uniform(0.2, 0.55)
        objects.append(SceneObject(
            name=f"rock_{i}", template="rock", material="rock",
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0.0),
                                       rot_euler=(0, 0, _urng.uniform(0, 6.28)),
                                       scale=(s, s, s * 0.7))],
        ))
    # Grass tuft scatter: breaks up the flat procedural ground. Dense near
    # the camera corridor, thinner far field. Exclude a ~1.4m radius around
    # the plane's X=0 flight path so tufts don't stab through the hero.
    objects.extend(_scatter_grass_tufts(
        count=140, x_range=(-8, 8), y_range=(-2, 10),
        seed=71, exclude_radius=1.1, exclude_center=(0.0, 4.0),
        scale_range=(0.35, 0.7), prefix="grass_fg",
        include_shrubs=True,
    ))
    # Plane flies ACROSS the camera's view, right-to-left, at close range
    # (Y=1.5m in front of camera). Big scale (1.4) so it reads as a hero
    # against the busy HDRI background. Pronounced nose-down pitch (X=-0.3)
    # tips the top face toward the camera above, so the plane reads as a 3D
    # object with visible wings + spine instead of a flat parallelogram.
    # Slight bank (Y rotation) sells the gliding motion.
    objects.append(SceneObject(
        name="plane", template="paper_plane", material="paper_white", hero=True,
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(2.2, 1.6, 2.4),
                           rot_euler=(-0.35, -0.1, 1.4), scale=(1.4,)*3),
            ObjectKeyframe(t=duration * 0.5, loc=(0.1, 1.5, 2.25),
                           rot_euler=(-0.3, 0.12, 1.55), scale=(1.4,)*3),
            ObjectKeyframe(t=duration, loc=(-2.0, 1.4, 2.1),
                           rot_euler=(-0.25, -0.05, 1.7), scale=(1.4,)*3),
        ],
    ))
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Camera well above the plane (z=2.9 vs plane z=2.1-2.4) so the
            # look angle is clearly down-and-across. Light dolly +X→-X for
            # parallax between foreground pines and HDRI background.
            CameraKeyframe(t=0.0, loc=(0.6, -0.4, 2.95),
                           target=(2.2, 1.6, 2.3), fov=50.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.1, -0.4, 2.95),
                           target=(0.1, 1.5, 2.15), fov=50.0),
            CameraKeyframe(t=duration, loc=(-0.4, -0.4, 2.95),
                           target=(-2.0, 1.4, 2.0), fov=50.0),
        ],
        objects=objects,
        lights=[
            # Warm backlight so the pine foreground silhouettes against the
            # HDRI's bright canopy.
            Light(kind="sun", loc=(-6, 10, 8), rot_euler=(1.1, 0, 0.7),
                  energy=3.5, color=(1.0, 0.9, 0.72)),
        ],
        hdri=_hdri_path("symmetrical_garden_02"),
        world_color=(0.55, 0.68, 0.55),
        cycles_samples=kw.get("cycles_samples", 48),
    )


def _story_sunbeams(**kw) -> SceneSpec:
    """Shot 4: Close-up on the paper plane cutting through misty morning light,
    seen in profile (3/4 side view) so wings + spine read. Previous render
    had the plane flying directly away from camera, so only the flat tail-cap
    was visible — producing an unreadable diamond. Here the plane flies
    across the camera from left to right; camera stays in place.

    Tall pine trunks on either side occlude the backlight, and a *local*
    mist volume cube (not a world-level scatter — that absorbed the HDRI) in
    the beam path creates actual visible god rays between the trunks.
    """
    duration = kw.get("duration", 6.0)
    objects: List[SceneObject] = []

    # Moss ground plane — anchors the trunks so they never float. Core fix.
    objects.append(SceneObject(
        name="ground", template="ground_plane", material="moss_ground",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, 0.0),
                                   rot_euler=(0, 0, 0),
                                   scale=(1.0, 1.0, 1.0))],
    ))

    # Trunk occluders: mix gltf pines (realistic bare trunks) + procedural
    # pines (visible green canopy) layered together so the scene has BOTH
    # photorealistic trunk texture AND green canopy mass. 4 gltf trunks for
    # scale depth, 3 procedural pines nested among them for canopy coverage.
    pine_gltf = _model_path("pine_tree_01")
    if pine_gltf:
        for i, (loc, rot_z, s) in enumerate([
            ((-3.0, 4.0, -0.4), 0.4, 1.0),
            (( 2.8, 4.5, -0.4), -0.6, 1.1),
            ((-5.2, 7.5, -0.4), 1.1, 0.9),
            (( 5.0, 7.0, -0.4), -0.9, 0.95),
        ]):
            objects.append(SceneObject(
                name=f"pine_gltf_{i}", template="gltf_asset", material="",
                asset_path=pine_gltf,
                keyframes=[ObjectKeyframe(t=0.0, loc=loc,
                                           rot_euler=(0, 0, rot_z),
                                           scale=(s, s, s))],
            ))
    # Procedural canopy pines interspersed between the gltf trunks so there's
    # real green canopy mass above. Placed off-camera-centreline so they
    # don't visually clash with the hero plane's flight path.
    for i, (loc, rot_z, s) in enumerate([
        ((-4.0, 5.5, 0), 0.3, 1.6),
        (( 4.2, 6.0, 0), -0.4, 1.5),
        ((-6.0, 9.0, 0), 0.8, 1.4),
    ]):
        objects.append(SceneObject(
            name=f"pine_proc_{i}", template="tree_pine", material="",
            keyframes=[ObjectKeyframe(t=0.0, loc=loc,
                                       rot_euler=(0, 0, rot_z),
                                       scale=(s, s, s))],
        ))
    # Dense beam mist: narrower + more concentrated in the sun's path, with
    # x range tightened so the beams between trunks carry visible contrast
    # against the darker outer forest.
    objects.append(SceneObject(
        name="beam_mist", template="mist_volume", material="mist_volume_dense",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 2.2, 2.2),
                                   scale=(3.5, 4.0, 1.8))],
    ))
    # Forest floor grass + ferns. Thinner than the forest-fly scatter so
    # god rays still carry through, but enough to kill the uniform green
    # plane. Smaller scale range (0.3-0.55) to keep the floor low.
    objects.extend(_scatter_grass_tufts(
        count=90, x_range=(-7, 7), y_range=(-1, 8),
        seed=83, exclude_radius=1.3, exclude_center=(0.0, 3.0),
        scale_range=(0.3, 0.55), prefix="sunbeam_grass",
        include_shrubs=True,
    ))

    # Plane flies left→right across the camera at close range. Nose points
    # +X (camera-right). Plane z (1.35) sits BELOW camera z (1.95) so the
    # camera looks slightly down at the plane's top face — wings spread
    # wide, spine ridge visible. Previous v3 had plane z=1.8 vs cam z=1.7,
    # which read the keel V-edge edge-on as a thin horizontal wedge. Also
    # added a nose-down pitch so the top face catches the warm key.
    objects.append(SceneObject(
        name="plane", template="paper_plane", material="paper_white", hero=True,
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(-1.8, 2.5, 1.35),
                           rot_euler=(-0.1, 0.0, -1.3), scale=(1.1,)*3),
            ObjectKeyframe(t=duration * 0.5, loc=(0.0, 2.3, 1.4),
                           rot_euler=(-0.08, 0.1, -1.55), scale=(1.1,)*3),
            ObjectKeyframe(t=duration, loc=(1.8, 2.1, 1.45),
                           rot_euler=(-0.1, 0.0, -1.8), scale=(1.1,)*3),
        ],
    ))
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Camera above the plane with a WIDER lateral dolly (X -1.0 →
            # +1.0) than the previous subtle drift. Combined with the plane's
            # motion, this creates visible parallax against the pines so the
            # shot doesn't feel static. Camera also pushes IN gently (Y -0.6
            # → -0.2) so the plane grows in frame as it crosses.
            CameraKeyframe(t=0.0, loc=(-1.0, -0.6, 1.95),
                           target=(-1.5, 2.5, 1.35), fov=42.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.1, -0.4, 2.0),
                           target=(0.0, 2.3, 1.4), fov=40.0),
            CameraKeyframe(t=duration, loc=(1.0, -0.2, 2.05),
                           target=(1.5, 2.1, 1.45), fov=38.0),
        ],
        objects=objects,
        lights=[
            # Sun pushed to a very low angle (rot_x=1.48 ≈ 85° from vertical,
            # so only ~5° above horizon) so rays travel near-horizontally
            # through the mist cube and the trunks cast long parallel
            # shadows. Energy bumped to overcome the dense mist.
            Light(kind="sun", loc=(-7, 10, 2.5), rot_euler=(1.48, 0, 0.4),
                  energy=40.0, color=(1.0, 0.82, 0.55)),
            # Spot aimed at the plane so it reads warm against the backlit
            # mist (the narration's whole point in this shot).
            Light(kind="spot", loc=(-5, 7, 3.5), rot_euler=(1.4, 0, 0.4),
                  energy=240.0, size=0.6, color=(1.0, 0.9, 0.68)),
            # Soft fill from camera side so the plane isn't pure silhouette.
            Light(kind="area", loc=(0.0, -2.0, 2.0), rot_euler=(1.3, 0, 0),
                  energy=80.0, size=2.0, color=(0.95, 0.95, 1.0)),
        ],
        hdri=_hdri_path("kloofendal_28d_misty"),
        world_color=(0.82, 0.87, 0.95),
        # World volume scatter absorbs the HDRI across infinite distance —
        # even tiny densities crush the backdrop to black. We use a bounded
        # `beam_mist` cube (mist_volume_dense material) instead so god rays
        # stay local to the beam path and the HDRI horizon stays intact.
        world_volume_density=0.0,
        cycles_samples=kw.get("cycles_samples", 72),
    )


def _story_hero_landing(**kw) -> SceneSpec:
    """Shot 5: Studio-lit hero shot — the plane descends and lands on an open
    notebook. Clean brown photostudio HDRI; the notebook carries the
    composition. The desk surface is a small `fabric_beige` pad (not a 6m
    wood_oak plane — at that scale the noise-bump preset aliased into a
    wavy dune pattern in the previous render). Notebook scaled 1.2 so it
    reads as a notebook, not a suitcase.
    """
    duration = kw.get("duration", 6.0)
    objects: List[SceneObject] = []
    # Fabric desk mat under the notebook. Small enough to not fight the HDRI,
    # with a soft sheen material that doesn't rely on noise bump (no
    # aliasing). Everything else out of frame is closed by the HDRI.
    objects.append(SceneObject(
        name="desk_mat", template="plane", material="fabric_beige",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, -0.005),
                                   scale=(2.2, 2.2, 1))],
    ))
    # Notebook — hero prop, moderate scale so it reads as a desk accessory
    # rather than filling the frame. Prefer gltf binder (full PBR).
    book = _model_path("binder_notebook") or _model_path("decorative_book_set_01")
    if book:
        objects.append(SceneObject(
            name="book_set", template="gltf_asset", material="",
            asset_path=book,
            keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, 0),
                                       rot_euler=(0, 0, 0.3), scale=(1.2,)*3)],
        ))
    # Plane starts upper-back of scene and descends diagonally toward the
    # notebook. Critical: the camera target stays biased toward the NOTEBOOK
    # the whole time (not chasing the plane) so the viewer always sees where
    # the plane is landing. v9 had target chase the plane, which panned the
    # notebook out of frame during descent — viewer lost the "landing on"
    # context until the final frame.
    objects.append(SceneObject(
        name="plane", template="paper_plane", material="paper_white", hero=True,
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(0.5, 1.0, 1.6),
                           rot_euler=(-0.4, 0.1, -0.5), scale=(0.5,)*3),
            ObjectKeyframe(t=duration * 0.4, loc=(0.3, 0.55, 0.85),
                           rot_euler=(-0.32, 0.05, -0.3), scale=(0.5,)*3),
            ObjectKeyframe(t=duration * 0.75, loc=(0.08, 0.2, 0.25),
                           rot_euler=(-0.15, 0, -0.1), scale=(0.48,)*3),
            ObjectKeyframe(t=duration * 0.95, loc=(-0.02, 0.03, 0.06),
                           rot_euler=(-0.02, 0, 0.0), scale=(0.45,)*3),
            ObjectKeyframe(t=duration, loc=(-0.03, 0.03, 0.055),
                           rot_euler=(0.0, 0, 0.0), scale=(0.45,)*3),
        ],
    ))
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Camera STARTS wider (keeps plane + notebook co-framed during
            # descent) and PUSHES IN hard at the end (notebook fills frame
            # on landing). v11 pulled too far back at end and shrank the
            # notebook; here we push in via Y and FOV so the touchdown is
            # intimate.
            CameraKeyframe(t=0.0, loc=(0.3, -2.1, 0.9),
                           target=(0.25, 0.4, 0.4), fov=44.0),
            CameraKeyframe(t=duration * 0.4, loc=(0.25, -1.8, 0.75),
                           target=(0.15, 0.25, 0.25), fov=40.0),
            CameraKeyframe(t=duration * 0.75, loc=(0.2, -1.4, 0.55),
                           target=(0.05, 0.1, 0.12), fov=36.0),
            CameraKeyframe(t=duration, loc=(0.18, -1.0, 0.4),
                           target=(0.0, 0.03, 0.07), fov=32.0),
        ],
        objects=objects,
        lights=[
            Light(kind="area", loc=(2.0, -2.0, 3.0),
                  rot_euler=(1.1, 0, 0.9),
                  energy=180.0, size=2.5, color=(1.0, 0.94, 0.85)),
            Light(kind="area", loc=(-2.5, -1.5, 2.5),
                  rot_euler=(1.1, 0, -0.8),
                  energy=120.0, size=2.5, color=(0.78, 0.86, 1.0)),
        ],
        hdri=_hdri_path("brown_photostudio_02"),
        world_color=(0.25, 0.22, 0.20),
        cycles_samples=kw.get("cycles_samples", 96),
    )


# ---------------------------------------------------------------------------
# Autumn-leaf 5-shot story. Parallels the paper-plane story architecture
# (close-up detach → forest glide → wide-open flight → sunbeams → landing)
# but the hero is a single falling maple leaf, the palette is warm autumn,
# and shot 3 replaces the urban city with a mirror lake.
# ---------------------------------------------------------------------------

def _story_leaf_detach(**kw) -> SceneSpec:
    """Shot 1: A maple leaf hangs on a branch at sunrise; it tips, detaches
    and begins to drift downward. Backlit by warm sun through pine_attic
    HDRI (reused: it's a warm interior-ish golden backdrop that works for
    close-up branch work)."""
    duration = kw.get("duration", 6.0)
    objects: List[SceneObject] = []
    # Branch across the top of the frame (lay it along +X), sitting at z≈0.
    objects.append(SceneObject(
        name="branch", template="branch", material="wood_oak",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0.0, 0.4, 0.4),
                                   rot_euler=(0, 0, -0.15), scale=(1.0,)*3)],
    ))
    # A few sibling leaves still attached to the branch, for context.
    for i, (x, y, z, rz, s, mat) in enumerate([
        (-0.35, 0.42, 0.42, 0.3, 0.35, "maple_leaf_red"),
        (0.38, 0.38, 0.40, -0.25, 0.3, "maple_leaf_orange"),
        (0.65, 0.40, 0.45, 0.15, 0.32, "maple_leaf_yellow"),
    ]):
        objects.append(SceneObject(
            name=f"leaf_sibling_{i}", template="maple_leaf", material=mat,
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, z),
                                       rot_euler=(1.3, 0, rz),
                                       scale=(s, s, s))],
        ))
    # The hero leaf: hangs for ~1.2s, tips forward, then begins to drift
    # downward and slightly off-axis as it detaches.
    objects.append(SceneObject(
        name="hero_leaf", template="maple_leaf", material="maple_leaf_red",
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(-0.05, 0.3, 0.3),
                           rot_euler=(1.35, 0.0, 0.1), scale=(0.45,)*3),
            ObjectKeyframe(t=duration * 0.2, loc=(-0.05, 0.3, 0.28),
                           rot_euler=(1.5, 0.05, 0.15), scale=(0.45,)*3),
            # Detaches, tips over
            ObjectKeyframe(t=duration * 0.45, loc=(-0.02, 0.28, 0.1),
                           rot_euler=(2.1, 0.15, 0.25), scale=(0.45,)*3),
            # Drifts down and toward camera
            ObjectKeyframe(t=duration * 0.75, loc=(0.05, 0.1, -0.35),
                           rot_euler=(2.6, 0.3, 0.55), scale=(0.5,)*3),
            ObjectKeyframe(t=duration, loc=(0.15, -0.1, -0.85),
                           rot_euler=(3.0, 0.4, 0.9), scale=(0.52,)*3),
        ],
    ))
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Camera stays locked on the branch area, slight tilt-down as
            # the leaf falls so viewer follows it.
            CameraKeyframe(t=0.0, loc=(0.0, -1.4, 0.4),
                           target=(-0.05, 0.3, 0.3), fov=38.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.0, -1.4, 0.2),
                           target=(0.0, 0.25, 0.0), fov=38.0),
            CameraKeyframe(t=duration, loc=(0.0, -1.3, -0.2),
                           target=(0.1, 0.0, -0.6), fov=38.0),
        ],
        objects=objects,
        lights=[
            # Warm backlight from above/behind so leaves glow via subsurface.
            Light(kind="sun", loc=(2, 4, 4), rot_euler=(1.2, 0, 0.1),
                  energy=4.5, color=(1.0, 0.82, 0.58)),
            Light(kind="area", loc=(-1.5, -1.5, 1.5), rot_euler=(1.0, 0, 0.6),
                  energy=80.0, size=1.5, color=(1.0, 0.9, 0.78)),
        ],
        hdri=_hdri_path("kloofendal_28d_misty"),
        world_color=(0.7, 0.55, 0.35),
        cycles_samples=kw.get("cycles_samples", 64),
    )


def _story_leaf_forest(**kw) -> SceneSpec:
    """Shot 2: The leaf tumbles through an autumn forest. Autumn-coloured
    oak canopies fill the mid-ground; the leaf drifts across camera with a
    slow tumble. HDRI symmetrical_garden provides a warm-sky backdrop."""
    duration = kw.get("duration", 6.0)
    objects: List[SceneObject] = []
    objects.append(SceneObject(
        name="ground", template="ground_plane", material="moss_ground",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, 0.0),
                                   rot_euler=(0, 0, 0),
                                   scale=(1.0, 1.0, 1.0))],
    ))
    # Dense ring of autumn oaks around the camera corridor. Trees sunk to
    # z=-0.2 so trunks blend into the moss ground.
    import random as _rng_mod
    _rng = _rng_mod.Random(51)
    tree_positions = []
    for _ in range(14):
        side = _rng.choice((-1, 1))
        x = side * _rng.uniform(2.5, 8.0)
        y = _rng.uniform(-4.0, 10.0)
        tree_positions.append((x, y))
    for _ in range(8):
        x = _rng.uniform(-10, 10)
        y = _rng.uniform(9.0, 14.0)
        tree_positions.append((x, y))
    # 100% real photoscanned trees. The v19 autumn_oak procedural was a
    # multi-sphere canopy that silhouetted as a dark cylinder against the
    # shaded forest HDRI — the trees in leaf shot 2 that "looked like flat
    # black cylinders" were this fallback, not the firs. Mix fir/sapling
    # with tree_small_02 (a broadleaf) so the canopy carries variety
    # without falling back to the procedural look.
    fir_gltf = _model_path("fir_tree_01")
    sap_gltf = _model_path("fir_sapling")
    fern_gltf = _model_path("fern_02")
    broadleaf_gltf = _model_path("tree_small_02")
    asset_pool: List[Tuple[str, Tuple[float, float]]] = []
    if fir_gltf:
        asset_pool.append((fir_gltf, (0.8, 1.3)))
    if sap_gltf:
        asset_pool.append((sap_gltf, (0.6, 1.0)))
    if broadleaf_gltf:
        asset_pool.append((broadleaf_gltf, (0.7, 1.2)))
        asset_pool.append((broadleaf_gltf, (0.7, 1.2)))  # 2x weight for variety
    for i, (x, y) in enumerate(tree_positions):
        asset, scl_range = _rng.choice(asset_pool)
        s = _rng.uniform(*scl_range)
        objects.append(SceneObject(
            name=f"tree_{i}", template="gltf_asset", material="",
            asset_path=asset,
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, -0.2),
                                       rot_euler=(0, 0, _rng.uniform(0, 6.28)),
                                       scale=(s, s, s))],
        ))
    # Ferns scattered as undergrowth near the camera corridor (Poly Haven
    # photoscan so the ground reads as real forest floor, not a green sheet)
    if fern_gltf:
        for i in range(10):
            x = _rng.uniform(-6, 6)
            if abs(x) < 1.4:
                x = (1.4 + _rng.uniform(0, 2)) * (1 if x >= 0 else -1)
            y = _rng.uniform(-2, 6)
            s = _rng.uniform(0.8, 1.4)
            objects.append(SceneObject(
                name=f"fern_{i}", template="gltf_asset", material="",
                asset_path=fern_gltf,
                keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0.0),
                                           rot_euler=(0, 0, _rng.uniform(0, 6.28)),
                                           scale=(s, s, s))],
            ))
    # Scatter rocks + fallen leaves (small scale maple leaves on ground)
    for i in range(12):
        x = _rng.uniform(-6, 6)
        y = _rng.uniform(-3, 8)
        s = _rng.uniform(0.2, 0.5)
        objects.append(SceneObject(
            name=f"rock_{i}", template="rock", material="mossy_rock",
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0.0),
                                       rot_euler=(0, 0, _rng.uniform(0, 6.28)),
                                       scale=(s, s, s * 0.6))],
        ))
    for i in range(10):
        x = _rng.uniform(-4, 4)
        y = _rng.uniform(0, 6)
        s = _rng.uniform(0.2, 0.35)
        mat = _rng.choice(("maple_leaf_red", "maple_leaf_orange",
                           "maple_leaf_yellow"))
        objects.append(SceneObject(
            name=f"fallen_leaf_{i}", template="maple_leaf", material=mat,
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0.02),
                                       rot_euler=(0, 0, _rng.uniform(0, 6.28)),
                                       scale=(s, s, s))],
        ))
    # Grass tuft scatter so the forest floor isn't a bare green plane.
    objects.extend(_scatter_grass_tufts(
        count=120, x_range=(-7, 7), y_range=(-2, 9),
        seed=61, exclude_radius=1.1, exclude_center=(0.0, 1.5),
        scale_range=(0.35, 0.65), prefix="leaf_forest_grass",
        include_shrubs=True,
    ))
    # Hero leaf tumbles across camera, right-to-left at ~eye level.
    objects.append(SceneObject(
        name="hero_leaf", template="maple_leaf", material="maple_leaf_red",
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(2.0, 1.8, 2.5),
                           rot_euler=(1.2, 0.3, 0.0), scale=(0.6,)*3),
            ObjectKeyframe(t=duration * 0.25, loc=(1.0, 1.6, 2.3),
                           rot_euler=(1.6, 0.7, 0.7), scale=(0.6,)*3),
            ObjectKeyframe(t=duration * 0.5, loc=(0.0, 1.5, 2.1),
                           rot_euler=(2.2, 1.2, 1.4), scale=(0.6,)*3),
            ObjectKeyframe(t=duration * 0.75, loc=(-1.0, 1.4, 1.9),
                           rot_euler=(2.9, 1.7, 2.1), scale=(0.6,)*3),
            ObjectKeyframe(t=duration, loc=(-2.0, 1.3, 1.7),
                           rot_euler=(3.5, 2.2, 2.8), scale=(0.6,)*3),
        ],
    ))
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            CameraKeyframe(t=0.0, loc=(0.6, -0.4, 2.9),
                           target=(2.0, 1.8, 2.4), fov=48.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.1, -0.4, 2.85),
                           target=(0.0, 1.5, 2.05), fov=48.0),
            CameraKeyframe(t=duration, loc=(-0.4, -0.4, 2.8),
                           target=(-2.0, 1.3, 1.65), fov=48.0),
        ],
        objects=objects,
        lights=[
            Light(kind="sun", loc=(-6, 10, 8), rot_euler=(1.1, 0, 0.7),
                  energy=3.5, color=(1.0, 0.82, 0.6)),
        ],
        hdri=_hdri_path("symmetrical_garden_02"),
        world_color=(0.6, 0.4, 0.3),
        cycles_samples=kw.get("cycles_samples", 48),
    )


def _story_leaf_lake(**kw) -> SceneSpec:
    """Shot 3: The leaf descends toward a still mirror lake. The water
    reflects the warm sky + autumn trees on the far shore. The leaf lands
    on the surface near the end."""
    duration = kw.get("duration", 6.0)
    objects: List[SceneObject] = []
    # Water surface — large and highly reflective.
    objects.append(SceneObject(
        name="lake", template="water_lake", material="water_lake",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, 0),
                                   scale=(1.0, 1.0, 1.0))],
    ))
    # Far-shore autumn oaks visible as a treeline along +Y
    import random as _rng_mod
    _rng = _rng_mod.Random(29)
    for i in range(10):
        x = _rng.uniform(-14, 14)
        y = _rng.uniform(12, 18)
        s = _rng.uniform(1.4, 2.4)
        objects.append(SceneObject(
            name=f"shore_oak_{i}", template="autumn_oak", material="",
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, -0.3),
                                       rot_euler=(0, 0, _rng.uniform(0, 6.28)),
                                       scale=(s, s, s))],
        ))
    # Hero leaf descends and lands on the water.
    objects.append(SceneObject(
        name="hero_leaf", template="maple_leaf", material="maple_leaf_orange",
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(-0.3, 1.2, 1.8),
                           rot_euler=(1.3, 0.2, 0.0), scale=(0.65,)*3),
            ObjectKeyframe(t=duration * 0.4, loc=(-0.1, 0.9, 1.0),
                           rot_euler=(1.7, 0.6, 0.6), scale=(0.65,)*3),
            ObjectKeyframe(t=duration * 0.75, loc=(0.1, 0.5, 0.15),
                           rot_euler=(2.1, 0.9, 1.0), scale=(0.65,)*3),
            # Touches water, flattens out (rot_x back toward π/2 so leaf
            # is horizontal on the surface).
            ObjectKeyframe(t=duration * 0.9, loc=(0.12, 0.45, 0.015),
                           rot_euler=(1.5708, 0, 1.1), scale=(0.65,)*3),
            ObjectKeyframe(t=duration, loc=(0.14, 0.45, 0.012),
                           rot_euler=(1.5708, 0, 1.15), scale=(0.65,)*3),
        ],
    ))
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            # Camera low (z=0.4) looking across water toward far shore; the
            # lake's near edge fills the bottom of the frame as a mirror.
            CameraKeyframe(t=0.0, loc=(0.0, -1.5, 1.8),
                           target=(-0.3, 1.2, 1.6), fov=46.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.0, -1.3, 1.1),
                           target=(0.0, 0.8, 0.5), fov=46.0),
            CameraKeyframe(t=duration, loc=(0.0, -1.1, 0.5),
                           target=(0.12, 0.45, 0.02), fov=40.0),
        ],
        objects=objects,
        lights=[
            Light(kind="sun", loc=(-5, 10, 6), rot_euler=(1.3, 0, 0.3),
                  energy=3.0, color=(1.0, 0.78, 0.5)),
        ],
        hdri=_hdri_path("kloppenheim_06_puresky"),
        world_color=(0.72, 0.58, 0.38),
        cycles_samples=kw.get("cycles_samples", 72),
    )


def _story_leaf_sunbeams(**kw) -> SceneSpec:
    """Shot 4: The leaf catches a shaft of warm autumn sunlight between
    trunks. Reuses the sunbeam mist cube strategy but with autumn-tuned
    foliage and a redder sun."""
    duration = kw.get("duration", 6.0)
    objects: List[SceneObject] = []
    objects.append(SceneObject(
        name="ground", template="ground_plane", material="moss_ground",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, 0.0), scale=(1,)*3)],
    ))
    # Mixed procedural trunks for sunbeams to slice between.
    for i, (loc, rot_z, s, tpl) in enumerate([
        ((-4.0, 5.5, 0), 0.3, 1.6, "autumn_oak"),
        (( 4.2, 6.0, 0), -0.4, 1.5, "autumn_oak"),
        ((-6.0, 9.0, 0), 0.8, 1.4, "tree_pine"),
        (( 6.0, 8.0, 0), -0.8, 1.4, "tree_pine"),
    ]):
        objects.append(SceneObject(
            name=f"tree_{i}", template=tpl, material="",
            keyframes=[ObjectKeyframe(t=0.0, loc=loc,
                                       rot_euler=(0, 0, rot_z),
                                       scale=(s, s, s))],
        ))
    # Dense volumetric mist in the beam path.
    objects.append(SceneObject(
        name="beam_mist", template="mist_volume", material="mist_volume_dense",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 2.2, 2.2),
                                   scale=(3.5, 4.0, 1.8))],
    ))
    # Autumn-floor grass + sorrel so the moss plane carries real geometry
    # under the backlit beams.
    objects.extend(_scatter_grass_tufts(
        count=85, x_range=(-7, 7), y_range=(-1, 8),
        seed=89, exclude_radius=1.3, exclude_center=(0.0, 3.0),
        scale_range=(0.3, 0.55), prefix="leaf_sunbeam_grass",
        include_shrubs=True,
    ))
    # Hero leaf drifts across the beam path from left to right.
    objects.append(SceneObject(
        name="hero_leaf", template="maple_leaf", material="maple_leaf_yellow",
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(-1.8, 2.5, 1.5),
                           rot_euler=(1.2, 0.3, -0.5), scale=(0.9,)*3),
            ObjectKeyframe(t=duration * 0.5, loc=(0.0, 2.3, 1.55),
                           rot_euler=(1.6, 0.7, 0.3), scale=(0.9,)*3),
            ObjectKeyframe(t=duration, loc=(1.8, 2.1, 1.6),
                           rot_euler=(2.0, 1.1, 1.1), scale=(0.9,)*3),
        ],
    ))
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            CameraKeyframe(t=0.0, loc=(-1.0, -0.6, 2.0),
                           target=(-1.5, 2.5, 1.5), fov=42.0),
            CameraKeyframe(t=duration * 0.5, loc=(0.1, -0.4, 2.05),
                           target=(0.0, 2.3, 1.55), fov=40.0),
            CameraKeyframe(t=duration, loc=(1.0, -0.2, 2.1),
                           target=(1.5, 2.1, 1.6), fov=38.0),
        ],
        objects=objects,
        lights=[
            # Warmer, redder sun to sell the autumn-afternoon feel.
            Light(kind="sun", loc=(-7, 10, 2.5), rot_euler=(1.48, 0, 0.4),
                  energy=40.0, color=(1.0, 0.68, 0.38)),
            Light(kind="spot", loc=(-5, 7, 3.5), rot_euler=(1.4, 0, 0.4),
                  energy=240.0, size=0.6, color=(1.0, 0.75, 0.48)),
            Light(kind="area", loc=(0.0, -2.0, 2.0), rot_euler=(1.3, 0, 0),
                  energy=80.0, size=2.0, color=(0.98, 0.88, 0.72)),
        ],
        hdri=_hdri_path("kloofendal_28d_misty"),
        world_color=(0.75, 0.55, 0.38),
        world_volume_density=0.0,
        cycles_samples=kw.get("cycles_samples", 72),
    )


def _story_leaf_landing(**kw) -> SceneSpec:
    """Shot 5: The leaf settles onto a mossy rock. Hero close-up finale."""
    duration = kw.get("duration", 6.0)
    objects: List[SceneObject] = []
    # Ground: moss, so the rock looks like it's on a forest floor.
    objects.append(SceneObject(
        name="ground", template="ground_plane", material="moss_ground",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0, -0.02),
                                   scale=(1,)*3)],
    ))
    # Hero rock centered under the leaf's landing point.
    objects.append(SceneObject(
        name="hero_rock", template="rock", material="mossy_rock",
        keyframes=[ObjectKeyframe(t=0.0, loc=(0, 0.3, 0.0),
                                   rot_euler=(0, 0, 0.4),
                                   scale=(0.8, 0.7, 0.45))],
    ))
    # A couple of smaller rocks for context.
    for i, (x, y, s, rz) in enumerate([
        (-0.6, 0.2, 0.3, 0.3),
        (0.5, 0.0, 0.25, -0.4),
        (-0.3, 0.8, 0.2, 0.9),
    ]):
        objects.append(SceneObject(
            name=f"ctx_rock_{i}", template="rock", material="mossy_rock",
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0.0),
                                       rot_euler=(0, 0, rz),
                                       scale=(s, s, s * 0.6))],
        ))
    # A few fallen leaves around for context.
    import random as _rng_mod
    _rng = _rng_mod.Random(13)
    for i in range(5):
        x = _rng.uniform(-0.8, 0.8)
        y = _rng.uniform(-0.2, 1.0)
        s = _rng.uniform(0.18, 0.28)
        mat = _rng.choice(("maple_leaf_red", "maple_leaf_orange",
                           "maple_leaf_yellow"))
        objects.append(SceneObject(
            name=f"fallen_leaf_{i}", template="maple_leaf", material=mat,
            keyframes=[ObjectKeyframe(t=0.0, loc=(x, y, 0.01),
                                       rot_euler=(0, 0, _rng.uniform(0, 6.28)),
                                       scale=(s, s, s))],
        ))
    # Small grass tufts around the hero rock. Tighter box than wide shots
    # because the finale camera dollies in to ~0.7m from the landing point.
    objects.extend(_scatter_grass_tufts(
        count=50, x_range=(-1.8, 1.8), y_range=(-0.6, 1.8),
        seed=23, exclude_radius=0.55, exclude_center=(0.0, 0.3),
        scale_range=(0.18, 0.4), prefix="landing_grass",
        include_shrubs=False,
    ))
    # Hero leaf descends, flattens onto the rock.
    objects.append(SceneObject(
        name="hero_leaf", template="maple_leaf", material="maple_leaf_red",
        keyframes=[
            ObjectKeyframe(t=0.0, loc=(0.4, 0.8, 1.4),
                           rot_euler=(1.1, 0.4, -0.3), scale=(0.5,)*3),
            ObjectKeyframe(t=duration * 0.4, loc=(0.25, 0.55, 0.7),
                           rot_euler=(1.4, 0.3, 0.1), scale=(0.5,)*3),
            ObjectKeyframe(t=duration * 0.75, loc=(0.1, 0.35, 0.25),
                           rot_euler=(1.55, 0.1, 0.3), scale=(0.52,)*3),
            # Flat on the rock (top surface roughly z=0.18)
            ObjectKeyframe(t=duration * 0.95, loc=(0.02, 0.32, 0.20),
                           rot_euler=(1.5708, 0, 0.35), scale=(0.52,)*3),
            ObjectKeyframe(t=duration, loc=(0.02, 0.32, 0.19),
                           rot_euler=(1.5708, 0, 0.37), scale=(0.52,)*3),
        ],
    ))
    return SceneSpec(
        duration=duration,
        fps=kw.get("fps", 16),
        resolution=kw.get("resolution", (544, 960)),
        camera_track=[
            CameraKeyframe(t=0.0, loc=(0.3, -1.6, 0.8),
                           target=(0.3, 0.6, 0.5), fov=42.0),
            CameraKeyframe(t=duration * 0.4, loc=(0.25, -1.3, 0.55),
                           target=(0.2, 0.5, 0.35), fov=38.0),
            CameraKeyframe(t=duration * 0.75, loc=(0.2, -1.0, 0.4),
                           target=(0.1, 0.35, 0.22), fov=34.0),
            CameraKeyframe(t=duration, loc=(0.18, -0.7, 0.3),
                           target=(0.02, 0.32, 0.20), fov=30.0),
        ],
        objects=objects,
        lights=[
            Light(kind="area", loc=(2.0, -2.0, 3.0),
                  rot_euler=(1.1, 0, 0.9),
                  energy=180.0, size=2.5, color=(1.0, 0.82, 0.58)),
            Light(kind="area", loc=(-2.5, -1.5, 2.5),
                  rot_euler=(1.1, 0, -0.8),
                  energy=100.0, size=2.5, color=(0.85, 0.75, 0.65)),
        ],
        hdri=_hdri_path("brown_photostudio_02"),
        world_color=(0.35, 0.22, 0.15),
        cycles_samples=kw.get("cycles_samples", 96),
    )


TEMPLATES: Dict[str, Dict] = {
    "paper_plane_city": {
        "factory": _tpl_paper_plane_city,
        "description": "Paper plane gliding over a rainy neon city at dusk.",
    },
    "paper_plane_sky": {
        "factory": _tpl_paper_plane_sky,
        "description": "Paper plane gliding across a cloudy sunset sky (no architecture).",
    },
    "story_desk_launch": {
        "factory": _story_desk_launch,
        "description": "Act 1 — paper plane lifts off a desk at dawn.",
    },
    "story_city_glide": {
        "factory": _story_city_glide,
        "description": "Act 2 — plane glides past a real rooftop skyline HDRI.",
    },
    "story_forest_fly": {
        "factory": _story_forest_fly,
        "description": "Act 3 — plane weaves between photoscanned pine trees.",
    },
    "story_sunbeams": {
        "factory": _story_sunbeams,
        "description": "Act 4 — close-up on the plane cutting through god rays.",
    },
    "story_hero_landing": {
        "factory": _story_hero_landing,
        "description": "Act 5 — plane descends and lands on an open book.",
    },
    "story_leaf_detach": {
        "factory": _story_leaf_detach,
        "description": "Leaf Act 1 — maple leaf detaches from a branch.",
    },
    "story_leaf_forest": {
        "factory": _story_leaf_forest,
        "description": "Leaf Act 2 — leaf tumbles through an autumn forest.",
    },
    "story_leaf_lake": {
        "factory": _story_leaf_lake,
        "description": "Leaf Act 3 — leaf descends onto a still mirror lake.",
    },
    "story_leaf_sunbeams": {
        "factory": _story_leaf_sunbeams,
        "description": "Leaf Act 4 — leaf catches a shaft of warm autumn sun.",
    },
    "story_leaf_landing": {
        "factory": _story_leaf_landing,
        "description": "Leaf Act 5 — leaf settles onto a mossy rock.",
    },
    "city_establish": {
        "factory": _tpl_city_establish,
        "description": "City shot 1: low wide establishing dolly down the avenue.",
    },
    "city_track": {
        "factory": _tpl_city_track,
        "description": "City shot 2: low tracking shot following the paper plane.",
    },
    "city_overhead": {
        "factory": _tpl_city_overhead,
        "description": "City shot 3: high drone pull-back over lit rooftops.",
    },
    "forest_walk": {
        "factory": _tpl_forest_walk,
        "description": "Slow walk through a forest in soft daylight.",
    },
    "product_shot": {
        "factory": _tpl_product_shot,
        "description": "Studio turntable around a product.",
    },
    "room_interior": {
        "factory": _tpl_room_interior,
        "description": "Interior room with a single hero object animation.",
    },
}


def list_templates() -> List[dict]:
    """Return template metadata for the UI's template picker."""
    return [
        {"id": k, "description": v["description"]}
        for k, v in TEMPLATES.items()
    ]


def load_template(template_id: str, **overrides) -> SceneSpec:
    if template_id not in TEMPLATES:
        raise KeyError(f"Unknown template '{template_id}'. Known: {list(TEMPLATES)}")
    spec = TEMPLATES[template_id]["factory"](**overrides)
    _auto_apply_dof(spec, template_id)
    return spec


_DOF_SHOT_RULES = {
    # Close-ups: aggressive DoF for cinematic feel.
    "story_desk_launch":   ("plane",     2.2),
    "story_hero_landing":  ("plane",     2.0),
    "story_leaf_detach":   ("hero_leaf", 2.2),
    "story_leaf_landing":  ("hero_leaf", 2.0),
    # Hero-in-environment mid shots: moderate f-stop so background still
    # softens but setting is readable.
    "story_sunbeams":      ("plane",     2.8),
    "story_forest_fly":    ("plane",     3.2),
    "story_leaf_forest":   ("hero_leaf", 2.8),
    "story_leaf_sunbeams": ("hero_leaf", 2.8),
    "story_leaf_lake":     ("hero_leaf", 3.2),
    # Wide landscape with skyline: deeper focus so towers stay crisp.
    "story_city_glide":    ("plane",     4.5),
}


def _auto_apply_dof(spec: "SceneSpec", template_id: str) -> None:
    """Apply shot-tuned DoF settings based on `_DOF_SHOT_RULES` lookup.

    Factories that already set `dof_focus_target` or `dof_fstop` explicitly
    keep those values; this only fills in the defaults. Centralising the
    DoF table here keeps the per-shot factories terse."""
    rule = _DOF_SHOT_RULES.get(template_id)
    if rule is None:
        return
    target_name, fstop = rule
    if spec.dof_focus_target is None:
        # Only apply if the named hero actually exists in the spec.
        if any(obj.name == target_name for obj in spec.objects):
            spec.dof_focus_target = target_name
    # Only stomp the default f-stop.
    if spec.dof_fstop == 2.8:
        spec.dof_fstop = fstop


# ---------------------------------------------------------------------------
# Subprocess driver (the API server uses this)
# ---------------------------------------------------------------------------

def render_subprocess(
    spec: SceneSpec,
    out_dir: str,
    python_exe: Optional[str] = None,
    blender_exe: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    timeout_s: int = 1800,
) -> List[str]:
    """Render ``spec`` in a separate process. Returns the list of RGB PNG
    paths (f_00001.png, ...). The sibling depth PNG and normal PNG live next
    to each RGB frame.

    Spawning strategy, in priority order:

    1. ``blender_exe`` or $BLENDER_EXE set → headless Blender CLI.
    2. ``python_exe`` or current interpreter with ``import bpy`` succeeds →
       run this file as a module.
    3. Raise.
    """
    os.makedirs(out_dir, exist_ok=True)
    spec_path = os.path.join(out_dir, "scene_spec.json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(spec.to_dict(), f, indent=2)

    blender = blender_exe or os.environ.get("BLENDER_EXE") or shutil.which("blender")
    if blender:
        cmd = [blender, "--background", "--python", __file__, "--",
               "--spec", spec_path, "--out", out_dir]
    else:
        py = python_exe or sys.executable
        # Verify bpy is importable. Doing it here lets us give a clear error.
        probe = subprocess.run(
            [py, "-c", "import bpy, sys; sys.stdout.write(bpy.app.version_string)"],
            capture_output=True, text=True, timeout=30,
        )
        if probe.returncode != 0:
            raise RuntimeError(
                "Blender is not available. Install the bpy pip module "
                "(`pip install bpy==4.2.0`) or install Blender and set "
                "BLENDER_EXE. probe stderr: " + probe.stderr.strip()[:500]
            )
        cmd = [py, __file__, "render", "--spec", spec_path, "--out", out_dir]

    logger.info("blender_renderer: launching %s", cmd[:2])
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    n_total = spec.num_frames
    # Stage progress buckets (reserved frame count 0): a few % points each so
    # the UI shows meaningful movement during scene build before the first
    # render frame appears. `render_subprocess` reports `cur/total` to its
    # callback as "frames completed out of total"; stage events reuse `cur=0`
    # with a descriptive message so the outer pipeline keeps mapping to its
    # 0-30% Blender bucket while the message tells the user what's happening.
    stage_labels = {
        "init":       "Starting Blender...",
        "world":      "Setting up world...",
        "camera":     "Setting up camera...",
        "lights":     "Placing lights...",
        "compositor": "Wiring depth + normal passes...",
    }

    def _emit(cur, total, msg):
        if progress_callback:
            progress_callback(int(cur), int(total), msg)

    try:
        for line in iter(proc.stdout.readline, ""):
            line = line.rstrip()
            if not line:
                continue
            if line.startswith("PROGRESS "):
                try:
                    cur_s, total_s = line.split(" ", 1)[1].split("/")
                    cur, total = int(cur_s), int(total_s)
                    _emit(cur, total, f"Rendering frame {cur}/{total}")
                except Exception:
                    pass
            elif line.startswith("BUILD "):
                try:
                    body = line[len("BUILD "):]
                    pair, name = body.split(" ", 1)
                    i_s, n_s = pair.split("/")
                    _emit(0, n_total, f"Building object {i_s}/{n_s} ({name})")
                except Exception:
                    pass
            elif line.startswith("STAGE "):
                stage = line[len("STAGE "):].split(" ", 1)[0]
                if stage == "render":
                    _emit(0, n_total, "Starting first frame...")
                elif stage in stage_labels:
                    _emit(0, n_total, stage_labels[stage])
                else:
                    _emit(0, n_total, f"Stage: {stage}")
            else:
                logger.debug("blender: %s", line)
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise RuntimeError(f"Blender render exceeded {timeout_s}s")
    if proc.returncode != 0:
        raise RuntimeError(f"Blender render failed with exit code {proc.returncode}")

    frames = sorted(str(p) for p in Path(out_dir).glob("f_*.png")
                    if "_depth" not in p.name
                    and "_normal" not in p.name
                    and "_mask" not in p.name)
    if len(frames) != n_total:
        logger.warning("Expected %d frames but found %d in %s",
                       n_total, len(frames), out_dir)
    return frames


# ---------------------------------------------------------------------------
# In-process renderer (used by the worker subprocess — NOT by the API server)
# ---------------------------------------------------------------------------

def render_in_process(
    spec: SceneSpec,
    out_dir: str,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> List[str]:
    """Build and render the scene inside the current Python interpreter.

    Requires ``bpy`` importable. The API server does NOT call this directly —
    it goes through ``render_subprocess``.

    Stdout contract (parsed by ``render_subprocess``):
    - ``STAGE <label>`` — the renderer entered a named stage (world, camera,
      objects, compositor, render). The parent process maps these to
      informational progress-messages so the UI shows real activity before
      the per-frame PROGRESS lines start arriving.
    - ``BUILD i/n <name>`` — building object ``i`` of ``n`` (scene geometry).
      These can take a long time for composite templates (city_block, etc.).
    - ``PROGRESS cur/total`` — frame ``cur`` of ``total`` has finished
      rendering. This is the primary progress signal.
    """
    import bpy  # noqa: E402 - lazy, so module stays importable without bpy

    os.makedirs(out_dir, exist_ok=True)
    print("STAGE init", flush=True)
    _reset_scene(bpy)
    scene = bpy.context.scene

    print("STAGE world", flush=True)
    _apply_render_settings(scene, spec)
    _apply_world(scene, spec)
    # Objects first so the camera's DoF focus_object can resolve. When the
    # camera was built before the hero, bpy.data.objects.get(name) returned
    # None and DoF stayed disabled.
    n_objs = len(spec.objects)
    for i, obj in enumerate(spec.objects):
        print(f"BUILD {i + 1}/{n_objs} {obj.name}", flush=True)
        _add_object(scene, obj, spec)
    print("STAGE camera", flush=True)
    _apply_camera_track(scene, spec)
    print("STAGE lights", flush=True)
    for light in spec.lights:
        _add_light(scene, light)
    print("STAGE compositor", flush=True)
    _setup_aov_compositor(scene, out_dir, spec)

    n_total = spec.num_frames
    print(f"STAGE render {n_total}", flush=True)
    for i in range(n_total):
        frame_num = i + 1
        scene.frame_set(frame_num)
        scene.render.filepath = os.path.join(out_dir, f"f_{frame_num:05d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"PROGRESS {frame_num}/{n_total}", flush=True)
        if progress_callback:
            progress_callback(frame_num, n_total, f"frame {frame_num}/{n_total}")

    return sorted(str(p) for p in Path(out_dir).glob("f_*.png")
                  if "_depth" not in p.name and "_normal" not in p.name)


# ---------------------------------------------------------------------------
# bpy helpers (all lazy — only called by render_in_process)
# ---------------------------------------------------------------------------

def _reset_scene(bpy):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Ensure a scene exists.
    if not bpy.data.scenes:
        bpy.data.scenes.new("Scene")
    bpy.context.window.scene = bpy.data.scenes[0]


def _apply_render_settings(scene, spec: SceneSpec):
    scene.render.engine = spec.engine
    scene.render.resolution_x = int(spec.resolution[0])
    scene.render.resolution_y = int(spec.resolution[1])
    scene.render.fps = int(spec.fps)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.frame_start = 1
    scene.frame_end = spec.num_frames
    if spec.engine == "CYCLES":
        scene.cycles.samples = int(spec.cycles_samples)
        scene.cycles.use_denoising = True
        try:
            scene.cycles.denoiser = spec.denoiser
        except Exception:
            pass
        # 180° shutter is the film-standard motion blur that separates
        # photographed motion from stuttery CG motion.
        try:
            scene.render.use_motion_blur = True
            scene.render.motion_blur_shutter = float(spec.motion_blur_shutter)
            scene.cycles.motion_blur_position = "CENTER"
        except AttributeError:
            pass
    # View transform + Look + exposure. AgX replaces Filmic for better
    # hue retention in highlights (foliage greens, skin tones, warm suns).
    try:
        scene.view_settings.view_transform = spec.view_transform
    except Exception:
        pass
    try:
        scene.view_settings.look = spec.look
    except Exception:
        # Some view transforms don't carry the look name; fall back silently.
        try:
            scene.view_settings.look = "None"
        except Exception:
            pass
    try:
        scene.view_settings.exposure = float(spec.exposure)
    except Exception:
        pass
    # View layer: enable Z, Normal, and Object-Index passes. The object-index
    # pass drives the hero mask the compositor writes (see
    # `_setup_aov_compositor`); it always on so templates that opt in a hero
    # object work without additional wiring.
    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    vl.use_pass_object_index = True


def _apply_world(scene, spec: SceneSpec):
    """Build the world shader. Supports:

    - `hdri`: an absolute path to a .hdr/.exr environment map (takes precedence).
    - `sky`: procedural presets built on the Nishita sky model:
        * sky_dusk — low sun, orange horizon, blue zenith. City night mood.
        * sky_night — very dim, deep blue. Rendering is mostly driven by
          added lights and emissive window materials.
        * sky_golden_hour — low warm sun for backlight / god rays.
        * sky_overcast — Nishita with neutral sun, dialed-down intensity.
        * studio_white — bright even background for product shots.
    - `color` (default): flat `world_color` background at strength 1.

    `world_volume_density > 0` adds a world-level Volume Scatter so sun beams
    become visible god rays, city streetlights cast halos, etc.
    """
    import bpy
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputWorld")

    # ---- Surface shader ----
    if spec.hdri and os.path.isfile(spec.hdri):
        env = nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(spec.hdri)
        bg = nodes.new("ShaderNodeBackground")
        bg.inputs[1].default_value = 1.0
        links.new(env.outputs[0], bg.inputs[0])
        links.new(bg.outputs[0], out.inputs[0])
    elif spec.sky in ("sky_dusk", "sky_night", "sky_golden_hour",
                      "sky_overcast", "studio_white"):
        _build_procedural_sky(nt, out, spec)
    else:
        bg = nodes.new("ShaderNodeBackground")
        bg.inputs[0].default_value = (*spec.world_color, 1.0)
        bg.inputs[1].default_value = 1.0
        links.new(bg.outputs[0], out.inputs[0])

    # ---- Optional world volume (god rays, atmospheric haze) ----
    if spec.world_volume_density > 0:
        scat = nodes.new("ShaderNodeVolumeScatter")
        scat.inputs["Density"].default_value = float(spec.world_volume_density)
        scat.inputs["Color"].default_value = (*spec.world_volume_color, 1.0)
        links.new(scat.outputs[0], out.inputs["Volume"])


def _build_procedural_sky(nt, out, spec: SceneSpec):
    """Wire a Nishita sky (or neutral studio background) into `out`."""
    nodes = nt.nodes
    links = nt.links

    if spec.sky == "studio_white":
        bg = nodes.new("ShaderNodeBackground")
        bg.inputs[0].default_value = (0.95, 0.95, 0.95, 1.0)
        bg.inputs[1].default_value = 1.6
        links.new(bg.outputs[0], out.inputs[0])
        return

    sky = nodes.new("ShaderNodeTexSky")
    # Nishita is available from Blender 2.90+; fallback to the type's default
    # (`PREETHAM`) if the attribute isn't settable on this build.
    try:
        sky.sky_type = "NISHITA"
    except Exception:
        pass

    presets = {
        # Dusk: sun just above the horizon, warm scatter, strong enough that
        # the upper half of a city-flyby frame reads as sky (not black).
        "sky_dusk":          {"sun_elevation": 0.18, "sun_rotation": 1.8,
                              "air_density": 1.3, "dust_density": 2.0,
                              "ozone_density": 1.0, "strength": 4.5},
        "sky_night":         {"sun_elevation": -0.15, "sun_rotation": 1.5,
                              "air_density": 1.0, "dust_density": 1.0,
                              "ozone_density": 2.0, "strength": 0.25},
        # Golden hour: higher sun so shadows don't go pitch black and the
        # sky gradient reads cleanly top-to-bottom.
        "sky_golden_hour":   {"sun_elevation": 0.22, "sun_rotation": 2.0,
                              "air_density": 1.0, "dust_density": 1.8,
                              "ozone_density": 1.0, "strength": 1.8},
        "sky_overcast":      {"sun_elevation": 0.7, "sun_rotation": 0.5,
                              "air_density": 2.0, "dust_density": 10.0,
                              "ozone_density": 1.5, "strength": 0.9},
    }
    cfg = presets.get(spec.sky, presets["sky_dusk"])

    for attr, val in cfg.items():
        if attr == "strength":
            continue
        try:
            setattr(sky, attr, float(val))
        except Exception:
            pass

    bg = nodes.new("ShaderNodeBackground")
    bg.inputs[1].default_value = float(cfg.get("strength", 1.0))
    links.new(sky.outputs[0], bg.inputs[0])
    links.new(bg.outputs[0], out.inputs[0])


def _apply_camera_track(scene, spec: SceneSpec):
    import bpy
    import mathutils
    cam_data = bpy.data.cameras.new("Camera")
    # Full-frame 36×24mm sensor. Our FOV is specified vertically and
    # `_fov_to_mm` uses the 24mm vertical dimension unchanged, so this
    # switch does not alter scene framing.
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_width = float(spec.dof_sensor_width)
    cam_data.sensor_height = 24.0
    # Depth of field: when a focus_target is named, aim focus at that
    # object's position and animate focus_distance to follow it over time.
    focus_obj = None
    if spec.dof_focus_target:
        focus_obj = bpy.data.objects.get(spec.dof_focus_target)
    cam_data.dof.use_dof = focus_obj is not None
    try:
        cam_data.dof.aperture_fstop = float(spec.dof_fstop)
    except AttributeError:
        pass
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    # One keyframe at frame 1 if no track provided.
    track = spec.camera_track or [CameraKeyframe(t=0.0)]
    for kf in track:
        frame = max(1, int(round(kf.t * spec.fps)) + 1)
        cam.location = kf.loc
        _track_to(cam, kf.target)
        cam.data.lens = _fov_to_mm(kf.fov, spec.resolution[1])
        cam.keyframe_insert(data_path="location", frame=frame)
        cam.keyframe_insert(data_path="rotation_euler", frame=frame)
        cam.data.keyframe_insert(data_path="lens", frame=frame)
        # Animate focus distance to the camera→target distance at this
        # keyframe when no explicit focus object: a sensible fallback that
        # keeps the camera's own target in focus.
        if focus_obj is None:
            d = (mathutils.Vector(kf.target) - mathutils.Vector(kf.loc)).length
            cam_data.dof.focus_distance = max(0.05, float(d))
    # When a focus object is named, drive focus_distance from its position
    # at render-time via a constraint: use bpy "Track To"-style by setting
    # the camera's dof.focus_object. This is the cleanest Blender-native
    # way and the focus follows the object every frame automatically.
    if focus_obj is not None:
        cam_data.dof.focus_object = focus_obj


def _track_to(obj, target: Vec3):
    import mathutils  # provided by Blender's Python
    direction = mathutils.Vector(target) - mathutils.Vector(obj.location)
    rot = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot.to_euler()


def _fov_to_mm(fov_deg: float, sensor_h_px: int, sensor_h_mm: float = 24.0) -> float:
    # Blender's camera uses sensor-based FoV. Keep sensor at 24mm (default),
    # compute lens from vertical FoV.
    return (sensor_h_mm / 2.0) / math.tan(math.radians(fov_deg / 2.0))


HERO_PASS_INDEX = 1  # mask index assigned to every hero mesh; read by compositor


def _tag_hero_recursive(obj, index: int) -> None:
    """Assign `pass_index` to this object and every descendant mesh so the
    compositor's IDMask node picks up the whole hero, including Empty-parented
    templates (city_block, tree_grove, paper_plane after GLTF import)."""
    try:
        obj.pass_index = index
    except AttributeError:
        pass
    for child in getattr(obj, "children", []) or []:
        _tag_hero_recursive(child, index)


def _add_object(scene, obj: SceneObject, spec: SceneSpec):
    import bpy
    mesh_obj = _make_primitive(bpy, obj.template, obj.name, obj.asset_path)
    # bpy.ops.mesh.primitive_* ALREADY links into the active collection;
    # Empty-parent objects (city_block, tree_grove) are linked inside
    # _make_primitive before return. Don't double-link.
    if mesh_obj.name not in scene.collection.objects:
        scene.collection.objects.link(mesh_obj)
    _apply_material(mesh_obj, obj.material)
    if getattr(obj, "hero", False):
        _tag_hero_recursive(mesh_obj, HERO_PASS_INDEX)

    kfs = obj.keyframes or [ObjectKeyframe(t=0.0)]
    for kf in kfs:
        frame = max(1, int(round(kf.t * spec.fps)) + 1)
        mesh_obj.location = kf.loc
        mesh_obj.rotation_euler = kf.rot_euler
        mesh_obj.scale = kf.scale
        mesh_obj.keyframe_insert("location", frame=frame)
        mesh_obj.keyframe_insert("rotation_euler", frame=frame)
        mesh_obj.keyframe_insert("scale", frame=frame)


def _make_primitive(bpy, template: str, name: str, asset_path: Optional[str] = None):
    """Create a (possibly composite) mesh object for the given template id.

    Returns either the active mesh object (for single primitives) or an Empty
    parent (for procedural groups like `city_block`). `_add_object` keyframes
    whichever is returned, so parented children inherit motion.

    Known templates: cube/box, plane/floor, sphere/uv_sphere, cylinder,
    paper_plane, city_block, tall_building, midrise_building, glass_tower,
    wet_street, neon_sign, street_lamp, tree_pine, tree_oak, tree_grove,
    rock, grass_patch, studio_backdrop, pedestal, hero_vase, wall_segment,
    window_pane, floor_hardwood, ceiling, floor_lamp, sofa, coffee_table,
    rug, room_shell, mist_volume, ground_plane, gltf_asset. Unknown → cube.
    """
    kind = template.lower()

    # --- external gltf/glb asset --------------------------------------------
    if kind == "gltf_asset":
        if not asset_path or not os.path.isfile(asset_path):
            raise RuntimeError(
                f"gltf_asset '{name}' needs asset_path pointing to an existing "
                f".gltf/.glb; got {asset_path!r}"
            )
        return _import_gltf_asset(bpy, asset_path, name)

    # --- simple primitives ---------------------------------------------------
    if kind in ("cube", "box"):
        bpy.ops.mesh.primitive_cube_add()
    elif kind in ("plane", "floor"):
        bpy.ops.mesh.primitive_plane_add()
    elif kind in ("sphere", "uv_sphere"):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)
    elif kind in ("cylinder",):
        bpy.ops.mesh.primitive_cylinder_add(vertices=32)
    elif kind in ("paper_plane",):
        return _build_paper_plane(bpy, name)
    elif kind in ("wall_segment",):
        bpy.ops.mesh.primitive_cube_add()
    elif kind in ("window_pane",):
        bpy.ops.mesh.primitive_plane_add()
    elif kind in ("pedestal",):
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.6, depth=0.3)
    elif kind in ("floor_hardwood", "rug", "ceiling", "wet_street", "neon_sign", "grass_patch"):
        bpy.ops.mesh.primitive_plane_add()

    # --- composites ----------------------------------------------------------
    elif kind == "city_block":
        return _build_city_block(bpy, name)
    elif kind == "tall_building":
        return _build_tall_building(bpy, name)
    elif kind == "midrise_building":
        return _build_midrise_building(bpy, name)
    elif kind == "glass_tower":
        return _build_glass_tower(bpy, name)
    elif kind == "street_lamp":
        return _build_street_lamp(bpy, name)
    elif kind == "tree_pine":
        return _build_pine_tree(bpy, name)
    elif kind == "tree_oak":
        return _build_oak_tree(bpy, name)
    elif kind == "tree_grove":
        return _build_tree_grove(bpy, name)
    elif kind == "rock":
        return _build_rock(bpy, name)
    elif kind == "studio_backdrop":
        return _build_studio_backdrop(bpy, name)
    elif kind == "hero_vase":
        return _build_hero_vase(bpy, name)
    elif kind == "floor_lamp":
        return _build_floor_lamp(bpy, name)
    elif kind == "sofa":
        return _build_sofa(bpy, name)
    elif kind == "coffee_table":
        return _build_coffee_table(bpy, name)
    elif kind == "mist_volume":
        return _build_mist_volume(bpy, name)
    elif kind == "ground_plane":
        return _build_ground_plane(bpy, name)
    elif kind == "maple_leaf":
        return _build_maple_leaf(bpy, name)
    elif kind == "autumn_oak":
        return _build_autumn_oak_tree(bpy, name)
    elif kind == "water_lake":
        return _build_water_lake(bpy, name)
    elif kind == "branch":
        return _build_branch(bpy, name)
    elif kind == "room_shell":
        return _build_room_shell(bpy, name)
    else:
        bpy.ops.mesh.primitive_cube_add()

    obj = bpy.context.active_object
    obj.name = name
    return obj


# ---------------------------------------------------------------------------
# Composite primitive builders — each returns the root object (or Empty parent)
# ---------------------------------------------------------------------------

def _new_empty(bpy, name: str):
    """A linked, named Empty to parent composite geometry under."""
    parent = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(parent)
    return parent


def _add_cube(bpy, location, scale, parent=None, material=None):
    bpy.ops.mesh.primitive_cube_add(location=location)
    obj = bpy.context.active_object
    obj.scale = scale
    if parent is not None:
        obj.parent = parent
    if material is not None:
        _apply_material(obj, material, force=True)
    return obj


def _add_cyl(bpy, location, radius, depth, parent=None, material=None, vertices=16):
    bpy.ops.mesh.primitive_cylinder_add(location=location, radius=radius,
                                        depth=depth, vertices=vertices)
    obj = bpy.context.active_object
    if parent is not None:
        obj.parent = parent
    if material is not None:
        _apply_material(obj, material, force=True)
    return obj


def _add_cone(bpy, location, radius, depth, parent=None, material=None, vertices=12):
    bpy.ops.mesh.primitive_cone_add(location=location, radius1=radius,
                                    depth=depth, vertices=vertices)
    obj = bpy.context.active_object
    if parent is not None:
        obj.parent = parent
    if material is not None:
        _apply_material(obj, material, force=True)
    return obj


def _add_sphere(bpy, location, radius, parent=None, material=None, subdiv=2):
    bpy.ops.mesh.primitive_ico_sphere_add(location=location, radius=radius,
                                          subdivisions=subdiv)
    obj = bpy.context.active_object
    if parent is not None:
        obj.parent = parent
    if material is not None:
        _apply_material(obj, material, force=True)
    return obj


def _add_plane(bpy, location, scale, parent=None, material=None, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_plane_add(location=location, rotation=rot)
    obj = bpy.context.active_object
    obj.scale = scale
    if parent is not None:
        obj.parent = parent
    if material is not None:
        _apply_material(obj, material, force=True)
    return obj


def _flip_normals(bpy, mesh_obj):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh_obj.data)
    for f in bm.faces:
        f.normal_flip()
    bm.to_mesh(mesh_obj.data)
    bm.free()


_GLTF_IMPORT_CACHE: Dict[str, List[str]] = {}


def _import_gltf_asset(bpy, asset_path: str, name: str):
    """Import a .gltf/.glb from disk and return an Empty that parents every
    top-level object the import brought in.

    First call for a given path does a real file import and records the mesh
    data-block names. Subsequent calls for the same path REUSE those data
    blocks: fresh Object wrappers are created that share the same Mesh,
    Material and Image — Blender's native instancing. This cuts scatter
    load time from O(N·import) to O(N·object-create), which is a 100×+
    speedup for the 40-ish grass clumps we scatter per outdoor shot, and
    cuts render memory proportionally (one copy of the mesh, N transforms).

    Imported materials are preserved — _apply_material will leave meshes
    that already carry a material alone.
    """
    ext = asset_path.lower()
    if ext.endswith(".glb") or ext.endswith(".gltf"):
        importer = "gltf"
    elif ext.endswith(".obj"):
        importer = "obj"
    elif ext.endswith(".fbx"):
        importer = "fbx"
    else:
        raise RuntimeError(f"Unsupported asset extension for {asset_path!r}")

    cached_mesh_names = _GLTF_IMPORT_CACHE.get(asset_path)
    if cached_mesh_names:
        # Instance path: create new Object wrappers sharing the cached Mesh
        # data-blocks. Each new Object gets its own Transform, parented under
        # a fresh Empty so the caller can keyframe it independently.
        parent = _new_empty(bpy, name)
        scene_coll = bpy.context.scene.collection
        for mesh_name in cached_mesh_names:
            mesh = bpy.data.meshes.get(mesh_name)
            if mesh is None:
                continue  # Mesh was deleted; fall back to full import below.
            inst = bpy.data.objects.new(f"{name}_inst_{mesh_name[:16]}", mesh)
            scene_coll.objects.link(inst)
            inst.parent = parent
        if parent.children:
            return parent
        # If every cached mesh went missing, drop the cache and re-import.
        _GLTF_IMPORT_CACHE.pop(asset_path, None)

    before = set(bpy.data.objects)
    if importer == "gltf":
        bpy.ops.import_scene.gltf(filepath=asset_path)
    elif importer == "obj":
        bpy.ops.wm.obj_import(filepath=asset_path)
    else:
        bpy.ops.import_scene.fbx(filepath=asset_path)
    new_objs = [o for o in bpy.data.objects if o not in before]
    parent = _new_empty(bpy, name)
    mesh_names: List[str] = []
    for obj in new_objs:
        if obj.parent is None:
            obj.parent = parent
        if obj.type == "MESH" and obj.data is not None:
            mesh_names.append(obj.data.name)
    _GLTF_IMPORT_CACHE[asset_path] = mesh_names
    return parent


def _build_paper_plane(bpy, name: str):
    """Build a folded paper-dart airplane via bmesh.

    Reads clearly as origami: long sharp nose, tall central spine with a
    visible overlapping-paper ridge, wide swept wings with real dihedral
    (wings slope DOWN from the spine, as in a classic folded dart), and
    a slim keel beneath the fuselage so the belly isn't a flat panel.

    Axes: +X = span (right), +Y = forward (nose), +Z = up.
    Overall size: ~1.4m long × 0.84m span × 0.2m tall.
    """
    import bmesh
    import mathutils
    mesh = bpy.data.meshes.new(name + "_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()

    # Half-plane symmetric about X=0.  Verts (mirror -> sign flip on X):
    #                                ^ +Y (forward, nose at top)
    #                                |
    #                              [NOSE]
    #                              /  \
    #                         N_bot    N_bot_mirror   (nose underside)
    #                            \    /
    #                        SPINE_fwd   (spine ridge pinches toward nose)
    #                           /  |  \
    #                     WR_fwd   |   WL_fwd           (wing roots, ride spine)
    #                      /       |       \
    #                    WR        |        WL         (wing-tip leading corners)
    #                      \       |       /
    #                       \  SPINE_back  /           (ridge peak at tail)
    #                        WR_bk |  WL_bk            (wing-tip trailing corners)
    #                            \ | /
    #                             TAIL                 (tail notch)
    def v(x, y, z):
        return mathutils.Vector((x, y, z))
    # Dart proportions: nose region is ~60% of total length (sharp pointed
    # cone), fuselage/wing region ~40% (the back). Wingspan narrower than
    # length so the dart silhouette reads from the side.
    # fuselage / spine
    nose        = v( 0.00,  0.80,  0.02)   # sharp pointed nose, well forward
    n_bot_r     = v( 0.02,  0.55, -0.02)   # nose underside flap (right)
    n_bot_l     = v(-0.02,  0.55, -0.02)
    spine_fwd   = v( 0.00,  0.25,  0.11)   # top ridge peak, further back
    spine_back  = v( 0.00, -0.40,  0.09)   # top ridge rear
    tail        = v( 0.00, -0.50,  0.02)   # tail notch (shorter back section)
    keel_fwd    = v( 0.00,  0.25, -0.08)   # keel, forward
    keel_back   = v( 0.00, -0.40, -0.03)   # keel, back
    # wings, right side (mirror for left) — narrower span, swept
    wr_root_fwd = v( 0.025, 0.25,  0.08)   # wing root, forward, tucked to spine
    wr_tip_fwd  = v( 0.22,  0.00, -0.03)   # wing-tip leading corner
    wr_tip_back = v( 0.28, -0.40, -0.02)   # wing-tip trailing corner
    wr_root_bk  = v( 0.025, -0.40, 0.055)  # wing root at tail
    # left mirror
    wl_root_fwd = v(-wr_root_fwd.x, wr_root_fwd.y, wr_root_fwd.z)
    wl_tip_fwd  = v(-wr_tip_fwd.x,  wr_tip_fwd.y,  wr_tip_fwd.z)
    wl_tip_back = v(-wr_tip_back.x, wr_tip_back.y, wr_tip_back.z)
    wl_root_bk  = v(-wr_root_bk.x,  wr_root_bk.y,  wr_root_bk.z)

    verts = {
        "nose": bm.verts.new(nose),
        "n_bot_r": bm.verts.new(n_bot_r),
        "n_bot_l": bm.verts.new(n_bot_l),
        "spine_fwd": bm.verts.new(spine_fwd),
        "spine_back": bm.verts.new(spine_back),
        "tail": bm.verts.new(tail),
        "keel_fwd": bm.verts.new(keel_fwd),
        "keel_back": bm.verts.new(keel_back),
        "wr_root_fwd": bm.verts.new(wr_root_fwd),
        "wr_tip_fwd": bm.verts.new(wr_tip_fwd),
        "wr_tip_back": bm.verts.new(wr_tip_back),
        "wr_root_bk": bm.verts.new(wr_root_bk),
        "wl_root_fwd": bm.verts.new(wl_root_fwd),
        "wl_tip_fwd": bm.verts.new(wl_tip_fwd),
        "wl_tip_back": bm.verts.new(wl_tip_back),
        "wl_root_bk": bm.verts.new(wl_root_bk),
    }

    def face(*keys):
        bm.faces.new([verts[k] for k in keys])

    # --- nose (right side) ------------------------------------------------
    # The nose is a 4-triangle pyramid: top-right, top-left, bottom-right,
    # bottom-left, meeting at the sharp [nose] vertex.
    face("nose", "spine_fwd", "wr_root_fwd")
    face("nose", "wl_root_fwd", "spine_fwd")
    face("nose", "wr_root_fwd", "n_bot_r")
    face("nose", "n_bot_l", "wl_root_fwd")
    # nose underside (small flap between the two bottom folds)
    face("n_bot_r", "wr_root_fwd", "keel_fwd")
    face("n_bot_r", "keel_fwd", "n_bot_l")
    face("n_bot_l", "keel_fwd", "wl_root_fwd")

    # --- top of right wing (slopes down from spine to tip) ---------------
    face("spine_fwd", "wr_tip_fwd", "wr_root_fwd")
    face("spine_fwd", "spine_back", "wr_tip_fwd")
    face("spine_back", "wr_tip_back", "wr_tip_fwd")
    face("spine_back", "wr_root_bk", "wr_tip_back")

    # --- top of left wing (mirror) ---------------------------------------
    face("spine_fwd", "wl_root_fwd", "wl_tip_fwd")
    face("spine_fwd", "wl_tip_fwd", "spine_back")
    face("spine_back", "wl_tip_fwd", "wl_tip_back")
    face("spine_back", "wl_tip_back", "wl_root_bk")

    # --- underside of right wing (connects wing tip edge to keel) -------
    face("wr_root_fwd", "wr_tip_fwd", "keel_fwd")
    face("keel_fwd", "wr_tip_fwd", "wr_tip_back")
    face("keel_fwd", "wr_tip_back", "keel_back")
    face("keel_back", "wr_tip_back", "wr_root_bk")

    # --- underside of left wing (mirror) --------------------------------
    face("wl_root_fwd", "keel_fwd", "wl_tip_fwd")
    face("keel_fwd", "wl_tip_back", "wl_tip_fwd")
    face("keel_fwd", "keel_back", "wl_tip_back")
    face("keel_back", "wl_root_bk", "wl_tip_back")

    # --- tail cap (spine ridge pinches back into tail notch) ------------
    face("spine_back", "wr_root_bk", "tail")
    face("spine_back", "tail", "wl_root_bk")
    face("tail", "wr_root_bk", "keel_back")
    face("tail", "keel_back", "wl_root_bk")

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    # Soft shading on every poly, combined with auto-smooth at a narrow angle
    # so the fold creases (spine, keel, wing-root) stay crisp while the flat
    # faces lose their harsh facet look. Without this the plane reads as a
    # faceted origami toy; with it, it reads as real folded paper.
    for poly in mesh.polygons:
        poly.use_smooth = True
    try:
        mesh.use_auto_smooth = True
        mesh.auto_smooth_angle = math.radians(30)
    except AttributeError:
        pass
    return obj


def _build_tall_building(bpy, name: str):
    """A ~30-40m tall tower with a more architectural facade: concrete core,
    recessed window ribbons with horizontal floor slabs between them,
    occasional vertical accent stripe, crown detail. Per-instance RNG seed
    from the name so each building looks distinct."""
    import random
    seed = sum(ord(c) for c in name)
    rng = random.Random(seed)
    parent = _new_empty(bpy, name)

    w = rng.uniform(1.5, 2.6)   # footprint half-width
    d = rng.uniform(1.5, 2.6)   # footprint half-depth
    h = rng.uniform(12.0, 24.0)  # height in metres

    # Core concrete slab
    _add_cube(bpy, (0, 0, h / 2), (w, d, h / 2), parent=parent, material="concrete")

    # Crown: slightly inset cap + optional antenna/spire
    _add_cube(bpy, (0, 0, h + 0.25), (w * 0.72, d * 0.72, 0.25), parent=parent,
              material="concrete")
    if rng.random() < 0.4:
        _add_cyl(bpy, (0, 0, h + 1.5), radius=0.08, depth=2.0,
                 parent=parent, material="brass")

    def _window_mat(r):
        v = r.random()
        if v < 0.12:
            return "concrete"
        if v < 0.55:
            return "window_glow_warm"
        return "window_glow_cold"

    # Facade grid — floors subdivided by horizontal concrete bands and
    # windows recessed INWARD (negative projection of 0.015m) so they read
    # as glass panes set into the wall rather than panels stuck onto it.
    # One continuous vertical column may be given an accent strip of
    # continuous emissive glass (modern tower aesthetic).
    floors = max(4, min(10, int(h / 1.8)))
    cols = max(3, min(5, int(w / 0.55)))
    floor_h = h / (floors + 1)
    win_h = floor_h * 0.62
    accent_col = rng.randint(0, cols - 1) if rng.random() < 0.35 else -1

    for f in range(1, floors + 1):
        z = f * floor_h
        # Horizontal floor-slab bands (thin concrete strips) only every other
        # floor so vertical ribbons of glass can form between them.
        if f % 2 == 0 and f < floors:
            _add_cube(bpy, (0, d + 0.005, z + floor_h * 0.5),
                      (w * 1.01, 0.01, 0.06),
                      parent=parent, material="concrete")
            _add_cube(bpy, (0, -d - 0.005, z + floor_h * 0.5),
                      (w * 1.01, 0.01, 0.06),
                      parent=parent, material="concrete")
        for c in range(cols):
            if rng.random() < 0.08:
                continue
            x = (c / max(1, cols - 1) - 0.5) * (2 * w - 0.3)
            win_w = (2 * w / cols) * 0.38
            is_accent = (c == accent_col)
            mat = "window_glow_cold" if is_accent else _window_mat(rng)
            # Recess windows inward (projection -0.015m) so they look inset.
            _add_cube(bpy, (x, d - 0.015, z), (win_w, 0.02, win_h * 0.5),
                      parent=parent, material=mat)
            _add_cube(bpy, (x, -d + 0.015, z), (win_w, 0.02, win_h * 0.5),
                      parent=parent, material=mat)

    # Vertical corner pilasters (thin concrete columns at the four corners)
    # add perceived weight and break the slab silhouette.
    for sx in (-1, 1):
        _add_cube(bpy, (sx * w, 0, h / 2), (0.05, d * 1.02, h / 2),
                  parent=parent, material="concrete")
    # Rooftop clutter: 1-2 HVAC unit boxes + vent pipes. Real skyscraper
    # rooftops are never flat — they carry mechanical equipment. This breaks
    # the perfect-slab silhouette when the camera tilts up, which is exactly
    # what Shot 2's low-camera look angle does.
    rooftop_z = h + 0.5
    hvac_count = rng.randint(1, 2)
    for _ in range(hvac_count):
        hx = rng.uniform(-w * 0.5, w * 0.5)
        hy = rng.uniform(-d * 0.5, d * 0.5)
        hw = rng.uniform(0.25, 0.5)
        hd = rng.uniform(0.3, 0.55)
        hh = rng.uniform(0.2, 0.4)
        _add_cube(bpy, (hx, hy, rooftop_z + hh), (hw, hd, hh),
                  parent=parent, material="concrete")
    # Small vent pipes (1-3)
    for _ in range(rng.randint(1, 3)):
        px = rng.uniform(-w * 0.6, w * 0.6)
        py = rng.uniform(-d * 0.6, d * 0.6)
        _add_cyl(bpy, (px, py, rooftop_z + 0.3), radius=0.05, depth=0.6,
                 parent=parent, material="concrete", vertices=8)
    return parent


def _build_midrise_building(bpy, name: str):
    """Shorter, wider building: 4-8 storeys, row of ground-floor shop windows
    (warm), upper floors mixed. Seeded on name."""
    import random
    seed = sum(ord(c) for c in name) + 7
    rng = random.Random(seed)
    parent = _new_empty(bpy, name)

    w = rng.uniform(2.5, 4.0)
    d = rng.uniform(2.5, 4.0)
    h = rng.uniform(4.0, 9.0)

    # Core brick
    _add_cube(bpy, (0, 0, h / 2), (w, d, h / 2), parent=parent, material="brick")

    # Rooftop lip
    _add_cube(bpy, (0, 0, h + 0.1), (w + 0.1, d + 0.1, 0.1),
              parent=parent, material="concrete")

    # Ground-floor shop windows (always warm, brighter)
    cols = max(3, min(5, int(w / 0.8)))
    for c in range(cols):
        x = (c / max(1, cols - 1) - 0.5) * (2 * w - 0.4)
        _add_cube(bpy, (x, d + 0.01, 0.9), (0.25, 0.03, 0.55),
                  parent=parent, material="window_glow_warm")
        _add_cube(bpy, (x, -d - 0.01, 0.9), (0.25, 0.03, 0.55),
                  parent=parent, material="window_glow_warm")

    # Upper floor windows
    floors = max(2, min(4, int(h / 2.0)))
    for f in range(2, floors):
        z = (f / floors) * h
        for c in range(cols):
            if rng.random() < 0.15:
                continue
            x = (c / max(1, cols - 1) - 0.5) * (2 * w - 0.4)
            mat = "window_glow_warm" if rng.random() < 0.7 else "window_glow_cold"
            _add_cube(bpy, (x, d + 0.01, z), (0.18, 0.03, 0.35),
                      parent=parent, material=mat)
            _add_cube(bpy, (x, -d - 0.01, z), (0.18, 0.03, 0.35),
                      parent=parent, material=mat)
    return parent


def _build_glass_tower(bpy, name: str):
    """Tall glass-faced tower: concrete core, glowing window ribbons, glass
    outer skin with reflections. Floor slabs break up the facade into clear
    horizontal bands so the tower reads as modern commercial architecture
    rather than a translucent slab."""
    import random
    seed = sum(ord(c) for c in name) + 13
    rng = random.Random(seed)
    parent = _new_empty(bpy, name)

    w = rng.uniform(1.8, 2.8)
    h = rng.uniform(16.0, 30.0)

    # Interior emission core (slightly smaller, cold light)
    _add_cube(bpy, (0, 0, h / 2), (w * 0.9, w * 0.9, h / 2),
              parent=parent, material="window_glow_cold")

    # Horizontal floor slabs: thin concrete bands every 2.5m that break the
    # glass into visible floor plates (the real-world cue that distinguishes
    # "office tower" from "mystery slab").
    floors = max(5, int(h / 2.5))
    for f in range(1, floors):
        z = (f / floors) * h
        _add_cube(bpy, (0, 0, z), (w * 1.005, w * 1.005, 0.05),
                  parent=parent, material="concrete")

    # Glass skin (outermost, reflective)
    _add_cube(bpy, (0, 0, h / 2), (w, w, h / 2),
              parent=parent, material="glass")

    # Crown cap + rooftop antenna
    _add_cube(bpy, (0, 0, h + 0.2), (w * 0.8, w * 0.8, 0.2),
              parent=parent, material="concrete")
    _add_cyl(bpy, (0, 0, h + 1.5), radius=0.08, depth=3.0,
             parent=parent, material="brass")
    return parent


def _build_city_block(bpy, name: str):
    """A city district: 20 mixed-type buildings on a 5x4 grid, a few neon
    signs scattered, streetlights along the periphery.

    Layout seed is derived from `name` so two differently-named blocks in
    the same scene (or the same name across different shots) produce
    visually distinct skylines — critical for the storyboard case where
    the same template type is reused in multiple shots."""
    import random
    seed = sum(ord(c) * (i + 1) for i, c in enumerate(name)) or 42
    rng = random.Random(seed)
    parent = _new_empty(bpy, name)

    type_choices = ("tall_building", "midrise_building", "glass_tower",
                    "tall_building", "midrise_building")
    spacing = 4.5
    for ix in range(5):
        for iy in range(4):
            gx = (ix - 2.0) * spacing + rng.uniform(-0.3, 0.3)
            gy = (iy - 1.5) * spacing + rng.uniform(-0.3, 0.3)
            # Leave a central avenue gap.
            if abs(gx) < spacing * 0.7 and abs(gy) < spacing * 0.3:
                continue
            kind = rng.choice(type_choices)
            sub_name = f"{name}_{kind}_{ix}{iy}"
            if kind == "tall_building":
                b = _build_tall_building(bpy, sub_name)
            elif kind == "midrise_building":
                b = _build_midrise_building(bpy, sub_name)
            else:
                b = _build_glass_tower(bpy, sub_name)
            b.location = (gx, gy, 0)
            b.rotation_euler = (0, 0, rng.uniform(-0.1, 0.1))
            b.parent = parent

    # Neon signs on building faces
    neon_colors = ("emissive_pink", "emissive_cyan", "emissive_amber")
    for _ in range(14):
        x = rng.uniform(-10, 10)
        y = rng.uniform(-6, 6)
        z = rng.uniform(2.0, 10.0)
        color = rng.choice(neon_colors)
        _add_cube(bpy, (x, y, z), (0.6, 0.12, 0.3),
                  parent=parent, material=color)

    # Street lamps along two curb lines
    for i in range(-4, 5):
        if i == 0:
            continue
        lamp1 = _build_street_lamp(bpy, f"{name}_lamp_a_{i}")
        lamp1.location = (i * 2.2, -1.2, 0)
        lamp1.parent = parent
        lamp2 = _build_street_lamp(bpy, f"{name}_lamp_b_{i}")
        lamp2.location = (i * 2.2, 1.2, 0)
        lamp2.parent = parent
    return parent


def _build_street_lamp(bpy, name: str):
    """Vertical post + horizontal arm + emissive bulb."""
    parent = _new_empty(bpy, name)
    _add_cyl(bpy, (0, 0, 2.2), radius=0.06, depth=4.4,
             parent=parent, material="concrete")
    _add_cyl(bpy, (0.4, 0, 4.3), radius=0.04, depth=0.8,
             parent=parent, material="concrete", vertices=8)
    # Rotate the arm horizontally
    arm = bpy.context.active_object
    arm.rotation_euler = (0, math.pi / 2, 0)
    _add_sphere(bpy, (0.8, 0, 4.3), radius=0.18,
                parent=parent, material="emissive_amber", subdiv=2)
    return parent


def _build_pine_tree(bpy, name: str):
    """Trunk + stacked canopy cones.

    The old symmetrical stack read as a Christmas-tree toy. Here each layer
    is slightly rotated and offset, the cone's radial profile wobbles, and
    the top layer gets a wider base so the silhouette breaks the perfect
    conical outline. Shade-smooth + a touch of scale jitter per layer
    pushes it further from "game asset" toward "real tree"."""
    import random
    rng = random.Random(sum(ord(c) for c in name))
    parent = _new_empty(bpy, name)
    trunk_h = rng.uniform(2.6, 3.8)
    _add_cyl(bpy, (0, 0, trunk_h / 2), radius=rng.uniform(0.07, 0.11),
             depth=trunk_h, parent=parent, material="wood_pine", vertices=10)
    layers = rng.randint(4, 6)
    base_r = rng.uniform(0.85, 1.15)
    for i in range(layers):
        frac = i / max(1, layers - 1)
        r = base_r * (1.0 - 0.50 * frac) * rng.uniform(0.9, 1.1)
        z = trunk_h + 0.3 + frac * 2.0
        # Irregular offset: layers lean slightly off-axis so the silhouette
        # isn't a straight stack.
        dx = rng.uniform(-0.12, 0.12) * (1.0 - frac * 0.5)
        dy = rng.uniform(-0.12, 0.12) * (1.0 - frac * 0.5)
        cone = _add_cone(bpy, (dx, dy, z), radius=r,
                        depth=rng.uniform(1.1, 1.5),
                        parent=parent, material="pine_needles", vertices=10)
        # Random yaw per layer makes the needle-fringe look asymmetric.
        cone.rotation_euler = (
            rng.uniform(-0.08, 0.08),
            rng.uniform(-0.08, 0.08),
            rng.uniform(0, math.tau),
        )
        # Shade smooth softens the hard cone facets.
        for poly in cone.data.polygons:
            poly.use_smooth = True
    return parent


def _build_oak_tree(bpy, name: str):
    """Trunk cylinder + clustered canopy.

    The previous two-sphere canopy read as "beachball on a stick". Real oak
    canopies are made of many irregular foliage clumps, so this builds the
    canopy from 5–7 overlapping spheres with varied radii and offsets. Each
    sphere is shade-smoothed and non-uniformly scaled so no single sphere
    silhouette dominates. The whole canopy still reads as roughly globular
    but its outline is broken and asymmetric."""
    import random
    rng = random.Random(sum(ord(c) for c in name) + 3)
    parent = _new_empty(bpy, name)
    trunk_h = rng.uniform(2.0, 3.2)
    _add_cyl(bpy, (0, 0, trunk_h / 2), radius=rng.uniform(0.12, 0.2),
             depth=trunk_h, parent=parent, material="wood_oak", vertices=10)
    r = rng.uniform(1.1, 1.6)
    canopy_cz = trunk_h + r * 0.55
    clumps = rng.randint(5, 7)
    for i in range(clumps):
        frac = i / max(1, clumps - 1)
        dx = rng.uniform(-r * 0.6, r * 0.6)
        dy = rng.uniform(-r * 0.6, r * 0.6)
        dz = rng.uniform(-r * 0.3, r * 0.4)
        cr = r * rng.uniform(0.5, 0.95)
        s = _add_sphere(bpy, (dx, dy, canopy_cz + dz), radius=cr,
                       parent=parent, material="foliage_green", subdiv=2)
        # Non-uniform scale pulls each clump off-round.
        s.scale = (rng.uniform(0.85, 1.15),
                   rng.uniform(0.85, 1.15),
                   rng.uniform(0.80, 1.10))
        for poly in s.data.polygons:
            poly.use_smooth = True
    return parent


def _build_tree_grove(bpy, name: str):
    """Variety grove of 20 trees (mix of pine and oak) plus ground rocks.

    Keeps a wide corridor clear along the camera path (|x| ≤ 2.2 along the
    full Y axis) so the camera flying down +Y always has clean sightlines
    toward the backdrop. Trees are placed in two bands either side of that
    corridor."""
    import random
    rng = random.Random(7)
    parent = _new_empty(bpy, name)
    # Tree positions in two side bands
    positions = []
    for _ in range(22):
        side = rng.choice((-1, 1))
        x = side * rng.uniform(2.5, 8.0)
        y = rng.uniform(-8.0, 8.0)
        positions.append((x, y))
    # Extra trees in the far distance to hide the backdrop
    for _ in range(6):
        x = rng.uniform(-9, 9)
        y = rng.uniform(8.5, 12.0)
        positions.append((x, y))

    for i, (x, y) in enumerate(positions):
        if rng.random() < 0.65:
            t = _build_pine_tree(bpy, f"{name}_pine_{i}")
        else:
            t = _build_oak_tree(bpy, f"{name}_oak_{i}")
        t.location = (x, y, 0)
        t.rotation_euler = (0, 0, rng.uniform(0, math.tau))
        t.parent = parent
    # Scatter rocks in the corridor (small) and off to the sides (larger)
    for i in range(14):
        r = _build_rock(bpy, f"{name}_rock_{i}")
        if rng.random() < 0.4:
            r.location = (rng.uniform(-1.8, 1.8), rng.uniform(-6, 6), 0)
            r.scale = (rng.uniform(0.15, 0.3),) * 3
        else:
            r.location = (rng.uniform(-6, 6), rng.uniform(-6, 6), 0)
            r.scale = (rng.uniform(0.3, 0.7),) * 3
        r.parent = parent
    return parent


def _build_rock(bpy, name: str):
    """Irregular rock: subdivided icosphere with per-vertex noise displacement.

    The old smooth icosphere read as a giant plastic pebble. Here each vertex
    is displaced by a deterministic noise so the surface has facets, dents
    and a broken silhouette — the signature of a real stone. Shade-smooth
    softens the triangle facets without hiding the overall bumpiness."""
    import bmesh
    import mathutils
    import random
    rng = random.Random(sum(ord(c) for c in name) + 11)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.5)
    obj = bpy.context.active_object
    obj.name = name
    # Non-uniform scale gives the rock a flattened, embedded-in-ground look.
    obj.scale = (rng.uniform(0.6, 1.2), rng.uniform(0.6, 1.2),
                 rng.uniform(0.4, 0.9))
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    seed_offset = mathutils.Vector((
        rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(-10, 10)))
    for v in bm.verts:
        p = v.co + seed_offset
        n = mathutils.noise.noise(p * 2.5) * 0.18
        n2 = mathutils.noise.noise(p * 6.0) * 0.06
        v.co += v.normal * (n + n2)
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def _build_studio_backdrop(bpy, name: str):
    """Seamless infinity cyc built from a quarter-cylinder curve.

    One big floor plane, then a 90° quarter cylinder lying on its side forms
    the floor-to-wall sweep; a tall vertical back wall closes it off. The
    cylinder eliminates the visible seams a panel-stack approach produces.
    """
    parent = _new_empty(bpy, name)

    # Floor (large, so the camera never sees its far edge)
    _add_plane(bpy, (0, 0.5, 0), scale=(8.0, 4.5, 1.0),
               parent=parent, material="studio_white")

    # Curved sweep: a 90° arc from floor (y=4.5, z=0) up to wall (y=4.5, z=1.5)
    # built by offsetting a thin cylinder on its side, trimmed to the quadrant.
    # We fake it with a dense radial array of narrow planes that follow a
    # quarter circle of radius 1.5.
    radius = 1.5
    center_y = 4.5
    center_z = 0.0
    segments = 18
    for i in range(segments):
        a0 = (i / segments) * (math.pi / 2)
        a1 = ((i + 1) / segments) * (math.pi / 2)
        a_mid = (a0 + a1) / 2
        # Mid-arc point
        py = center_y + radius * math.sin(a_mid)
        pz = center_z + radius * (1.0 - math.cos(a_mid))
        # Panel slightly wider than one segment so neighbours overlap and
        # sell as continuous
        seg_len = radius * (a1 - a0) * 1.35
        _add_plane(bpy, (0, py, pz), scale=(8.0, seg_len / 2, 1.0),
                   parent=parent, material="studio_white",
                   rot=(a_mid, 0, 0))

    # Tall vertical back wall from the top of the curve upward
    _add_plane(bpy, (0, center_y + radius + 0.01, center_z + radius + 3.0),
               scale=(8.0, 3.0, 1.0),
               parent=parent, material="studio_white",
               rot=(math.pi / 2, 0, 0))
    return parent


def _build_hero_vase(bpy, name: str):
    """A ceramic-looking hero vase: bulb + neck + rim stacked cylinders.
    Uses a higher-subdivision icosphere (5 → ~10k faces) so the ceramic
    reads smooth in close-ups."""
    parent = _new_empty(bpy, name)
    _add_sphere(bpy, (0, 0, 0.5), radius=0.55, parent=parent,
                material="studio_white", subdiv=5)
    _add_cyl(bpy, (0, 0, 1.05), radius=0.18, depth=0.4,
             parent=parent, material="studio_white", vertices=64)
    _add_cyl(bpy, (0, 0, 1.3), radius=0.28, depth=0.1,
             parent=parent, material="brass", vertices=64)
    # Smooth shade the bulb.
    for child in parent.children:
        try:
            for poly in child.data.polygons:
                poly.use_smooth = True
        except AttributeError:
            pass
    return parent


def _build_floor_lamp(bpy, name: str):
    """Base + pole + shade + emissive bulb."""
    parent = _new_empty(bpy, name)
    _add_cyl(bpy, (0, 0, 0.03), radius=0.22, depth=0.06,
             parent=parent, material="brass", vertices=24)
    _add_cyl(bpy, (0, 0, 0.9), radius=0.025, depth=1.8,
             parent=parent, material="brass", vertices=12)
    _add_cone(bpy, (0, 0, 1.85), radius=0.26, depth=0.4,
              parent=parent, material="fabric_beige", vertices=24)
    _add_sphere(bpy, (0, 0, 1.75), radius=0.10,
                parent=parent, material="emissive_amber", subdiv=2)
    return parent


def _build_sofa(bpy, name: str):
    """A simple two-seater: seat + back + two armrests + two cushions."""
    parent = _new_empty(bpy, name)
    # Seat base
    _add_cube(bpy, (0, 0, 0.3), (1.0, 0.45, 0.1),
              parent=parent, material="fabric_beige")
    # Backrest
    _add_cube(bpy, (0, -0.4, 0.75), (1.0, 0.1, 0.35),
              parent=parent, material="fabric_beige")
    # Armrests
    _add_cube(bpy, (0.95, 0, 0.5), (0.1, 0.45, 0.25),
              parent=parent, material="fabric_beige")
    _add_cube(bpy, (-0.95, 0, 0.5), (0.1, 0.45, 0.25),
              parent=parent, material="fabric_beige")
    # Cushions
    _add_cube(bpy, (-0.45, 0.05, 0.45), (0.38, 0.35, 0.1),
              parent=parent, material="fabric_beige")
    _add_cube(bpy, (0.45, 0.05, 0.45), (0.38, 0.35, 0.1),
              parent=parent, material="fabric_beige")
    return parent


def _build_coffee_table(bpy, name: str):
    """Top plank + four legs."""
    parent = _new_empty(bpy, name)
    _add_cube(bpy, (0, 0, 0.42), (0.6, 0.35, 0.03),
              parent=parent, material="wood_oak")
    for sx in (-0.55, 0.55):
        for sy in (-0.3, 0.3):
            _add_cyl(bpy, (sx, sy, 0.21), radius=0.025, depth=0.42,
                     parent=parent, material="wood_oak", vertices=8)
    return parent


def _build_mist_volume(bpy, name: str):
    """Large cube whose material is a volume scatter — adds atmospheric mist.
    Material is applied by _apply_material via the `mist_volume` key."""
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (25, 25, 10)
    obj.location = (0, 0, 5)
    # Disable shadow casting so the mist doesn't blacken the ground.
    try:
        obj.visible_shadow = False
    except AttributeError:
        pass
    return obj


def _build_ground_plane(bpy, name: str):
    """Reusable large flat plane for outdoor scenes.

    Any scene that places trees, rocks or other objects at or near z=0 needs
    a visible ground under them, or those objects will appear to float against
    the HDRI backdrop (the HDRI horizon only reads correctly when the camera
    is near z=0 looking horizontally — any downward look angle exposes the
    missing near-ground). This template provides that anchor.

    Default is an 80×80 m square centred at the origin, sized to fill the
    foreground out to the HDRI horizon at typical camera distances (≤10 m
    from origin, ≤4 m camera height). Material is applied by the SceneObject
    (grass / forest_floor / grass_patch all work)."""
    bpy.ops.mesh.primitive_plane_add(size=80.0)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def _build_maple_leaf(bpy, name: str):
    """Build a realistic 5-lobed maple leaf.

    Real maple leaves have a very specific silhouette: five primary lobes
    (one top + two upper + two lower), with deep sinuses between them and
    secondary serrations along each lobe edge. The v18 build used 20 verts
    and a single cos(5θ) modulation, which produced a flat 5-pointed star —
    the "cartoon star" look you see when a procedural leaf stands in for a
    real one.

    This build:
    - 128 rim vertices (dense enough for proper lobe shapes)
    - Outline r(θ) is the sum of 3 harmonics: primary 5-lobe + secondary
      serrations (freq 25) + small irregularity (freq 11) so no two lobes
      are identical.
    - Z displacement cups the leaf slightly (quadratic in r) so it reads as
      a real, dimensional surface rather than a sticker.
    - A triangulated fan (ngon → tris) so smooth shading works.
    - Stem extends from -Y into a small petiole.
    - Oriented with lobes pointing +Y (matches paper_plane convention)."""
    import bmesh
    import math as _m
    N = 128
    base_r = 0.5
    bm = bmesh.new()
    center = bm.verts.new((0.0, 0.0, 0.04))
    rim = []
    for i in range(N):
        # Angle measured from +Y, going clockwise (positive Z-up convention).
        theta = (i / N) * 2 * _m.pi - _m.pi / 2  # vert 0 at +Y
        # Primary 5-lobe shape. Positive cos(5θ) = lobe tip, negative = sinus.
        # Deep sinuses: subtract 0.55 (vs v18's 0.45) and clamp low.
        primary = 0.55 * _m.cos(5 * theta)
        # Secondary serrations along each lobe edge (freq 25 = 5 serrations
        # per lobe). Gated so serrations only show on the convex parts
        # (outside the sinuses), not inside them.
        gate = max(0.0, _m.cos(5 * theta))
        serrations = 0.08 * _m.cos(25 * theta) * gate
        # Low-frequency irregularity so lobes aren't identical.
        irr = 0.04 * _m.sin(11 * theta + 0.7)
        r = base_r * (1.0 + primary + serrations + irr)
        # Slight basal asymmetry — real maple leaves are not perfectly
        # symmetric; the lower two lobes point almost sideways. Compress r
        # on the lower half (theta near +pi/2 in our Y-up frame, i.e. -Y).
        y_bias = _m.sin(theta)  # +1 at +Y (top lobe), -1 at -Y (bottom)
        if y_bias < -0.3:
            r *= 0.78 + 0.12 * (y_bias + 1.0)  # compress toward stem
        x = _m.cos(theta + _m.pi / 2) * r  # +pi/2 so vert 0 is at +Y
        y = _m.sin(theta + _m.pi / 2) * r
        # Slight Z cupping — rim sits lower than center.
        z = -0.025 * (r / base_r) ** 1.4
        rim.append(bm.verts.new((x, y, z)))
    # Triangulate as a fan from center. This gives better shading than a
    # single ngon on a non-planar surface.
    for i in range(N):
        a = rim[i]
        b = rim[(i + 1) % N]
        bm.faces.new([center, a, b])
    # Petiole (stem): a short strip below the leaf base. The leaf base is
    # the sinus at -Y, which sits at r ≈ base_r * (1 - 0.55) * 0.78 ≈ 0.175.
    stem_base_y = -0.17
    stem_tip_y = -0.42
    sb_l = bm.verts.new((-0.015, stem_base_y, 0.01))
    sb_r = bm.verts.new((0.015, stem_base_y, 0.01))
    st_l = bm.verts.new((-0.008, stem_tip_y, 0.01))
    st_r = bm.verts.new((0.008, stem_tip_y, 0.01))
    bm.faces.new([sb_l, sb_r, st_r, st_l])
    bm.normal_update()
    mesh = bpy.data.meshes.new(name + "_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    for poly in mesh.polygons:
        poly.use_smooth = True
    try:
        mesh.use_auto_smooth = True
        mesh.auto_smooth_angle = _m.radians(30)
    except AttributeError:
        pass
    return obj


def _build_autumn_oak_tree(bpy, name: str):
    """Oak-tree variant with warm autumn foliage.

    Same multi-sphere canopy structure as `_build_oak_tree` but each clump
    rolls a slightly different autumn colour (yellow / orange / deep red)
    so the canopy reads as real turning leaves rather than one tint.
    """
    import random
    rng = random.Random(sum(ord(c) for c in name) + 17)
    parent = _new_empty(bpy, name)
    trunk_h = rng.uniform(2.0, 3.2)
    _add_cyl(bpy, (0, 0, trunk_h / 2), radius=rng.uniform(0.12, 0.2),
             depth=trunk_h, parent=parent, material="wood_oak", vertices=10)
    r = rng.uniform(1.1, 1.6)
    canopy_cz = trunk_h + r * 0.55
    clumps = rng.randint(5, 7)
    autumn_mats = ("foliage_autumn_orange", "foliage_autumn_red",
                   "foliage_autumn_yellow")
    for i in range(clumps):
        dx = rng.uniform(-r * 0.6, r * 0.6)
        dy = rng.uniform(-r * 0.6, r * 0.6)
        dz = rng.uniform(-r * 0.3, r * 0.4)
        cr = r * rng.uniform(0.5, 0.95)
        mat = rng.choice(autumn_mats)
        s = _add_sphere(bpy, (dx, dy, canopy_cz + dz), radius=cr,
                       parent=parent, material=mat, subdiv=2)
        s.scale = (rng.uniform(0.85, 1.15),
                   rng.uniform(0.85, 1.15),
                   rng.uniform(0.80, 1.10))
        for poly in s.data.polygons:
            poly.use_smooth = True
    return parent


def _build_water_lake(bpy, name: str):
    """A still-water lake surface: large subdivided plane with subtle wave
    micro-displacement. The `water_lake` material supplies the reflection +
    tint; this builder just lays the geometry so micro-displacement has a
    surface to ripple. Subdivided (10×10) so wave normals vary across the
    surface without a full displacement modifier."""
    bpy.ops.mesh.primitive_grid_add(size=60.0, x_subdivisions=16,
                                    y_subdivisions=16)
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def _build_branch(bpy, name: str):
    """A curved branch stub for the autumn-leaf detach shot. Cylinder laid
    along +X (so it enters the frame from screen-left) with two child
    sub-cyls angled off — just enough geometry that it reads as a tree
    branch, not a pipe."""
    import random
    rng = random.Random(sum(ord(c) for c in name) + 23)
    parent = _new_empty(bpy, name)
    main = _add_cyl(bpy, (0, 0, 0), radius=0.06, depth=1.8,
                    parent=parent, material="wood_oak", vertices=10)
    main.rotation_euler = (0, 1.5708, 0)  # lay along X
    for i, (dx, dy, dz, rot) in enumerate([
        (0.2, 0.0, 0.05, (0.3, 1.35, 0.0)),
        (-0.3, 0.1, 0.08, (-0.2, 1.4, 0.1)),
    ]):
        sub = _add_cyl(bpy, (dx, dy, dz), radius=0.03, depth=0.5,
                       parent=parent, material="wood_oak", vertices=8)
        sub.rotation_euler = rot
    return parent


def _build_room_shell(bpy, name: str):
    """Interior shell with a window cut on the back wall. Uses separate
    wall/floor/ceiling pieces rather than a flipped cube so we can swap
    materials per surface."""
    parent = _new_empty(bpy, name)
    w, d, h = 4.0, 4.0, 2.7
    # Floor
    _add_plane(bpy, (0, 0, 0), scale=(w, d, 1),
               parent=parent, material="wood_oak")
    # Ceiling
    _add_plane(bpy, (0, 0, h), scale=(w, d, 1),
               parent=parent, material="studio_white", rot=(math.pi, 0, 0))
    # Back wall (with a gap for the window)
    _add_cube(bpy, (-w * 0.7, d, h / 2),
              (w * 0.3, 0.05, h / 2), parent=parent, material="warm_wall")
    _add_cube(bpy, (w * 0.7, d, h / 2),
              (w * 0.3, 0.05, h / 2), parent=parent, material="warm_wall")
    _add_cube(bpy, (0, d, h - 0.35),
              (w * 0.4, 0.05, 0.35), parent=parent, material="warm_wall")
    _add_cube(bpy, (0, d, 0.35),
              (w * 0.4, 0.05, 0.35), parent=parent, material="warm_wall")
    # Window pane (emissive — this is where the "outside" light comes from)
    _add_cube(bpy, (0, d + 0.02, h / 2),
              (w * 0.4, 0.02, h / 2 - 0.35),
              parent=parent, material="window_glow_warm")
    # Front wall (the camera shoots along +Y, so the front is at -d)
    _add_cube(bpy, (0, -d, h / 2),
              (w, 0.05, h / 2), parent=parent, material="warm_wall")
    # Side walls
    _add_cube(bpy, (w, 0, h / 2),
              (0.05, d, h / 2), parent=parent, material="warm_wall")
    _add_cube(bpy, (-w, 0, h / 2),
              (0.05, d, h / 2), parent=parent, material="warm_wall")
    # Simple baseboards
    for y_side in (-d + 0.05, d - 0.05):
        _add_cube(bpy, (0, y_side, 0.05),
                  (w, 0.02, 0.05), parent=parent, material="studio_white")
    return parent


def _apply_material(obj, material: str, force: bool = False):
    """Apply a named material preset to `obj`.

    Composite primitives (city_block, sofa, hero_vase, …) pre-assign materials
    to their component meshes (windows, neon signs, brass trim, etc.) while
    building. When the containing SceneObject later says `material="concrete"`,
    that top-level preset should fill in only the pieces that haven't been
    explicitly materialled by the builder — otherwise the recursion would
    paint every window the same colour as the core concrete.

    - Empty parents (no `.data.materials`) recurse into children.
    - Meshes that already have at least one material are left alone unless
      `force=True` (used from the composite builders themselves).
    - Materials are cached on `bpy.data.materials` by preset name so repeated
      calls in one scene build don't bloat Blender.
    """
    import bpy
    if getattr(obj, "data", None) is None or not hasattr(obj.data, "materials"):
        for child in getattr(obj, "children", ()):
            _apply_material(child, material)
        return

    if (not force) and len(obj.data.materials) > 0:
        return

    cache_key = f"_sl_mat_{material}"
    mat = bpy.data.materials.get(cache_key)
    if mat is None:
        mat = bpy.data.materials.new(cache_key)
        mat.use_nodes = True
        _wire_material(mat, material)
    while obj.data.materials:
        obj.data.materials.pop(index=0)
    obj.data.materials.append(mat)
    if material == "mist_volume":
        try:
            obj.visible_shadow = False
        except AttributeError:
            pass


def _set_bsdf(bsdf, **kwargs):
    """Safely set Principled BSDF inputs across Blender 3.x and 4.x naming."""
    aliases = {
        "base_color":    ("Base Color",),
        "metallic":      ("Metallic",),
        "roughness":     ("Roughness",),
        "specular":      ("Specular IOR Level", "Specular"),
        "ior":           ("IOR",),
        "transmission":  ("Transmission Weight", "Transmission"),
        "clearcoat":     ("Coat Weight", "Clearcoat"),
        "clearcoat_rough": ("Coat Roughness", "Clearcoat Roughness"),
        "emission":      ("Emission Color", "Emission"),
        "emission_strength": ("Emission Strength",),
        "sheen":         ("Sheen Weight", "Sheen"),
        "subsurface":    ("Subsurface Weight", "Subsurface"),
        "alpha":         ("Alpha",),
    }
    for key, value in kwargs.items():
        for name in aliases.get(key, (key,)):
            if name in bsdf.inputs:
                try:
                    bsdf.inputs[name].default_value = value
                except (TypeError, RuntimeError):
                    continue
                break


def _add_noise_bump(mat, bsdf, scale: float = 25.0, strength: float = 0.15):
    """Mix a Noise Texture into the Normal input via a Bump node for subtle
    surface break-up on otherwise-flat materials (asphalt, concrete, brick)."""
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def _wire_leaf_translucent(mat, bsdf, color_a: tuple, color_b: tuple):
    """Build a full photoreal leaf shader on top of a Principled BSDF.

    Graph (left → right):

        TexCoord.Generated → Mapping → (two paths)

            path A (vein pattern):
                Voronoi (F1, Distance, scale 8) → ColorRamp [0..0.08]
                    → factor for a Mix that darkens Base Color along veins
                    AND drives a Bump node for vein relief.

            path B (colour variation):
                Noise (scale 18) → ColorRamp [color_a ↔ color_b]
                    → Mix (vein_factor × 0.55) → BSDF Base Color

        BSDF sheen 0.6, roughness 0.55, subsurface 0.2 (warm bleed under light)
        Translucent BSDF (color_b × 1.25) added via AddShader on the back.
        Bump (strength 0.45) driven by (noise + vein) feeds BSDF normal.

    The Voronoi F1 distance pattern simulates the radial venation of a real
    leaf (small darker lines along cell boundaries), the color variation
    breaks uniform tint, the subsurface sells thickness, and the translucent
    layer glows under backlight. This is the standard Cycles leaf-shader
    recipe (BlenderGuru / Bad Normals) condensed into a procedural chain —
    no external texture file needed."""
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    _set_bsdf(bsdf, roughness=0.55, sheen=0.6, subsurface=0.2)

    # --- coord & mapping -------------------------------------------------
    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])

    # --- vein pattern via Voronoi F1 distance ----------------------------
    vor = nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.distance = "EUCLIDEAN"
    vor.inputs["Scale"].default_value = 7.5
    links.new(mapping.outputs["Vector"], vor.inputs["Vector"])
    vein_ramp = nodes.new("ShaderNodeValToRGB")
    vein_ramp.color_ramp.elements[0].position = 0.0
    vein_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    vein_ramp.color_ramp.elements[1].position = 0.08
    vein_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    links.new(vor.outputs["Distance"], vein_ramp.inputs["Fac"])

    # --- base colour: noise-ramped mix of color_a/color_b, then darkened
    #     along vein lines so the vein shows as a faint darker tracery -----
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    patch_ramp = nodes.new("ShaderNodeValToRGB")
    patch_ramp.color_ramp.elements[0].position = 0.30
    patch_ramp.color_ramp.elements[0].color = color_a
    patch_ramp.color_ramp.elements[1].position = 0.70
    patch_ramp.color_ramp.elements[1].color = color_b
    links.new(noise.outputs["Fac"], patch_ramp.inputs["Fac"])

    vein_darken = nodes.new("ShaderNodeMixRGB")
    vein_darken.blend_type = "MULTIPLY"
    vein_darken.inputs["Fac"].default_value = 0.55
    links.new(patch_ramp.outputs["Color"], vein_darken.inputs["Color1"])
    # Vein areas (ramp value 0) multiply by ~0.55; non-vein (ramp 1) leave
    # colour unchanged. The vein_ramp output flipped by (1 - fac) gives the
    # dark-over-light pattern we want.
    inv = nodes.new("ShaderNodeInvert")
    inv.inputs["Fac"].default_value = 1.0
    links.new(vein_ramp.outputs["Color"], inv.inputs["Color"])
    # Vein mask: dark = veins, light = flesh. Multiply mask with a mid grey
    # so flesh stays bright and only veins drop toward ~0.55.
    vein_tint = nodes.new("ShaderNodeMixRGB")
    vein_tint.blend_type = "MIX"
    vein_tint.inputs["Fac"].default_value = 0.65
    vein_tint.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)  # flesh
    vein_tint.inputs["Color2"].default_value = (0.45, 0.35, 0.25, 1.0)  # vein
    links.new(inv.outputs["Color"], vein_tint.inputs["Fac"])
    links.new(vein_tint.outputs["Color"], vein_darken.inputs["Color2"])

    base_in = bsdf.inputs.get("Base Color")
    if base_in is not None:
        links.new(vein_darken.outputs["Color"], base_in)

    # --- bump: veins + noise for relief ----------------------------------
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.02
    # Combine vein mask (strong) with noise (soft) for the bump input.
    bump_mix = nodes.new("ShaderNodeMixRGB")
    bump_mix.blend_type = "ADD"
    bump_mix.inputs["Fac"].default_value = 0.35
    links.new(inv.outputs["Color"], bump_mix.inputs["Color1"])
    links.new(noise.outputs["Fac"], bump_mix.inputs["Color2"])
    links.new(bump_mix.outputs["Color"], bump.inputs["Height"])
    normal_in = bsdf.inputs.get("Normal")
    if normal_in is not None:
        links.new(bump.outputs["Normal"], normal_in)

    # --- translucent back ------------------------------------------------
    trans = nodes.new("ShaderNodeBsdfTranslucent")
    trans.inputs["Color"].default_value = (
        min(1.0, color_b[0] * 1.25), min(1.0, color_b[1] * 1.25),
        min(1.0, color_b[2] * 1.25), 1.0)
    add = nodes.new("ShaderNodeAddShader")
    out = nodes.get("Material Output")
    if out is None:
        out = nodes.new("ShaderNodeOutputMaterial")
    links.new(bsdf.outputs["BSDF"], add.inputs[0])
    links.new(trans.outputs["BSDF"], add.inputs[1])
    links.new(add.outputs[0], out.inputs["Surface"])


def _add_color_variation(mat, bsdf, scale: float, a: tuple, b: tuple,
                         position: float = 0.5):
    """Drive the Principled Base Color via a two-stop color ramp fed from a
    noise texture, so the surface has real colour patches rather than one
    flat tint. a and b are RGBA tuples. Used to break up uniform grass,
    moss, foliage and ground materials — the single biggest fix for the
    "game asset" look."""
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = max(0.0, position - 0.25)
    ramp.color_ramp.elements[0].color = a
    ramp.color_ramp.elements[1].position = min(1.0, position + 0.25)
    ramp.color_ramp.elements[1].color = b
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    base_input = bsdf.inputs.get("Base Color")
    if base_input is not None:
        links.new(ramp.outputs["Color"], base_input)


def _wire_material(mat, preset: str):
    """Build the node graph for one preset on an already-use_nodes material."""
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        # Some presets (mist_volume, emission-only) rebuild from scratch.
        pass
    p = preset.lower()

    # ---- pure volumetric: swap the surface BSDF for a Volume Scatter ----
    if p == "mist_volume":
        for n in list(nodes):
            nodes.remove(n)
        out = nodes.new("ShaderNodeOutputMaterial")
        scat = nodes.new("ShaderNodeVolumeScatter")
        scat.inputs["Density"].default_value = 0.015
        scat.inputs["Color"].default_value = (0.9, 0.93, 1.0, 1.0)
        mat.node_tree.links.new(scat.outputs[0], out.inputs["Volume"])
        return
    if p == "mist_volume_dense":
        # Thicker mist used for visible god rays — raises density so sun
        # shafts have substance at modest render samples, and warms the
        # scatter colour slightly so the beams read warm-gold.
        for n in list(nodes):
            nodes.remove(n)
        out = nodes.new("ShaderNodeOutputMaterial")
        scat = nodes.new("ShaderNodeVolumeScatter")
        scat.inputs["Density"].default_value = 0.075
        scat.inputs["Color"].default_value = (1.0, 0.97, 0.90, 1.0)
        # Anisotropy > 0 biases scattering forward (toward the viewer) so
        # back-lit beams brighten dramatically where the sun is behind the
        # volume — exactly the god-ray look we want.
        try:
            scat.inputs["Anisotropy"].default_value = 0.55
        except KeyError:
            pass
        mat.node_tree.links.new(scat.outputs[0], out.inputs["Volume"])
        return

    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        out = nodes.get("Material Output") or nodes.new("ShaderNodeOutputMaterial")
        mat.node_tree.links.new(bsdf.outputs[0], out.inputs["Surface"])

    # ---- opaque PBR presets ----
    if p in ("principled_white",):
        _set_bsdf(bsdf, base_color=(0.85, 0.85, 0.85, 1.0), roughness=0.5)
    elif p == "paper_white":
        # Paper has sheen, subtle translucency, and a fine surface tooth. A
        # small emission floor (0.25 — enough to keep it visible against a
        # dark dusk sky but too low to self-glow against lit buildings) lets
        # the paper pick up the scene's rim light and ambient color instead
        # of being pure white regardless of surroundings.
        _set_bsdf(bsdf, base_color=(0.96, 0.95, 0.92, 1.0), roughness=0.62,
                  sheen=0.55, subsurface=0.1,
                  emission=(0.96, 0.95, 0.92, 1.0), emission_strength=0.25)
        _add_noise_bump(mat, bsdf, scale=320.0, strength=0.08)
    elif p == "concrete":
        _set_bsdf(bsdf, base_color=(0.38, 0.38, 0.40, 1.0), roughness=0.85)
        _add_noise_bump(mat, bsdf, scale=18.0, strength=0.25)
        # Dirt streaks + sun-bleached patches — the single detail that makes
        # the difference between "clean 3D render" and "weathered building".
        _add_color_variation(mat, bsdf, scale=5.0,
                             a=(0.28, 0.28, 0.30, 1.0),
                             b=(0.44, 0.44, 0.42, 1.0), position=0.5)
    elif p == "cement":
        _set_bsdf(bsdf, base_color=(0.55, 0.55, 0.52, 1.0), roughness=0.9)
        _add_noise_bump(mat, bsdf, scale=22.0, strength=0.3)
        _add_color_variation(mat, bsdf, scale=6.0,
                             a=(0.45, 0.45, 0.42, 1.0),
                             b=(0.60, 0.60, 0.56, 1.0), position=0.5)
    elif p == "asphalt_wet":
        _set_bsdf(bsdf, base_color=(0.05, 0.05, 0.07, 1.0), roughness=0.18,
                  clearcoat=0.7, clearcoat_rough=0.08, specular=0.5)
        _add_noise_bump(mat, bsdf, scale=35.0, strength=0.1)
    elif p == "brick":
        _set_bsdf(bsdf, base_color=(0.42, 0.22, 0.17, 1.0), roughness=0.85)
        _add_noise_bump(mat, bsdf, scale=45.0, strength=0.35)
    elif p == "wood_oak":
        _set_bsdf(bsdf, base_color=(0.22, 0.13, 0.07, 1.0), roughness=0.65)
        _add_noise_bump(mat, bsdf, scale=28.0, strength=0.15)
    elif p == "wood_pine":
        # Darker base so direct sun doesn't blow the trunks to white.
        _set_bsdf(bsdf, base_color=(0.22, 0.14, 0.08, 1.0), roughness=0.82)
        _add_noise_bump(mat, bsdf, scale=50.0, strength=0.12)
    elif p == "leather":
        _set_bsdf(bsdf, base_color=(0.12, 0.07, 0.04, 1.0), roughness=0.6,
                  sheen=0.1)
        _add_noise_bump(mat, bsdf, scale=200.0, strength=0.05)
    elif p == "fabric_beige":
        _set_bsdf(bsdf, base_color=(0.72, 0.65, 0.5, 1.0), roughness=0.95,
                  sheen=0.6)
    elif p == "grass":
        _set_bsdf(bsdf, base_color=(0.08, 0.18, 0.05, 1.0), roughness=0.9)
        # Lower scale + strength to avoid the repeating-speckle moiré pattern
        # that showed on the ground plane at the previous (80, 0.3) values.
        _add_noise_bump(mat, bsdf, scale=18.0, strength=0.12)
    elif p == "foliage_green":
        _set_bsdf(bsdf, base_color=(0.08, 0.22, 0.06, 1.0), roughness=0.8,
                  subsurface=0.1)
        _add_noise_bump(mat, bsdf, scale=15.0, strength=0.6)
        # Mix darker + lighter green patches so clumps don't read as one
        # flat painted colour.
        _add_color_variation(mat, bsdf, scale=8.0,
                             a=(0.05, 0.14, 0.04, 1.0),
                             b=(0.12, 0.28, 0.08, 1.0), position=0.5)
    elif p == "pine_needles":
        _set_bsdf(bsdf, base_color=(0.05, 0.14, 0.04, 1.0), roughness=0.9,
                  subsurface=0.05)
        # Deep-shadow + sun-dappled needle variation. Subtle but it kills
        # the "painted plastic cone" look.
        _add_color_variation(mat, bsdf, scale=12.0,
                             a=(0.03, 0.09, 0.03, 1.0),
                             b=(0.08, 0.18, 0.05, 1.0), position=0.55)
    elif p == "forest_floor":
        _set_bsdf(bsdf, base_color=(0.11, 0.08, 0.05, 1.0), roughness=0.95)
        _add_noise_bump(mat, bsdf, scale=15.0, strength=0.5)
    elif p == "grass_bright":
        # Mid-tone lit green for sunny outdoor scenes. Base color tuned to
        # match typical sunny-garden HDRI horizon green so the plane edge
        # doesn't read as a hard seam. Noise bump made more prominent so the
        # ground has visible texture at close camera distance.
        _set_bsdf(bsdf, base_color=(0.14, 0.26, 0.09, 1.0), roughness=0.9,
                  subsurface=0.08)
        _add_noise_bump(mat, bsdf, scale=45.0, strength=0.4)
        # Large-scale colour patches so the ground is NOT a uniform green
        # sheet — this is the key fix for the "flat lawn / fake ground"
        # look. Scale 4 means patches ~few metres across so they read as
        # real variation (dry spots, shaded spots) rather than fine noise.
        _add_color_variation(mat, bsdf, scale=4.0,
                             a=(0.10, 0.20, 0.07, 1.0),
                             b=(0.18, 0.30, 0.11, 1.0), position=0.5)
    elif p == "moss_ground":
        # Damp forest-floor moss for misty/overcast scenes.
        _set_bsdf(bsdf, base_color=(0.09, 0.14, 0.06, 1.0), roughness=0.9,
                  subsurface=0.08)
        _add_noise_bump(mat, bsdf, scale=25.0, strength=0.3)
        _add_color_variation(mat, bsdf, scale=3.5,
                             a=(0.06, 0.09, 0.04, 1.0),
                             b=(0.12, 0.18, 0.08, 1.0), position=0.5)
    elif p == "rock":
        _set_bsdf(bsdf, base_color=(0.3, 0.3, 0.32, 1.0), roughness=0.9)
        _add_noise_bump(mat, bsdf, scale=8.0, strength=0.6)
        _add_color_variation(mat, bsdf, scale=6.0,
                             a=(0.22, 0.22, 0.24, 1.0),
                             b=(0.38, 0.38, 0.40, 1.0), position=0.55)
    # ---- autumn leaf story materials ----
    # Leaves are thin — real Cycles photorealism needs Principled + a
    # Translucent BSDF Add-mixed on the back side so backlight bleeds
    # through. The `_wire_leaf_translucent` helper replaces the Principled
    # with Principled+Translucent, adds vein noise to the base color, and
    # lifts sheen so the leaf surface catches rim light. This is the
    # single biggest fix for the "paper cut-out" leaf look.
    elif p == "maple_leaf_red":
        _wire_leaf_translucent(mat, bsdf, (0.55, 0.11, 0.05, 1.0),
                                (0.65, 0.18, 0.06, 1.0))
    elif p == "maple_leaf_orange":
        _wire_leaf_translucent(mat, bsdf, (0.80, 0.30, 0.05, 1.0),
                                (0.88, 0.40, 0.08, 1.0))
    elif p == "maple_leaf_yellow":
        _wire_leaf_translucent(mat, bsdf, (0.90, 0.55, 0.08, 1.0),
                                (0.95, 0.65, 0.12, 1.0))
    elif p == "foliage_autumn_orange":
        _set_bsdf(bsdf, base_color=(0.60, 0.22, 0.05, 1.0), roughness=0.78,
                  subsurface=0.12)
        _add_noise_bump(mat, bsdf, scale=15.0, strength=0.5)
        _add_color_variation(mat, bsdf, scale=8.0,
                             a=(0.48, 0.18, 0.04, 1.0),
                             b=(0.72, 0.30, 0.08, 1.0), position=0.5)
    elif p == "foliage_autumn_red":
        _set_bsdf(bsdf, base_color=(0.42, 0.10, 0.05, 1.0), roughness=0.80,
                  subsurface=0.1)
        _add_noise_bump(mat, bsdf, scale=15.0, strength=0.5)
        _add_color_variation(mat, bsdf, scale=8.0,
                             a=(0.34, 0.06, 0.04, 1.0),
                             b=(0.52, 0.14, 0.08, 1.0), position=0.5)
    elif p == "foliage_autumn_yellow":
        _set_bsdf(bsdf, base_color=(0.75, 0.45, 0.08, 1.0), roughness=0.78,
                  subsurface=0.12)
        _add_noise_bump(mat, bsdf, scale=15.0, strength=0.5)
        _add_color_variation(mat, bsdf, scale=8.0,
                             a=(0.65, 0.38, 0.06, 1.0),
                             b=(0.85, 0.55, 0.12, 1.0), position=0.5)
    elif p == "water_lake":
        # Dark, highly reflective water with a very low roughness so the
        # HDRI sky reads as a mirror on the surface. The subtle noise bump
        # (scale 180, strength 0.08) adds the micro-ripples that keep the
        # reflection from looking like a flat mirror.
        _set_bsdf(bsdf, base_color=(0.04, 0.08, 0.12, 1.0), roughness=0.06,
                  metallic=0.0, specular=0.5, ior=1.33)
        _add_noise_bump(mat, bsdf, scale=180.0, strength=0.06)
    elif p == "mossy_rock":
        # Rock with a green moss patina — looks older than plain rock.
        _set_bsdf(bsdf, base_color=(0.18, 0.22, 0.14, 1.0), roughness=0.9)
        _add_noise_bump(mat, bsdf, scale=10.0, strength=0.5)
        _add_color_variation(mat, bsdf, scale=5.5,
                             a=(0.12, 0.16, 0.08, 1.0),
                             b=(0.26, 0.28, 0.18, 1.0), position=0.5)
    elif p == "bark_green":
        _set_bsdf(bsdf, base_color=(0.1, 0.25, 0.08, 1.0), roughness=0.85)
    elif p == "chrome":
        _set_bsdf(bsdf, base_color=(0.9, 0.9, 0.9, 1.0), metallic=1.0,
                  roughness=0.08)
    elif p == "brass":
        _set_bsdf(bsdf, base_color=(0.85, 0.65, 0.3, 1.0), metallic=1.0,
                  roughness=0.25)
    elif p == "glass":
        _set_bsdf(bsdf, base_color=(0.78, 0.85, 0.92, 1.0),
                  roughness=0.05, transmission=1.0, ior=1.45)
    elif p == "studio_white":
        _set_bsdf(bsdf, base_color=(0.95, 0.95, 0.95, 1.0), roughness=0.35)
    elif p == "warm_wall":
        _set_bsdf(bsdf, base_color=(0.72, 0.6, 0.48, 1.0), roughness=0.9)
    # --- emissive presets ---
    elif p == "emissive_neon":
        _set_bsdf(bsdf, base_color=(0.05, 0.05, 0.05, 1.0),
                  emission=(0.95, 0.25, 0.55, 1.0), emission_strength=7.0)
    elif p == "emissive_cyan":
        _set_bsdf(bsdf, base_color=(0.05, 0.05, 0.05, 1.0),
                  emission=(0.2, 0.75, 0.95, 1.0), emission_strength=9.0)
    elif p == "emissive_pink":
        _set_bsdf(bsdf, base_color=(0.05, 0.05, 0.05, 1.0),
                  emission=(0.95, 0.2, 0.55, 1.0), emission_strength=10.0)
    elif p == "emissive_amber":
        _set_bsdf(bsdf, base_color=(0.05, 0.05, 0.05, 1.0),
                  emission=(1.0, 0.55, 0.18, 1.0), emission_strength=12.0)
    elif p == "window_glow_warm":
        _set_bsdf(bsdf, base_color=(0.6, 0.45, 0.2, 1.0),
                  emission=(1.0, 0.72, 0.35, 1.0), emission_strength=4.5,
                  roughness=0.4)
    elif p == "window_glow_cold":
        _set_bsdf(bsdf, base_color=(0.3, 0.45, 0.6, 1.0),
                  emission=(0.55, 0.78, 1.0, 1.0), emission_strength=3.5,
                  roughness=0.4)
    else:
        # Unknown preset → neutral grey, don't crash.
        _set_bsdf(bsdf, base_color=(0.8, 0.8, 0.8, 1.0), roughness=0.6)


def _add_light(scene, light: Light):
    import bpy
    data = bpy.data.lights.new(name=f"Light_{light.kind}", type=light.kind.upper())
    data.energy = float(light.energy)
    data.color = light.color
    try:
        data.size = float(light.size)
    except AttributeError:
        pass
    obj = bpy.data.objects.new(name=data.name, object_data=data)
    obj.location = light.loc
    obj.rotation_euler = light.rot_euler
    scene.collection.objects.link(obj)


def _setup_aov_compositor(scene, out_dir: str, spec: Optional[SceneSpec] = None):
    """Wire the Compositor so each frame also writes `_depth.png` and
    `_normal.png` siblings next to the RGB frame, and (when enabled on the
    spec) applies a FOG_GLOW bloom pass on the RGB output.

    Depth: Z pass passed through a Normalize node → 8-bit greyscale PNG
    (ControlNet-depth expects a 0-1 greyscale image, not raw Z).
    Normal: Normal pass remapped from [-1,1] to [0,1] → 8-bit RGB PNG.
    Bloom: Glare node (FOG_GLOW) between RLayers.Image and Composite.
    """
    import bpy
    scene.use_nodes = True
    tree = scene.node_tree
    for n in list(tree.nodes):
        tree.nodes.remove(n)

    rl = tree.nodes.new("CompositorNodeRLayers")

    # Depth → Normalize → File Output
    norm = tree.nodes.new("CompositorNodeNormalize")
    tree.links.new(rl.outputs["Depth"], norm.inputs[0])

    depth_out = tree.nodes.new("CompositorNodeOutputFile")
    depth_out.base_path = out_dir
    depth_out.format.file_format = "PNG"
    depth_out.format.color_mode = "BW"
    depth_out.format.color_depth = "16"
    depth_out.file_slots[0].path = "f_#####_depth"
    tree.links.new(norm.outputs[0], depth_out.inputs[0])

    # Normal: [-1,1] → map to [0,1] via (n+1)/2 → RGB PNG
    mix = tree.nodes.new("CompositorNodeMixRGB")
    mix.blend_type = "ADD"
    mix.inputs[1].default_value = (1.0, 1.0, 1.0, 1.0)
    mix.use_alpha = False
    tree.links.new(rl.outputs["Normal"], mix.inputs[2])

    mult = tree.nodes.new("CompositorNodeMixRGB")
    mult.blend_type = "MULTIPLY"
    mult.inputs[2].default_value = (0.5, 0.5, 0.5, 1.0)
    tree.links.new(mix.outputs[0], mult.inputs[1])

    norm_out = tree.nodes.new("CompositorNodeOutputFile")
    norm_out.base_path = out_dir
    norm_out.format.file_format = "PNG"
    norm_out.format.color_mode = "RGB"
    norm_out.file_slots[0].path = "f_#####_normal"
    tree.links.new(mult.outputs[0], norm_out.inputs[0])

    # Hero mask: IndexOB == HERO_PASS_INDEX → white, else black. When no object
    # in the scene has `hero=True`, IndexOB is all zeros and the mask file is
    # still written (empty / all black), which the refine side treats as "no
    # hero present, use refined output unchanged". Downstream (neural_render)
    # feathers and composites raw-over-refined inside this mask so SDXL can't
    # repaint, recolor, or duplicate the hero.
    idmask = tree.nodes.new("CompositorNodeIDMask")
    idmask.index = HERO_PASS_INDEX
    idmask.use_antialiasing = True
    if "IndexOB" in rl.outputs:
        tree.links.new(rl.outputs["IndexOB"], idmask.inputs[0])
    mask_out = tree.nodes.new("CompositorNodeOutputFile")
    mask_out.base_path = out_dir
    mask_out.format.file_format = "PNG"
    mask_out.format.color_mode = "BW"
    mask_out.format.color_depth = "8"
    mask_out.file_slots[0].path = "f_#####_mask"
    tree.links.new(idmask.outputs[0], mask_out.inputs[0])

    # Keep the regular image output flowing to the Composite node so
    # scene.render.filepath still writes the RGB frame. When the spec asks
    # for bloom, insert a FOG_GLOW Glare node between RLayers and Composite
    # so highlights get a soft halo (sunbeams, bright windows, specular
    # hits). Research consensus: size≈7, mix≈-0.85 (= 7.5% glow mix) is
    # subtle enough to not read as artificial.
    image_out = rl.outputs["Image"]
    if spec is not None and getattr(spec, "bloom", False):
        glare = tree.nodes.new("CompositorNodeGlare")
        glare.glare_type = "FOG_GLOW"
        glare.quality = "HIGH"
        try:
            glare.size = int(spec.bloom_size)
        except (AttributeError, ValueError):
            pass
        try:
            glare.threshold = float(spec.bloom_threshold)
        except (AttributeError, ValueError):
            pass
        try:
            glare.mix = float(spec.bloom_mix)
        except (AttributeError, ValueError):
            pass
        tree.links.new(image_out, glare.inputs[0])
        image_out = glare.outputs[0]
    composite = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(image_out, composite.inputs[0])


# ---------------------------------------------------------------------------
# CLI entry points for the subprocess worker
# ---------------------------------------------------------------------------

def _cli():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    r = sub.add_parser("render")
    r.add_argument("--spec", required=True)
    r.add_argument("--out", required=True)

    # Also accept the `-- --spec X --out Y` form used by `blender --python`.
    argv = sys.argv[1:]
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
        argv = ["render"] + argv

    args = parser.parse_args(argv or ["render"])
    if args.cmd != "render":
        parser.print_help()
        sys.exit(2)

    with open(args.spec, "r", encoding="utf-8") as f:
        spec = SceneSpec.from_dict(json.load(f))
    render_in_process(spec, args.out)
    # bpy's GLTF/FBX import adds C-side state that sometimes faults during
    # the interpreter's normal shutdown GC (observed exit 0xC0000005 on
    # Windows after every frame rendered cleanly). Flush and hard-exit so
    # the subprocess reports success instead of inheriting a dealloc crash.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    _cli()
