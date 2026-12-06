"""Unit tests for imagegen's Neural 3D Render additions.

All weight-loading is monkeypatched so these run without a GPU and without
downloading ControlNet weights. Torch itself still has to be installed:
imagegen imports it at module load, and neural_refine_frame/_chunk build a
torch.Generator whenever a seed is given."""
from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

# Without this, importing imagegen raises and pytest aborts collection for
# the WHOLE suite rather than skipping this one file. CI installs a slim
# dep set with no torch by design, so these tests are skipped there and
# are only proven on a developer machine with the inference stack.
pytest.importorskip("torch", reason="imagegen needs the torch inference stack")

import imagegen as ig  # noqa: E402  (must follow the torch guard)


# ---------------------------------------------------------------------------
# Helpers to build tiny synthetic frames
# ---------------------------------------------------------------------------

def _make_rgb_png(path: Path, w: int = 32, h: int = 32, fill=(128, 128, 128)):
    img = Image.new("RGB", (w, h), fill)
    img.save(path)
    return path


def _make_depth_png(path: Path, w: int = 32, h: int = 32):
    """A simple radial gradient as a 16-bit depth PNG."""
    yy, xx = np.mgrid[0:h, 0:w]
    d = (((xx - w / 2) ** 2 + (yy - h / 2) ** 2) ** 0.5).astype("float32")
    d = (d / d.max() * 65535).astype("uint16")
    Image.fromarray(d, mode="I;16").save(path)
    return path


# ---------------------------------------------------------------------------
# Canny / depth preparation
# ---------------------------------------------------------------------------

def test_canny_from_rgb_returns_3ch_pil(tmp_path):
    rgb = Image.new("RGB", (64, 64), (200, 100, 50))
    # Draw a sharp box so canny has edges to pick up.
    for y in range(20, 40):
        for x in range(20, 40):
            rgb.putpixel((x, y), (0, 0, 0))
    out = ig._canny_from_rgb(rgb)
    assert isinstance(out, Image.Image)
    assert out.mode == "RGB"
    assert out.size == (64, 64)
    arr = np.asarray(out)
    # Red=Green=Blue (edges replicated across channels).
    assert np.array_equal(arr[..., 0], arr[..., 1])
    assert np.array_equal(arr[..., 1], arr[..., 2])


def test_prepare_depth_image_normalises(tmp_path):
    p = _make_depth_png(tmp_path / "d.png")
    out = ig._prepare_depth_image(str(p))
    assert out.mode == "RGB"
    arr = np.asarray(out)
    # After normalisation, min = 0, max = 255 (because the synthetic gradient
    # spans the full range).
    assert arr.min() == 0
    assert arr.max() == 255


def test_prepare_depth_image_handles_flat(tmp_path):
    """A constant-depth image must not divide by zero."""
    p = tmp_path / "flat.png"
    Image.fromarray(np.full((16, 16), 1234, dtype="uint16"), mode="I;16").save(p)
    out = ig._prepare_depth_image(str(p))
    assert out.size == (16, 16)
    # No NaNs, no exception.


# ---------------------------------------------------------------------------
# neural_refine_frame with stubbed pipe
# ---------------------------------------------------------------------------

class _FakePipe:
    """Pretends to be a StableDiffusionXLControlNetImg2ImgPipeline."""
    def __init__(self):
        self.last_kwargs = None

    def __call__(self, **kwargs):
        self.last_kwargs = kwargs
        # Produce a solid colour image at the SAME size as the input image
        # so downstream code sees a plausible output.
        src = kwargs["image"]
        w, h = (src.size if hasattr(src, "size") else (32, 32))
        out = Image.new("RGB", (w, h), (10, 20, 30))
        return SimpleNamespace(images=[out])


def test_neural_refine_frame_wires_inputs(tmp_path, monkeypatch):
    rgb_path = _make_rgb_png(tmp_path / "f_00001.png", 48, 64)
    depth_path = _make_depth_png(tmp_path / "f_00001_depth.png", 48, 64)

    fake = _FakePipe()
    monkeypatch.setattr(ig, "_load_sdxl_cn_img2img", lambda kinds=None: fake)

    out = ig.neural_refine_frame(
        rgb_path=str(rgb_path),
        depth_path=str(depth_path),
        prompt="paper plane",
        negative_prompt="blurry",
        strength=0.45,
        seed=7,
        steps=6,
    )
    assert isinstance(out, Image.Image)
    assert out.size == (48, 64)

    kw = fake.last_kwargs
    assert kw["prompt"] == "paper plane"
    assert kw["negative_prompt"] == "blurry"
    assert kw["strength"] == 0.45
    assert kw["num_inference_steps"] == 6
    # Two CN inputs (depth + canny), passed as list, scales also list.
    assert isinstance(kw["control_image"], list)
    assert len(kw["control_image"]) == 2
    assert isinstance(kw["controlnet_conditioning_scale"], list)
    assert len(kw["controlnet_conditioning_scale"]) == 2


def test_neural_refine_frame_without_depth_falls_back_to_canny_only(tmp_path, monkeypatch):
    rgb_path = _make_rgb_png(tmp_path / "f.png", 32, 32)

    fake = _FakePipe()
    captured_kinds = []
    def fake_load(kinds=None):
        captured_kinds.append(tuple(kinds or ()))
        return fake
    monkeypatch.setattr(ig, "_load_sdxl_cn_img2img", fake_load)

    ig.neural_refine_frame(rgb_path=str(rgb_path), prompt="x", seed=1)
    assert captured_kinds == [("canny",)]
    kw = fake.last_kwargs
    # Single-item inputs are unwrapped (diffusers prefers scalar over
    # length-1 list for single-CN pipelines).
    assert not isinstance(kw["control_image"], list)
    assert isinstance(kw["controlnet_conditioning_scale"], float)


# ---------------------------------------------------------------------------
# model_hub registry additions
# ---------------------------------------------------------------------------

def test_model_hub_registers_neural_render_adapters():
    import model_hub as mh
    for key in ("sdxl_cn_depth", "sdxl_cn_canny", "animatediff_sdxl"):
        assert key in mh.MODEL_REGISTRY, f"missing {key}"
        entry = mh.MODEL_REGISTRY[key]
        assert entry["hf_id"]
        assert entry["type"] == "adapter"
        assert entry["modes"] == ["adapter"]


# ---------------------------------------------------------------------------
# neural_refine_chunk — per-frame mode
# ---------------------------------------------------------------------------

def test_refine_chunk_per_frame_preserves_order(tmp_path, monkeypatch):
    frames = []
    for i in range(5):
        rgb = _make_rgb_png(tmp_path / f"f_{i:05d}.png", 32, 32, fill=(i*40, 0, 0))
        depth = _make_depth_png(tmp_path / f"f_{i:05d}_depth.png", 32, 32)
        frames.append({"rgb": str(rgb), "depth": str(depth)})

    calls = []
    def fake_refine(rgb_path, depth_path=None, canny_image=None, prompt="",
                    negative_prompt="", strength=0.5, seed=None,
                    cn_depth_scale=0.7, cn_canny_scale=0.5, steps=30,
                    guidance_scale=6.5):
        calls.append({"rgb": rgb_path, "seed": seed, "strength": strength})
        # Return a distinguishable image: tag with the frame index for the
        # assertion below.
        img = Image.new("RGB", (32, 32), (10, 20, 30))
        img.info["rgb_path"] = rgb_path
        return img

    monkeypatch.setattr(ig, "neural_refine_frame", fake_refine)

    results = ig.neural_refine_chunk(
        frames, prompt="scene", seed=42, strength=0.55, chunk_size=16,
        temporal_mode="per_frame",
    )
    assert len(results) == 5
    # Same seed used for every frame (temporal stability trick).
    assert all(c["seed"] == 42 for c in calls)
    # Order preserved.
    assert [c["rgb"] for c in calls] == [f["rgb"] for f in frames]
    assert all(c["strength"] == 0.55 for c in calls)


def test_refine_chunk_empty_list():
    assert ig.neural_refine_chunk([], prompt="x") == []


def test_refine_chunk_progress_callback_fires(tmp_path, monkeypatch):
    frames = [{"rgb": str(_make_rgb_png(tmp_path / f"f_{i}.png", 16, 16)),
               "depth": None}
              for i in range(3)]
    monkeypatch.setattr(ig, "neural_refine_frame",
                        lambda **kw: Image.new("RGB", (16, 16)))
    calls = []
    ig.neural_refine_chunk(frames, progress_callback=lambda i, n, m: calls.append((i, n)))
    assert calls == [(0, 3), (1, 3), (2, 3)]
