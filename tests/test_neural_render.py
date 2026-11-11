"""Phase 4 tests: /api/v1/scene/* endpoints + neural_render driver.

All heavy work (Blender, diffusers, ffmpeg) is monkeypatched so these run
without a GPU and without a Blender install."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image


def _fresh_api(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STUDIOLITE_AUTH", "off")
    for name in list(sys.modules):
        if name == "api_server" or name.startswith("api_server."):
            del sys.modules[name]
    api = importlib.import_module("api_server")
    from fastapi.testclient import TestClient
    return api, TestClient(api.app)


class _Immediate:
    """Inline Thread so test control-flow is deterministic."""
    def __init__(self, *, target, args, daemon=False):
        self.target, self.args = target, args
    def start(self):
        self.target(*self.args)


# ---------------------------------------------------------------------------
# /api/v1/scene/templates
# ---------------------------------------------------------------------------

def test_scene_templates_returns_core_set(tmp_path, monkeypatch):
    _api, client = _fresh_api(monkeypatch, tmp_path)
    r = client.get("/api/v1/scene/templates")
    assert r.status_code == 200
    ids = {t["id"] for t in r.json()["templates"]}
    # The set grows as shot variants land; assert the stable core is present.
    assert {"paper_plane_city", "forest_walk", "product_shot",
            "room_interior"} <= ids


# ---------------------------------------------------------------------------
# /api/v1/scene/preview
# ---------------------------------------------------------------------------

def test_scene_preview_from_template(tmp_path, monkeypatch):
    _api, client = _fresh_api(monkeypatch, tmp_path)
    r = client.post("/api/v1/scene/preview", json={
        "template": "paper_plane_city", "prompt": "x",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["num_frames"] > 0
    assert body["scene_spec"]["objects"]  # non-empty


def test_scene_preview_requires_spec_or_template(tmp_path, monkeypatch):
    _api, client = _fresh_api(monkeypatch, tmp_path)
    r = client.post("/api/v1/scene/preview", json={"prompt": "x"})
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# /api/v1/scene/render dispatch
# ---------------------------------------------------------------------------

def test_scene_render_rejects_unknown_template(tmp_path, monkeypatch):
    _api, client = _fresh_api(monkeypatch, tmp_path)
    r = client.post("/api/v1/scene/render", json={
        "template": "not_a_template", "prompt": "x",
    })
    assert r.status_code == 422


def test_scene_render_rejects_missing_style_ref(tmp_path, monkeypatch):
    _api, client = _fresh_api(monkeypatch, tmp_path)
    r = client.post("/api/v1/scene/render", json={
        "template": "paper_plane_city", "prompt": "x",
        "style_ref_path": str(tmp_path / "ghost.png"),
    })
    assert r.status_code == 422


def test_scene_render_requires_spec_or_template(tmp_path, monkeypatch):
    _api, client = _fresh_api(monkeypatch, tmp_path)
    r = client.post("/api/v1/scene/render", json={"prompt": "x"})
    assert r.status_code == 422


def test_scene_render_rejects_bad_temporal_mode(tmp_path, monkeypatch):
    _api, client = _fresh_api(monkeypatch, tmp_path)
    r = client.post("/api/v1/scene/render", json={
        "template": "paper_plane_city", "prompt": "x",
        "temporal_mode": "junk",
    })
    assert r.status_code == 422


def test_scene_render_dispatches_runner(tmp_path, monkeypatch):
    api, client = _fresh_api(monkeypatch, tmp_path)
    seen = {}
    def fake_run(job_id, req):
        seen["job_id"] = job_id
        seen["template"] = req.template
        seen["prompt"] = req.prompt
        seen["mode"] = req.temporal_mode
    monkeypatch.setattr(api, "_run_neural_render", fake_run, raising=True)
    monkeypatch.setattr(api.threading, "Thread", _Immediate, raising=True)
    r = client.post("/api/v1/scene/render", json={
        "template": "paper_plane_city",
        "prompt": "neon city reel",
        "temporal_mode": "per_frame",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["job_id"] == seen["job_id"]
    assert seen["template"] == "paper_plane_city"
    assert seen["prompt"] == "neon city reel"
    assert seen["mode"] == "per_frame"


# ---------------------------------------------------------------------------
# neural_render.generate_neural_render with injected renderer/refiner/encoder
# ---------------------------------------------------------------------------

def test_generate_neural_render_wires_pipeline(tmp_path, monkeypatch):
    import blender_renderer as br
    import neural_render as nr

    # Fake renderer: produce 4 fake RGB PNG + depth siblings.
    rendered_paths = []
    def fake_renderer(spec, out_dir, progress_callback=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, spec.num_frames + 1):
            rgb = out_dir / f"f_{i:05d}.png"
            depth = out_dir / f"f_{i:05d}_depth.png"
            Image.new("RGB", (16, 16), (i*30, 0, 0)).save(rgb)
            Image.new("L", (16, 16), i*30).save(depth)
            rendered_paths.append(str(rgb))
            if progress_callback:
                progress_callback(i, spec.num_frames, f"frame {i}")
        return sorted(str(p) for p in out_dir.glob("f_*.png")
                      if "_depth" not in p.name)

    refined_calls = {}
    def fake_refiner(frames, **kw):
        refined_calls["n"] = len(frames)
        refined_calls["seed"] = kw.get("seed")
        refined_calls["strength"] = kw.get("strength")
        refined_calls["mode"] = kw.get("temporal_mode")
        refined_calls["prompt"] = kw.get("prompt")
        return [Image.new("RGB", (16, 16), (0, 20, 0)) for _ in frames]

    encode_calls = {}
    def fake_encoder(frames_glob, out_mp4, fps):
        encode_calls["glob"] = frames_glob
        encode_calls["fps"] = fps
        Path(out_mp4).write_bytes(b"\x00" * 32)
        return out_mp4

    spec = br.load_template("room_interior", duration=0.25, fps=16, resolution=(16, 16))
    out = nr.generate_neural_render(
        scene_spec=spec.to_dict(),
        prompt="scene",
        seed=7, refine_strength=0.5, steps=4, temporal_mode="per_frame",
        work_dir=str(tmp_path / "work"),
        out_path=str(tmp_path / "out.mp4"),
        _renderer=fake_renderer, _refiner=fake_refiner, _encoder=fake_encoder,
    )
    assert Path(out).exists()
    assert refined_calls["n"] == spec.num_frames
    assert refined_calls["seed"] == 7
    assert refined_calls["mode"] == "per_frame"
    assert refined_calls["prompt"] == "scene"
    assert encode_calls["fps"] == 16
    # Refined frames were written next to the glob
    refined_dir = Path(tmp_path / "work" / "refined")
    assert sorted(p.name for p in refined_dir.glob("r_*.png")) \
        == [f"r_{i:05d}.png" for i in range(1, spec.num_frames + 1)]


def test_generate_neural_render_progress_flow(tmp_path, monkeypatch):
    import blender_renderer as br
    import neural_render as nr

    def fake_renderer(spec, out_dir, progress_callback=None):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        for i in range(1, spec.num_frames + 1):
            p = Path(out_dir) / f"f_{i:05d}.png"
            Image.new("RGB", (8, 8)).save(p)
            if progress_callback:
                progress_callback(i, spec.num_frames, "")
        return sorted(str(x) for x in Path(out_dir).glob("f_*.png"))

    def fake_refiner(frames, progress_callback=None, **kw):
        for i, _ in enumerate(frames):
            if progress_callback:
                progress_callback(i, len(frames), "")
        return [Image.new("RGB", (8, 8)) for _ in frames]

    def fake_encoder(frames_glob, out_mp4, fps):
        Path(out_mp4).write_bytes(b"\x00")
        return out_mp4

    spec = br.load_template("room_interior", duration=0.25, fps=8, resolution=(8, 8))
    buckets = []
    nr.generate_neural_render(
        scene_spec=spec.to_dict(), prompt="x",
        work_dir=str(tmp_path / "w"), out_path=str(tmp_path / "o.mp4"),
        _renderer=fake_renderer, _refiner=fake_refiner, _encoder=fake_encoder,
        progress_callback=lambda c, t, m: buckets.append(c),
    )
    # Render phase stays in 0-30, refine in 30-90, encode hits 90 then 100
    assert any(b <= 30 for b in buckets), "no render-phase progress"
    assert any(30 < b <= 90 for b in buckets), "no refine-phase progress"
    assert buckets[-1] == 100
