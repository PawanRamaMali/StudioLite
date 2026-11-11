"""Unit tests for blender_renderer. All bpy-dependent code is monkeypatched
so these run in CI without a GPU or a Blender install."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import blender_renderer as br


# ---------------------------------------------------------------------------
# Spec serialisation
# ---------------------------------------------------------------------------

def test_scene_spec_roundtrip():
    s1 = br.load_template("paper_plane_city")
    d = s1.to_dict()
    s2 = br.SceneSpec.from_dict(d)
    assert s1.duration == s2.duration
    assert len(s1.camera_track) == len(s2.camera_track)
    assert len(s1.objects) == len(s2.objects)
    assert s1.objects[0].keyframes[0].t == s2.objects[0].keyframes[0].t
    # tuple vs list must not drift
    assert tuple(s2.resolution) == s1.resolution


def test_num_frames_matches_duration():
    s = br.SceneSpec(duration=2.5, fps=24)
    assert s.num_frames == 60


def test_list_templates_includes_core_entries():
    ids = {t["id"] for t in br.list_templates()}
    # The exact set grows as new shot variants are added; assert the stable
    # core templates are present rather than hard-coding the total count.
    assert {"paper_plane_city", "forest_walk", "product_shot",
            "room_interior"} <= ids


@pytest.mark.parametrize("tid", ["paper_plane_city", "city_establish",
                                  "city_track", "city_overhead",
                                  "forest_walk", "product_shot",
                                  "room_interior"])
def test_each_template_loads_valid(tid):
    s = br.load_template(tid)
    assert s.num_frames > 0
    assert s.resolution[0] > 0 and s.resolution[1] > 0
    assert len(s.lights) >= 1
    # Every object has a template id.
    for o in s.objects:
        assert o.template != ""


def test_unknown_template_raises():
    with pytest.raises(KeyError):
        br.load_template("not_a_template")


# ---------------------------------------------------------------------------
# Subprocess dispatcher: we don't actually launch Blender, we fake it.
# ---------------------------------------------------------------------------

class _FakePopen:
    """Subprocess double that emits a scripted PROGRESS stream."""
    def __init__(self, n_frames: int, rc: int = 0, extra_lines=()):
        self._lines = [f"PROGRESS {i+1}/{n_frames}" for i in range(n_frames)]
        self._lines.extend(extra_lines)
        self._lines.append("")  # sentinel
        self.stdout = SimpleNamespace(readline=self._readline)
        self.returncode = rc
        self._dead = False

    def _readline(self):
        return self._lines.pop(0) + "\n" if self._lines else ""

    def wait(self, timeout=None):
        self._dead = True
        return self.returncode

    def kill(self):
        self._dead = True


def _fake_rgb_frames(out_dir: Path, n: int):
    """Simulate Blender writing f_00001.png + depth/normal siblings."""
    for i in range(1, n + 1):
        (out_dir / f"f_{i:05d}.png").write_bytes(b"\x89PNG\r\n")
        (out_dir / f"f_{i:05d}_depth.png").write_bytes(b"\x89PNG\r\n")
        (out_dir / f"f_{i:05d}_normal.png").write_bytes(b"\x89PNG\r\n")


def test_render_subprocess_streams_progress(tmp_path, monkeypatch):
    spec = br.SceneSpec(duration=1.0, fps=4)  # 4 frames
    n = spec.num_frames

    # Pretend bpy is importable.
    monkeypatch.setattr(br.subprocess, "run",
                        lambda *a, **kw: SimpleNamespace(returncode=0, stderr="",
                                                         stdout="4.2.0"))

    def fake_popen(cmd, **kw):
        _fake_rgb_frames(tmp_path, n)
        return _FakePopen(n_frames=n)

    monkeypatch.setattr(br.subprocess, "Popen", fake_popen)

    progress_calls = []
    frames = br.render_subprocess(
        spec, str(tmp_path),
        progress_callback=lambda cur, total, msg: progress_calls.append((cur, total)),
    )
    assert len(frames) == n
    # Frame paths are returned in order.
    assert frames == sorted(frames)
    # Depth siblings exist next to each RGB.
    for f in frames:
        depth = f.replace(".png", "_depth.png")
        assert Path(depth).exists()
    # Progress was streamed 4 times with increasing current.
    assert [c for c, _t in progress_calls] == [1, 2, 3, 4]
    assert all(t == n for _c, t in progress_calls)


def test_render_subprocess_raises_without_blender(tmp_path, monkeypatch):
    spec = br.SceneSpec(duration=0.1, fps=4)
    # No BLENDER_EXE, no blender in PATH, bpy import probe fails.
    monkeypatch.setenv("BLENDER_EXE", "")
    monkeypatch.setattr(br.shutil, "which", lambda name: None)
    monkeypatch.setattr(br.subprocess, "run",
                        lambda *a, **kw: SimpleNamespace(returncode=1,
                                                         stderr="ModuleNotFoundError: No module named 'bpy'",
                                                         stdout=""))
    with pytest.raises(RuntimeError, match="Blender is not available"):
        br.render_subprocess(spec, str(tmp_path))


def test_render_subprocess_propagates_nonzero_exit(tmp_path, monkeypatch):
    spec = br.SceneSpec(duration=0.25, fps=4)
    monkeypatch.setattr(br.subprocess, "run",
                        lambda *a, **kw: SimpleNamespace(returncode=0, stderr="",
                                                         stdout="4.2.0"))
    monkeypatch.setattr(br.subprocess, "Popen",
                        lambda cmd, **kw: _FakePopen(0, rc=2, extra_lines=["something went wrong"]))
    with pytest.raises(RuntimeError, match="exit code 2"):
        br.render_subprocess(spec, str(tmp_path))


def test_render_subprocess_prefers_blender_exe(tmp_path, monkeypatch):
    """When BLENDER_EXE is set (or `blender` is on PATH), the dispatcher
    uses the CLI form, not the bpy probe."""
    spec = br.SceneSpec(duration=0.25, fps=4)
    captured = {}

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        _fake_rgb_frames(tmp_path, spec.num_frames)
        return _FakePopen(n_frames=spec.num_frames)

    monkeypatch.setenv("BLENDER_EXE", r"C:\fake\blender.exe")
    monkeypatch.setattr(br.subprocess, "Popen", fake_popen)
    # The bpy probe should NOT be called.
    def should_not_run(*a, **kw):
        raise AssertionError("bpy probe should not run when BLENDER_EXE is set")
    monkeypatch.setattr(br.subprocess, "run", should_not_run)

    br.render_subprocess(spec, str(tmp_path))
    assert captured["cmd"][0].endswith("blender.exe")
    assert "--background" in captured["cmd"]
    assert "--python" in captured["cmd"]
