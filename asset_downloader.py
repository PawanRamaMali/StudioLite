"""Poly Haven asset downloader.

Pulls CC0 HDRIs and models from api.polyhaven.com into a local cache so the
Blender renderer can load real environment maps and meshes instead of
procedural stand-ins.

Cache layout:
    .blender_assets/
        hdris/<slug>/<slug>_<res>.hdr
        models/<slug>/<slug>.gltf
        models/<slug>/<slug>.bin
        models/<slug>/textures/*

The downloader never re-downloads a file whose md5 matches the API manifest.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time
import urllib.error
import urllib.request

API = "https://api.polyhaven.com"
HERE = pathlib.Path(__file__).resolve().parent
CACHE = HERE / ".blender_assets"
HDRIS = CACHE / "hdris"
MODELS = CACHE / "models"
UA = "StudioLite/0.1 (asset downloader)"


def _get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _get_json(url: str) -> dict:
    return json.loads(_get(url).decode("utf-8"))


def _md5(path: pathlib.Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _save(url: str, dest: pathlib.Path, expected_md5: str | None = None) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_md5 and _md5(dest) == expected_md5:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_hdri(slug: str, res: str = "2k", ext: str = "hdr") -> pathlib.Path:
    """Download an HDRI and return the local .hdr path.

    res: "1k" | "2k" | "4k" | "8k" (lower = faster download, enough for a reel).
    """
    files = _get_json(f"{API}/files/{slug}")
    hdri = files["hdri"][res][ext]
    dest = HDRIS / slug / f"{slug}_{res}.{ext}"
    _save(hdri["url"], dest, hdri.get("md5"))
    return dest


def fetch_model(slug: str, res: str = "1k", fmt: str = "gltf") -> pathlib.Path:
    """Download a Poly Haven model and return the main model path.

    Tries ``fmt`` first; falls back through gltf → fbx → blend if the chosen
    format isn't published for this asset. Pulls the main file plus every
    ``include`` entry so textures and buffers land next to it.
    """
    files = _get_json(f"{API}/files/{slug}")
    tried = []
    for candidate in [fmt, "gltf", "fbx", "blend"]:
        if candidate in tried:
            continue
        tried.append(candidate)
        if candidate in files and res in files[candidate]:
            fmt = candidate
            break
    else:
        raise RuntimeError(f"{slug!r} has none of {tried}; have {list(files)}")
    pack = files[fmt][res][fmt]
    main_url = pack["url"]
    main_name = main_url.rsplit("/", 1)[-1]
    root = MODELS / slug
    root.mkdir(parents=True, exist_ok=True)
    main_path = root / main_name
    _save(main_url, main_path, pack.get("md5"))
    for rel_name, spec in pack.get("include", {}).items():
        rel_rel = rel_name
        prefix = f"{slug}/"
        if rel_rel.startswith(prefix):
            rel_rel = rel_rel[len(prefix):]
        dest = root / rel_rel
        _save(spec["url"], dest, spec.get("md5"))
    return main_path


def list_assets(kind: str, categories: str | None = None) -> dict:
    url = f"{API}/assets?t={kind}"
    if categories:
        url += f"&c={categories}"
    return _get_json(url)


def ensure(slugs_hdri: list[str], slugs_model: list[str],
           hdri_res: str = "2k", model_res: str = "1k") -> dict:
    """Download all requested assets. Returns {slug: local_path}."""
    out: dict[str, str] = {}
    for slug in slugs_hdri:
        p = fetch_hdri(slug, res=hdri_res)
        out[slug] = str(p)
    for slug in slugs_model:
        p = fetch_model(slug, res=model_res)
        out[slug] = str(p)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdri", nargs="*", default=[])
    ap.add_argument("--model", nargs="*", default=[])
    ap.add_argument("--hdri-res", default="2k")
    ap.add_argument("--model-res", default="1k")
    ap.add_argument("--list", choices=["hdris", "models", "textures"])
    args = ap.parse_args()

    if args.list:
        data = list_assets(args.list)
        for slug in sorted(data.keys()):
            print(slug, "-", data[slug].get("name"))
    else:
        got = ensure(args.hdri, args.model,
                     hdri_res=args.hdri_res, model_res=args.model_res)
        for slug, path in got.items():
            print(f"{slug}\t{path}")
