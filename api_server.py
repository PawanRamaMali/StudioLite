"""
StudioLite REST API Server

Run with: uvicorn api_server:app --host 0.0.0.0 --port 8000
Or: python api_server.py
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, WebSocket, WebSocketDisconnect, Depends, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from typing import Any, Optional, Dict, List
import logging
import threading
import uuid
import time
import os
import secrets
import traceback

logger = logging.getLogger("studiolite.api")

# ---------------------------------------------------------------------------
# Security config
#
# Everything below is opt-out via env var, so the dev inner-loop stays
# painless: without any config, we still bind loopback and pick a fresh
# random token on each start (written to `.auth` so the local UI can
# read it). Set STUDIOLITE_AUTH=off to disable auth entirely (local dev
# only), STUDIOLITE_HOST to override the bind address (e.g. 0.0.0.0 for
# LAN access - you also need to accept the security implications), and
# STUDIOLITE_ALLOWED_ORIGINS to a comma list for CORS.
# ---------------------------------------------------------------------------

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTH_FILE = os.path.join(ROOT_DIR, ".auth")


def _load_or_make_token() -> str:
    """Return the persisted token from `.auth` if present, else mint a new
    one, write it, and return it. Tokens are 32-byte URL-safe strings and
    the file is written 0600 where the platform respects it."""
    if os.path.exists(AUTH_FILE):
        try:
            with open(AUTH_FILE, "r", encoding="utf-8") as f:
                tok = f.read().strip()
                if tok:
                    return tok
        except OSError:
            pass
    tok = secrets.token_urlsafe(32)
    try:
        with open(AUTH_FILE, "w", encoding="utf-8") as f:
            f.write(tok)
        try:
            os.chmod(AUTH_FILE, 0o600)
        except OSError:
            pass
    except OSError as e:
        logger.warning("Could not persist auth token to %s: %s", AUTH_FILE, e)
    return tok


_AUTH_MODE = os.environ.get("STUDIOLITE_AUTH", "on").lower()
_AUTH_ENABLED = _AUTH_MODE not in ("off", "disabled", "false", "0", "")
API_TOKEN = _load_or_make_token() if _AUTH_ENABLED else ""

_api_key_scheme = APIKeyHeader(name="X-StudioLite-Token", auto_error=False)


async def require_auth(token: Optional[str] = Depends(_api_key_scheme)) -> None:
    """FastAPI dependency for endpoints that mutate state. Read endpoints
    can opt in the same way. Skipped when STUDIOLITE_AUTH=off."""
    if not _AUTH_ENABLED:
        return
    if not token or not secrets.compare_digest(token, API_TOKEN):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Missing or invalid X-StudioLite-Token header.")


async def _ws_authorized(websocket: WebSocket) -> bool:
    """Websocket counterpart of the HTTP auth middleware, which never sees
    ws handshakes. Browsers can't set headers on ws, so the token comes as
    `?token=`. On failure the handshake is rejected (close before accept)
    and the handler should return immediately."""
    if not _AUTH_ENABLED:
        return True
    token = websocket.query_params.get("token", "")
    if token and secrets.compare_digest(token, API_TOKEN):
        return True
    await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
    return False


_default_origins = "http://localhost:3000,http://127.0.0.1:3000"
_origins = [o.strip() for o in os.environ.get(
    "STUDIOLITE_ALLOWED_ORIGINS", _default_origins).split(",") if o.strip()]

app = FastAPI(
    title="StudioLite API",
    version="1.0.0",
    description="AI Video Generation & Editing API",
)

# CORS: tight allowlist by default. Set STUDIOLITE_ALLOWED_ORIGINS=* only
# if you understand the credential-exposure implications.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*", "X-StudioLite-Token"],
)


# Paths that stay open without auth: the OpenAPI docs, a lightweight
# status/version probe, static asset mounts (which serve project output
# users already chose to publish), and websocket handshakes (they carry
# the token as a query param since browsers can't set custom headers on
# ws). Everything else is gated by X-StudioLite-Token unless auth is off.
_AUTH_EXEMPT_PATH_PREFIXES = (
    "/static/",
    "/docs", "/redoc", "/openapi.json",
    "/api/v1/system/auth-status",  # public read-only "is auth on?" probe
    "/api/v1/health",  # liveness probe for Docker HEALTHCHECK / load balancers
)
_AUTH_EXEMPT_METHODS = ("OPTIONS",)  # CORS preflight


@app.middleware("http")
async def _auth_middleware(request: Request, call_next):
    """Global auth gate. Skipped when STUDIOLITE_AUTH=off, when the request
    method is OPTIONS (CORS preflight), and for the exempt-path allowlist.
    Websockets carry the token as a `?token=` query param since browsers
    can't set custom headers on WS handshakes - checked below where WS
    handlers accept the connection."""
    if not _AUTH_ENABLED:
        return await call_next(request)
    if request.method in _AUTH_EXEMPT_METHODS:
        return await call_next(request)
    path = request.url.path
    if any(path.startswith(p) for p in _AUTH_EXEMPT_PATH_PREFIXES):
        return await call_next(request)
    token = request.headers.get("X-StudioLite-Token") or request.query_params.get("token", "")
    if not token or not secrets.compare_digest(token, API_TOKEN):
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=401,
            content={"detail": "Missing or invalid X-StudioLite-Token"},
        )
    return await call_next(request)


@app.get("/api/v1/system/auth-status")
async def auth_status():
    """Unauthenticated probe so a fresh UI knows whether it needs to ask
    for a token. Does NOT return the token itself - the token lives in
    the `.auth` file next to api_server.py and the local user has read
    access to it."""
    return {
        "auth_enabled": _AUTH_ENABLED,
        "auth_file_hint": ".auth" if _AUTH_ENABLED else None,
        "header": "X-StudioLite-Token",
        "ws_query": "token",
    }

# Root/output directories (ROOT_DIR is defined above with the auth block).
OUTPUT_DIR = os.path.join(ROOT_DIR, ".mp")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Character portraits directory
CHAR_PORTRAITS_DIR = os.path.join(OUTPUT_DIR, "character_portraits")
os.makedirs(CHAR_PORTRAITS_DIR, exist_ok=True)

# Serve character portraits as static files
app.mount("/static/portraits", StaticFiles(directory=CHAR_PORTRAITS_DIR), name="portraits")

# Image studio output (text-to-image, edits, upscales, etc.)
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(IMAGES_DIR, exist_ok=True)
app.mount("/static/images", StaticFiles(directory=IMAGES_DIR), name="images")

# Live transcripts directory
TRANSCRIPTS_DIR = os.path.join(OUTPUT_DIR, "transcripts")
os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
app.mount("/static/transcripts", StaticFiles(directory=TRANSCRIPTS_DIR), name="transcripts")

# Live screen-OCR transcripts directory
SCREEN_TRANSCRIPTS_DIR = os.path.join(OUTPUT_DIR, "screen_transcripts")
os.makedirs(SCREEN_TRANSCRIPTS_DIR, exist_ok=True)
app.mount("/static/screen_transcripts", StaticFiles(directory=SCREEN_TRANSCRIPTS_DIR), name="screen_transcripts")

# Extracted routers. Each module keeps its own imports and Pydantic
# models - mounting here rather than in each router file so the auth
# middleware above sees them the same way it sees inline endpoints.
from api.routers import health as _health_router
from api.routers import licensing as _licensing_router
from api.routers import telemetry as _telemetry_router
from api.routers import env_vars as _env_vars_router
from api.routers import models_inventory as _models_inventory_router
app.include_router(_health_router.router)
app.include_router(_licensing_router.router)
app.include_router(_telemetry_router.router)
app.include_router(_env_vars_router.router)
app.include_router(_models_inventory_router.router)

# ---------------------------------------------------------------------------
# Job tracking
#
# Backed by SQLite via filmmaker.job_store so a process restart leaves the
# jobs list intact and long-running renders survive an accidental Ctrl-C.
# The store still quacks like the old ``dict[str, dict]`` for existing
# callsites, so nothing else in this file changed shape.
# ---------------------------------------------------------------------------
from filmmaker.job_store import PersistentJobStore

_JOB_DB_PATH = os.environ.get(
    "STUDIOLITE_JOB_DB",
    os.path.join(ROOT_DIR, ".mp", "jobs.sqlite3"),
)
jobs = PersistentJobStore(_JOB_DB_PATH)
_jobs_lock = threading.Lock()
# On startup any job left in-flight from a previous process gets flipped
# to 'interrupted' so the UI can offer a retry instead of showing a
# stuck spinner forever.
_INTERRUPTED_JOBS = jobs.recover_interrupted_jobs()
# job_id -> threading.Event. A worker calls `_should_cancel(job_id)` at
# safe checkpoints; set() flips that check to True and the worker exits
# cleanly with status="cancelled". Every _create_job() now registers an
# event automatically - even runners that don't yet consult it are at
# least honest about the flag on the API surface.
_cancel_events: dict[str, "threading.Event"] = {}

# job_id -> list[subprocess.Popen]. Long-running ffmpeg / model shell-outs
# register themselves so cancel can send SIGTERM (Windows: terminate)
# instead of only waiting for the next Python checkpoint. On cancel we
# walk the list and kill anything still running; on job completion the
# runner clears its entry so we don't try to signal a stale PID.
_job_subprocesses: dict[str, list] = {}
_job_subprocesses_lock = threading.Lock()


def _create_job(kind: str, params: dict | None = None) -> str:
    job_id = str(uuid.uuid4())
    with _jobs_lock:
        jobs[job_id] = {
            "status": "queued",
            "progress": 0.0,
            "message": "",
            "result": None,
            "error": None,
            "created_at": time.time(),
            "kind": kind,
            "params": params or {},
        }
    # Every job is cancellable in principle. A runner opts *in* to actually
    # honoring cancel by calling _should_cancel or _register_subprocess.
    _cancel_events[job_id] = threading.Event()
    return job_id


def _update_job(job_id: str, **kwargs):
    with _jobs_lock:
        if job_id in jobs:
            # Route through the store so the SQLite row and the in-memory
            # cache stay in sync. Plain `jobs[job_id].update(...)` would
            # only touch the in-memory dict.
            jobs.update_fields(job_id, **kwargs)


def _should_cancel(job_id: str) -> bool:
    """Non-blocking cancel probe. Runners in inference / long ffmpeg
    loops call this at safe checkpoints and bail cleanly on True.
    Absence of an event (older jobs that predate this registry) is
    treated as 'not cancelled'."""
    event = _cancel_events.get(job_id)
    return bool(event and event.is_set())


def _register_subprocess(job_id: str, proc) -> None:
    """Attach a Popen to the job so cancel can terminate it.
    The runner should still monitor the process itself; this just makes
    cancel effective without waiting for the process to check in."""
    with _job_subprocesses_lock:
        _job_subprocesses.setdefault(job_id, []).append(proc)


def _clear_subprocesses(job_id: str) -> None:
    """Called when a runner finishes (success or failure) so we don't
    leak references or kill stale PIDs on a future cancel."""
    with _job_subprocesses_lock:
        _job_subprocesses.pop(job_id, None)


def _terminate_job_subprocesses(job_id: str) -> int:
    """Signal every subprocess attached to this job. Returns how many
    processes actually got a terminate call - the rest were already
    done. Terminate is polite on Unix (SIGTERM) and hard on Windows
    (WM_CLOSE / TerminateProcess); the runner handles cleanup around
    the killed process."""
    killed = 0
    with _job_subprocesses_lock:
        procs = list(_job_subprocesses.get(job_id, []))
    for p in procs:
        try:
            if p.poll() is None:
                p.terminate()
                killed += 1
        except Exception:  # noqa: BLE001
            # Popen already reaped / OS refused - nothing to do.
            pass
    return killed


def _job_response(job_id: str) -> dict:
    with _jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    return {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "message": job.get("message", ""),
        "result": job.get("result"),
        "error": job.get("error"),
        "created_at": job["created_at"],
        "elapsed": round(time.time() - job["created_at"], 2),
    }


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class TextToVideoRequest(BaseModel):
    prompt: str
    negative_prompt: str = "low quality, blurry, distorted"
    engine: str = "wan"  # wan, ltx, cogvideox, hunyuan
    model: str = "1.3b"
    resolution: str = "480p"
    num_frames: int = 49
    num_inference_steps: int = 30
    guidance_scale: float = 5.0
    fps: int = 16
    seed: Optional[int] = None


class ImageToVideoRequest(BaseModel):
    prompt: str
    image_path: str
    engine: str = "wan"
    model: str = "1.3b"
    resolution: str = "480p"
    num_frames: int = 49
    num_inference_steps: int = 30
    guidance_scale: float = 5.0
    fps: int = 16
    seed: Optional[int] = None


class StoryScene(BaseModel):
    title: str = ""
    visual: str = ""
    narration: str = ""
    duration: int = 10
    characters: list[str] = []  # Character IDs/names in this scene (for per-scene IP-Adapter)

class StoryRequest(BaseModel):
    concept: str
    num_scenes: int = Field(default=4, ge=1, le=8)
    genre: str = "Cinematic"
    mood: str = "Epic"
    engine: str = "wan"
    model: str = "1.3b"
    enable_narration: bool = True
    continuity_mode: str = "Prompt Anchoring"
    visual_anchor: str = ""
    transition_type: str = "cut"
    num_frames: int = 49
    fps: int = 16
    resolution: str = "480p"
    scenes: list[StoryScene] = []  # If provided, use these instead of LLM generation
    # IP-Adapter character consistency
    ip_adapter_enabled: bool = True  # Enable IP-Adapter auto-capture from first scene
    ip_adapter_strength: float = 0.6  # 0.0-1.0, how strongly to enforce character appearance
    character_ref_images: list[str] = []  # Paths to character reference images (uploaded)
    # Quality settings
    quality_preset: str = "standard"  # draft, standard, high
    enable_upscale: bool = False  # Post-process upscale with Real-ESRGAN
    enable_interpolation: bool = False  # RIFE frame interpolation for smoother motion
    interpolation_multiplier: int = 2  # RIFE output fps multiplier: 2, 4, or 8
    # Engine override - "auto" picks best available (Wan 2.2 > Hunyuan 1.5 > LTX-2.3 > VACE > T2V).
    # Map quality tiers: "draft" -> LTX-2.3, "balanced" -> Hunyuan 1.5, "quality" -> Wan 2.2.
    video_engine: str = "auto"
    # LatentSync 1.6 post-processing for talking-head scenes.
    enable_lip_sync: bool = False
    # Target platform format: "reels", "shorts", "tiktok", "square",
    # "feed_portrait", "landscape". Drives gen dims, duration cap, target fps,
    # and the one-click Social Export defaults. Empty keeps legacy landscape.
    format_id: str = ""
    # Beat template id (see story_beats.TEMPLATES). When set, the LLM script
    # prompt is seeded with the template's pacing stubs so the hook is short,
    # the payoff gets the time it needs, and no beat becomes filler. Empty
    # falls back to uniform scenes - the legacy behaviour.
    beat_template: str = ""
    # Target total duration in seconds when a beat template is picked. Used to
    # size each beat's weight share. Ignored when beat_template is blank.
    beat_total_duration_s: float = 30.0


class TTSRequest(BaseModel):
    text: str
    voice: str = "Amy"
    engine: str = "piper"  # piper or kitten
    persona: str = ""               # optional persona id from list_personas()
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    pitch: float = Field(default=0.0, ge=-12.0, le=12.0)
    volume: float = Field(default=1.0, ge=0.0, le=3.0)
    output_format: str = "wav"      # 'wav' or 'mp3'


class SFXRequest(BaseModel):
    sfx_type: str = ""  # one of generate_sfx_procedural's preset keys, or empty when using prompt
    prompt: str = ""    # free-text description (matched to a preset by keyword)
    duration: float = Field(default=2.0, ge=0.2, le=30.0)


class RestructureRequest(BaseModel):
    session_id: str
    model: str
    style: str = "cleanup"
    custom_prompt: Optional[str] = None
    title: Optional[str] = None
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    host: Optional[str] = None  # override OLLAMA_HOST per request


class TrimRequest(BaseModel):
    video_path: str
    start_time: float = Field(..., ge=0)
    end_time: float = Field(..., gt=0)


class MergeRequest(BaseModel):
    video_paths: list[str]
    transition: str = "cut"  # cut, crossfade
    transition_duration: float = Field(default=1.0, ge=0)


class UpscaleRequest(BaseModel):
    video_path: str
    scale: int = Field(default=2, ge=1, le=4)
    preset: str = "quality_2x"
    # Explicit backend override. "auto" picks from the preset table.
    # Valid: lanczos | realesrgan | seedvr2
    backend: str = "auto"


# Preset id -> (backend, scale). The panel sends preset + backend; backend
# "auto" resolves from here. Keep in sync with web/components/panels/UpscalePanel.tsx.
_UPSCALE_PRESET_BACKENDS: dict[str, tuple[str, int]] = {
    "fast_2x":     ("lanczos",    2),
    "quality_2x":  ("realesrgan", 2),
    "ultra_4x":    ("realesrgan", 4),
    "anime_4x":    ("realesrgan", 4),
    "seedvr2_4k":  ("seedvr2",    4),
}


class ExtractAudioRequest(BaseModel):
    video_path: str
    format: str = "wav"  # wav | mp3


class CaptionRequest(BaseModel):
    video_path: str
    # If omitted, auto-transcribe via faster-whisper on the video's audio.
    srt_path: Optional[str] = None
    language: Optional[str] = None  # ISO code, or null for auto-detect
    # Styling for the burned-in subtitles. See captions.CaptionStyle for defaults.
    font_name: str = "Arial"
    font_size: int = Field(default=24, ge=8, le=96)
    font_color: str = "white"
    outline_color: str = "black"
    outline_width: int = Field(default=2, ge=0, le=6)
    bold: bool = False
    italic: bool = False
    # libass numpad: 2=bottom-centre, 8=top-centre, 5=middle. The panel
    # exposes top/middle/bottom.
    position: str = "bottom"  # top | middle | bottom
    margin_v: int = Field(default=32, ge=0, le=400)


class KaraokeCaptionsRequest(BaseModel):
    """Build an animated word-highlight (karaoke) .ass subtitle file.

    Accepts either raw whisper-style segments with word-level timings, or a
    flat list of word dicts. Response is the path to the written .ass file.
    """
    # Either segments OR words - segments preferred when available.
    segments: list[dict] = Field(default_factory=list)
    words: list[dict] = Field(default_factory=list)
    font_name: str = "Arial"
    font_size: int = Field(default=72, ge=18, le=180)
    primary_color: str = "FFFFFF"       # inactive word
    highlight_color: str = "FFD54A"     # active word
    outline_color: str = "000000"
    outline_width: int = Field(default=3, ge=0, le=10)
    bold: bool = True
    max_words_per_line: int = Field(default=4, ge=1, le=10)
    video_width: int = 1080
    video_height: int = 1920
    margin_v: int = Field(default=120, ge=0, le=800)


@app.post("/api/v1/captions/karaoke")
async def captions_karaoke(req: KaraokeCaptionsRequest):
    """Emit an .ass subtitle file with per-word color animation.

    Pure build - no video, no ffmpeg. The returned path can be fed to the
    Social Export endpoint's ``subtitle_path`` or to ffmpeg directly.
    """
    import karaoke_captions
    if req.words:
        words = req.words
    elif req.segments:
        words = karaoke_captions.words_from_segments(req.segments)
    else:
        raise HTTPException(status_code=422, detail="Provide `words` or `segments`.")
    if not words:
        raise HTTPException(status_code=422,
                            detail="No usable words found in request.")
    style = karaoke_captions.KaraokeStyle(
        font_name=req.font_name,
        font_size=req.font_size,
        primary_color=req.primary_color,
        highlight_color=req.highlight_color,
        outline_color=req.outline_color,
        outline_width=req.outline_width,
        bold=req.bold,
        max_words_per_line=req.max_words_per_line,
        video_width=req.video_width,
        video_height=req.video_height,
        margin_v=req.margin_v,
    )
    out_name = f"karaoke_{uuid.uuid4().hex[:8]}.ass"
    out_path = os.path.join(OUTPUT_DIR, "captions", out_name)
    karaoke_captions.write_ass_file(words, out_path, style)
    return {"ass_path": out_path, "word_count": len(words)}


class VideoPathRequest(BaseModel):
    video_path: str


class CompressRequest(BaseModel):
    video_path: str
    preset: str = "medium"  # high | medium | low


class RotateFlipRequest(BaseModel):
    video_path: str
    rotate: int = 0  # 0 | 90 | 180 | 270
    flip: str = "none"  # none | horizontal | vertical


class ReverseRequest(BaseModel):
    video_path: str
    include_audio: bool = False


class LoopRequest(BaseModel):
    video_path: str
    count: int = Field(default=2, ge=2, le=20)


class StabilizeRequest(BaseModel):
    video_path: str
    shakiness: int = Field(default=5, ge=1, le=10)
    accuracy: int = Field(default=9, ge=1, le=15)


class ColorCorrectionRequest(BaseModel):
    video_path: str
    brightness: float = Field(default=0.0, ge=-1.0, le=1.0)
    contrast: float = Field(default=1.0, ge=0.0, le=3.0)
    saturation: float = Field(default=1.0, ge=0.0, le=3.0)
    hue: float = Field(default=0.0, ge=-180.0, le=180.0)


class RegionEffectRequest(BaseModel):
    video_path: str
    x: int = Field(default=0, ge=0)
    y: int = Field(default=0, ge=0)
    width: int = Field(default=200, ge=1)
    height: int = Field(default=120, ge=1)
    mode: str = "blur"  # blur | pixelate
    strength: int = Field(default=12, ge=2, le=80)


class PictureInPictureRequest(BaseModel):
    video_path: str
    overlay_path: str
    position: str = "bottom_right"  # top_left | top_right | bottom_left | bottom_right | center
    size_percent: int = Field(default=25, ge=10, le=80)
    margin: int = Field(default=24, ge=0, le=200)


class BackgroundMusicRequest(BaseModel):
    video_path: str
    audio_path: str
    music_volume: float = Field(default=0.35, ge=0.0, le=2.0)
    video_volume: float = Field(default=1.0, ge=0.0, le=2.0)


class SpeedRequest(BaseModel):
    video_path: str
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    keep_audio: bool = True


class GifRequest(BaseModel):
    video_path: str
    start_time: float = Field(default=0.0, ge=0.0)
    duration: float = Field(default=3.0, gt=0.0, le=30.0)
    fps: int = Field(default=12, ge=4, le=30)
    width: int = Field(default=480, ge=120, le=1280)


class ChromaKeyRequest(BaseModel):
    video_path: str
    mode: str = Field(default="transparent")  # transparent|color|image|video
    key_color: str = Field(default="green")
    similarity: float = Field(default=0.15, ge=0.0, le=1.0)
    blend: float = Field(default=0.08, ge=0.0, le=1.0)
    out_width: int = Field(default=1280, ge=120, le=7680)
    out_height: int = Field(default=720, ge=120, le=4320)
    fps: int = Field(default=30, ge=1, le=120)
    audio: str = Field(default="copy")  # copy|drop
    background_color: str = Field(default="0x000000")  # color mode only
    background_path: Optional[str] = None               # image / video modes


class VideoInfoRequest(BaseModel):
    video_path: str


class SceneDetectRequest(BaseModel):
    video_path: str
    threshold: float = Field(default=10.0, ge=0.0, le=100.0,
                             description="Lower = more cuts detected. scdet default is 10.")
    min_scene_length: float = Field(default=1.0, ge=0.0, le=60.0,
                                     description="Drop cuts within this many seconds of the prior one.")
    extract_thumbnails: bool = True
    thumb_width: int = Field(default=320, ge=120, le=1920)


class CollageRequest(BaseModel):
    video_paths: List[str] = Field(default_factory=list,
                                   description="Ordered absolute paths of source clips.")
    layout: str = Field(default="hstack_2")
    cell_width: int = Field(default=640, ge=120, le=3840)
    cell_height: int = Field(default=360, ge=120, le=2160)
    fps: int = Field(default=30, ge=1, le=120)
    background: str = Field(default="black")
    pip_position: str = Field(default="bottom-right")
    pip_scale: float = Field(default=0.28, ge=0.05, le=0.5)
    audio: str = Field(default="first")  # first|mix|drop
    crf: int = Field(default=20, ge=0, le=51)


class SceneRenderRequest(BaseModel):
    """Neural 3D Render: Blender scene -> SDXL+ControlNet refine -> mp4.

    ``scene_spec`` is the declarative JSON blob defined by
    ``blender_renderer.SceneSpec``. UI clients can also supply ``template``
    to start from a template factory and override only the fields they
    want via ``template_overrides``.
    """
    scene_spec: Optional[dict] = None
    template: Optional[str] = None
    template_overrides: dict = Field(default_factory=dict)
    prompt: str
    negative_prompt: str = Field(default="low quality, blurry, watermark, text")
    style_ref_path: Optional[str] = None     # reserved for IP-Adapter
    refine_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    seed: Optional[int] = 42
    steps: int = Field(default=25, ge=1, le=100)
    guidance_scale: float = Field(default=6.5, ge=0.0, le=20.0)
    cn_depth_scale: float = Field(default=0.7, ge=0.0, le=2.0)
    cn_canny_scale: float = Field(default=0.5, ge=0.0, le=2.0)
    temporal_mode: str = Field(default="per_frame")   # per_frame | animatediff
    chunk_size: int = Field(default=16, ge=1, le=32)
    chunk_overlap: int = Field(default=2, ge=0, le=8)


class StoryboardScene(BaseModel):
    """One shot in a multi-scene reel."""
    template: str
    template_overrides: dict = Field(default_factory=dict)
    prompt: str
    negative_prompt: Optional[str] = None


class StoryboardRequest(BaseModel):
    """Chain multiple neural-render scenes into one reel.

    Each ``StoryboardScene`` is rendered independently with the shared render
    settings below, then all clips are concatenated with ffmpeg.
    """
    scenes: List[StoryboardScene] = Field(default_factory=list)
    refine_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    seed: Optional[int] = 42
    steps: int = Field(default=25, ge=1, le=100)
    guidance_scale: float = Field(default=6.5, ge=0.0, le=20.0)
    cn_depth_scale: float = Field(default=0.7, ge=0.0, le=2.0)
    cn_canny_scale: float = Field(default=0.5, ge=0.0, le=2.0)
    temporal_mode: str = Field(default="per_frame")
    chunk_size: int = Field(default=16, ge=1, le=32)
    chunk_overlap: int = Field(default=2, ge=0, le=8)
    shared_negative_prompt: str = Field(default="low quality, blurry, watermark, text")


class SlideshowRequest(BaseModel):
    images: List[str] = Field(default_factory=list,
                               description="Ordered absolute paths of source images.")
    per_image_duration: float = Field(default=3.0, gt=0.0, le=60.0)
    durations: Optional[List[float]] = None
    width: int = Field(default=1920, ge=120, le=7680)
    height: int = Field(default=1080, ge=120, le=4320)
    fps: int = Field(default=30, ge=1, le=120)
    transition: str = Field(default="fade")  # or 'none' to disable
    transition_duration: float = Field(default=0.5, ge=0.0, le=10.0)
    # none | auto | zoom-in | zoom-out | pan-left | pan-right | pan-up | pan-down
    # | push-in-left | push-in-right. "auto" rotates per slide so adjacent
    # clips never share a move.
    kenburns: str = Field(default="none")
    # Per-image overrides (same codes as `kenburns`); None falls back to the
    # style default or the auto rotation. Mix and match for finer control.
    kenburns_per_image: Optional[List[str]] = None
    audio_path: Optional[str] = None
    audio_volume: float = Field(default=1.0, ge=0.0, le=2.0)


class ThumbnailRequest(BaseModel):
    video_path: str
    # Single mode uses `timestamp`; multiple uses `timestamps`; grid picks
    # evenly-spaced frames. Keeping the fields flat so old callers that only
    # pass video_path + timestamp (what EditPanel uses) still work unchanged.
    mode: str = Field(default="single")  # single | multiple | grid
    timestamp: float = Field(default=0.0, ge=0.0)
    timestamps: Optional[List[float]] = None
    cols: int = Field(default=3, ge=1, le=6)
    rows: int = Field(default=3, ge=1, le=6)
    width: int = Field(default=1280, ge=120, le=3840)
    overlay_path: Optional[str] = None
    overlay_position: str = Field(default="bottom-right")
    overlay_opacity: float = Field(default=1.0, ge=0.0, le=1.0)


# --- Timeline / NLE ------------------------------------------------------
# The timeline is a flat list of clips in playback order. Each clip carries
# an in/out point into its source file; renderer trims + concatenates them
# with the selected codec/quality preset. One video track for v1 - audio
# rides along with the source. Multi-track lives in a future revision.

class TimelineClip(BaseModel):
    video_path: str
    in_point: float = Field(default=0.0, ge=0.0)
    out_point: float = Field(default=0.0, gt=0.0)


class TimelineRenderRequest(BaseModel):
    clips: List[TimelineClip]
    fps: int = Field(default=30, ge=1, le=120)
    width: int = Field(default=1920, ge=64, le=7680)
    height: int = Field(default=1080, ge=64, le=4320)
    # Export presets - the pair (codec, quality) picks a specific
    # ffmpeg profile in _export_profile(). Presets are validated by the
    # runner so an unknown value fails fast, not at ffmpeg call time.
    codec: str = Field(default="h264")     # h264 | h265 | prores
    quality: str = Field(default="high")   # high | medium | low
    # Free-tier watermark. UI passes this from the license status; the
    # server also gate-checks against licensing.check_entitlement so a
    # tampered client can't lie its way out of it.
    apply_watermark: bool = True


# --- Image Studio request models ---

class ImageGenerateRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    size: str = "portrait_9x16"
    width: Optional[int] = None
    height: Optional[int] = None
    style: Optional[str] = "photorealistic"
    seed: Optional[int] = None
    steps: int = Field(default=30, ge=1, le=80)
    guidance: float = Field(default=7.5, ge=0.0, le=20.0)
    provider: str = "sdxl"   # sdxl | fooocus | nanobanana2
    model: Optional[str] = None
    enhance_prompt: bool = False  # If true, run prompt through LLM first


class ImageEditRequest(BaseModel):
    image_path: str
    prompt: str
    negative_prompt: str = ""
    strength: float = Field(default=0.75, ge=0.0, le=1.0)
    style: Optional[str] = None
    seed: Optional[int] = None
    steps: int = Field(default=30, ge=1, le=80)
    guidance: float = Field(default=7.5, ge=0.0, le=20.0)
    provider: str = "sdxl"
    # Edit dispatch: "auto" (heuristic), "instruct" (InstructPix2Pix - best for
    # 'raise her hand' / 'make it night'), or "redraw" (SDXL Img2Img).
    technique: str = "auto"
    # InstructPix2Pix only - text vs image preservation balance (1.0-2.0).
    image_guidance: float = Field(default=1.5, ge=1.0, le=3.0)


class ImageInpaintRequest(BaseModel):
    image_path: str
    mask_path: str
    prompt: str
    negative_prompt: str = ""
    style: Optional[str] = None
    seed: Optional[int] = None
    steps: int = Field(default=30, ge=1, le=80)
    guidance: float = Field(default=7.5, ge=0.0, le=20.0)
    invert_mask: bool = False


class ImageVariationRequest(BaseModel):
    image_path: str
    prompt: Optional[str] = None
    strength: float = Field(default=0.45, ge=0.05, le=0.95)
    style: Optional[str] = None
    seed: Optional[int] = None


class ImageUpscaleRequest(BaseModel):
    image_path: str
    scale: int = Field(default=2, ge=2, le=4)
    method: str = "lanczos"  # lanczos | realesrgan


class ImageBgRemoveRequest(BaseModel):
    image_path: str


class PromptEnhanceRequest(BaseModel):
    prompt: str
    style: Optional[str] = None
    mode: str = "expand"  # expand | shorten
    image_path: Optional[str] = None  # When set, BLIP captions it for context
    negative_prompt: Optional[str] = None  # User's existing negative to refine


class JobResponse(BaseModel):
    job_id: str
    status: str  # queued, running, completed, failed, cancelled
    progress: float = 0
    message: str = ""
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = 0
    elapsed: float = 0


# ---------------------------------------------------------------------------
# Helper: build VideoGenConfig from request parameters
# ---------------------------------------------------------------------------

def _build_config(
    engine: str,
    model: str,
    resolution: str,
    num_frames: int,
    num_inference_steps: int,
    guidance_scale: float,
    fps: int,
    seed: int | None,
):
    from videogen import VideoGenConfig

    config = VideoGenConfig(
        engine=engine,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        fps=fps,
        seed=seed,
    )

    # Engine-specific settings
    if engine == "wan":
        config.wan_model = model
        config.wan_resolution = resolution
    elif engine == "ltx":
        config.ltx_model = model
    elif engine == "cogvideox":
        config.model_variant = model
    elif engine == "hunyuan":
        config.hunyuan_model = model
        config.hunyuan_resolution = resolution

    return config


# ---------------------------------------------------------------------------
# Background workers
# ---------------------------------------------------------------------------

def _run_text2video(job_id: str, req: TextToVideoRequest):
    try:
        _update_job(job_id, status="running", message="Initializing video generator...")
        from videogen import VideoGenerator

        config = _build_config(
            engine=req.engine,
            model=req.model,
            resolution=req.resolution,
            num_frames=req.num_frames,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            fps=req.fps,
            seed=req.seed,
        )
        gen = VideoGenerator(config)

        def progress_cb(step, total, message):
            pct = (step / max(total, 1)) * 100
            _update_job(job_id, progress=round(pct, 1), message=message)

        output_path = gen.generate_text2video(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            progress_callback=progress_cb,
        )

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Video generation complete.",
            result={"video_path": output_path, "engine": req.engine},
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"Generation failed: {exc}",
        )


def _run_image2video(job_id: str, req: ImageToVideoRequest):
    try:
        _update_job(job_id, status="running", message="Initializing image-to-video...")
        from videogen import VideoGenerator

        if not os.path.isfile(req.image_path):
            raise FileNotFoundError(f"Image not found: {req.image_path}")

        config = _build_config(
            engine=req.engine,
            model=req.model,
            resolution=req.resolution,
            num_frames=req.num_frames,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            fps=req.fps,
            seed=req.seed,
        )
        gen = VideoGenerator(config)

        def progress_cb(step, total, message):
            pct = (step / max(total, 1)) * 100
            _update_job(job_id, progress=round(pct, 1), message=message)

        output_path = gen.generate_image2video(
            image_path=req.image_path,
            prompt=req.prompt,
            progress_callback=progress_cb,
        )

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Image-to-video complete.",
            result={"video_path": output_path, "engine": req.engine},
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"Image-to-video failed: {exc}",
        )


def _run_story(job_id: str, req: StoryRequest):
    try:
        _update_job(job_id, status="running", message="Starting story generation...")
        from videogen import VideoGenerator, VideoGenConfig, concatenate_videos
        from mpv2.classes.TtsFactory import get_tts_instance
        from reelforge import rf_clean_text_for_tts
        from mpv2.llm_provider import generate_text, select_backend, select_model
        import json
        import re

        # Step 1 -- Use user-provided scenes or generate via LLM
        # If frontend sent scenes (from the storyboard editor), use those directly
        _use_user_scenes = req.scenes and len(req.scenes) > 0

        if _use_user_scenes:
            _update_job(job_id, progress=10, message=f"Using {len(req.scenes)} user-defined scenes")
        else:
            _update_job(job_id, progress=5, message="Generating story script with AI...")

        # Beat-template guidance (empty string if no template picked).
        beat_hint = ""
        beat_stubs: list[dict] = []
        if getattr(req, "beat_template", ""):
            try:
                import story_beats
                beat_hint = story_beats.pacing_hint(req.beat_template)
                beat_stubs = story_beats.build_scene_stubs(
                    req.beat_template,
                    total_duration_s=float(getattr(req, "beat_total_duration_s", 30.0)),
                )
            except Exception as e:
                logger.warning(f"beat template resolve failed for {req.beat_template!r}: {e}")

        beat_block = ""
        if beat_stubs:
            beat_block = "\n\nBEAT STRUCTURE (follow this exactly, one beat per scene):\n"
            for i, b in enumerate(beat_stubs, 1):
                beat_block += (
                    f"  Scene {i} ({b['role']}, ~{b['duration']:.1f}s) - {b['title']}: {b['directive']}\n"
                )
            beat_block += (
                f"\n{beat_hint}\n"
                "Use the beat durations above as each scene's 'duration' value exactly.\n"
            )

        num_scenes_final = len(beat_stubs) if beat_stubs else req.num_scenes

        visual_identity = ""
        scene_list: list[dict] = []

        # Short-circuit: when the storyboard provides scenes, skip the LLM.
        # The StoryRequest contract says scenes replace generation entirely;
        # calling the LLM anyway and then overwriting is wasted work that also
        # hard-fails the job if no LLM backend is available.
        if _use_user_scenes:
            scene_list = [s.model_dump() for s in req.scenes]
            visual_identity = req.visual_anchor or ""
            _update_job(job_id, progress=15, message=f"Script ready: {len(scene_list)} user-defined scenes")

        prompt = f"""You are a professional cinematographer. Write a {num_scenes_final}-scene shot list for this film:

STORY: {req.concept}
GENRE: {req.genre} | MOOD: {req.mood}
{beat_block}
CRITICAL: Return a JSON object with TWO keys.

1. "visual_identity": Describe the MAIN SUBJECT in extreme detail so it looks IDENTICAL in every scene. Include: exact physical description (breed, color, size, distinguishing marks), exact clothing/accessories, exact setting details that repeat. This paragraph is appended to EVERY scene prompt.

2. "scenes": JSON array where each scene has:
- "title": 3-5 word title
- "visual": MUST start with the exact same subject description from visual_identity, then add: specific camera angle (close-up/medium/wide/tracking), specific continuous motion (what the subject is doing), specific lighting, specific background. Describe ONE continuous smooth action per scene.
- "narration": 2-3 sentence engaging voiceover that connects to previous scene
- "duration": 4-6 seconds

Return ONLY valid JSON (close all brackets):
{{
  "visual_identity": "...",
  "scenes": [
    {{"title": "...", "visual": "...", "narration": "...", "duration": 5}}
  ]
}}"""

        if not _use_user_scenes:
            try:
                from reelforge import load_config
                cfg = load_config()
                backend = cfg.get("llm_backend", "ollama")
                select_backend(backend)
                if backend == "ollama":
                    select_model(cfg.get("ollama_model") or "llama3.2:3b")
                else:
                    gguf = cfg.get("gguf_model", "")
                    if gguf:
                        select_model(gguf)
            except Exception:
                pass

            response = generate_text(prompt)
            response = response.replace("```json", "").replace("```", "").strip()

            # Parse response
            parsed = None
            try:
                parsed = json.loads(response)
            except json.JSONDecodeError:
                match = re.search(r'\{.*\}', response, re.DOTALL)
                if match:
                    try:
                        parsed = json.loads(match.group())
                    except json.JSONDecodeError:
                        pass

            if isinstance(parsed, dict):
                visual_identity = parsed.get("visual_identity", "")
                scene_list = parsed.get("scenes", [])
            elif isinstance(parsed, list):
                scene_list = parsed

            if not scene_list:
                # Try array with closing bracket
                match = re.search(r'\[.*\]', response, re.DOTALL)
                if match:
                    try:
                        scene_list = json.loads(match.group())
                    except json.JSONDecodeError:
                        pass

            if not scene_list:
                # Fix incomplete JSON (missing closing bracket)
                match = re.search(r'\[', response)
                if match:
                    arr_text = response[match.start():]
                    if not arr_text.rstrip().endswith(']'):
                        last_brace = arr_text.rfind('}')
                        if last_brace > 0:
                            arr_text = arr_text[:last_brace + 1] + ']'
                    try:
                        scene_list = json.loads(arr_text)
                    except json.JSONDecodeError:
                        pass

            if not scene_list:
                # Extract individual objects
                obj_matches = re.findall(r'\{[^{}]*\}', response)
                for obj_str in obj_matches:
                    try:
                        obj = json.loads(obj_str)
                        if "title" in obj or "visual" in obj:
                            scene_list.append(obj)
                    except json.JSONDecodeError:
                        pass

            # Normalize fields (visual might be array)
            for s in scene_list:
                if isinstance(s.get("visual"), list):
                    s["visual"] = ", ".join(str(v) for v in s["visual"])
                if isinstance(s.get("narration"), list):
                    s["narration"] = " ".join(str(n) for n in s["narration"])

            if not scene_list:
                _update_job(job_id, status="failed",
                    error="Script generation failed: LLM returned no usable scenes. Please provide scenes manually in the storyboard editor.",
                    message="Script generation failed - no scenes returned from LLM.")
                return

            scene_list = scene_list[: req.num_scenes]
            _update_job(job_id, progress=15, message=f"Script ready: {len(scene_list)} scenes")

        # Step 2 -- Generate narration audio per scene (if enabled)
        narration_paths = []
        narration_durations = []  # actual duration of each narration in seconds
        if req.enable_narration:
            _update_job(job_id, progress=18, message="Generating narration audio...")
            tts = get_tts_instance(req.engine if req.engine in ("piper", "kitten") else "piper")
            for idx, scene in enumerate(scene_list):
                narration_text = rf_clean_text_for_tts(scene.get("narration", ""))
                audio_path = os.path.join(OUTPUT_DIR, f"story_narration_{job_id}_{idx}.wav")
                tts.synthesize(narration_text, audio_path)
                narration_paths.append(audio_path)
                # Measure actual narration duration so video generation can
                # produce a clip long enough to cover the audio (no abrupt cutoff).
                try:
                    import soundfile as _sf
                    info = _sf.info(audio_path)
                    narration_durations.append(float(info.duration))
                except Exception:
                    narration_durations.append(0.0)
                pct = 18 + int((idx + 1) / len(scene_list) * 12)
                _update_job(job_id, progress=pct, message=f"Narration {idx + 1}/{len(scene_list)} done ({narration_durations[-1]:.1f}s)")

        # Step 3 -- Generate video for each scene
        # Free any SDXL/other pipelines from portrait generation to reclaim VRAM
        import gc
        import torch as _torch
        try:
            from reelforge import _sdxl_pipe
            import reelforge
            if reelforge._sdxl_pipe is not None:
                del reelforge._sdxl_pipe
                reelforge._sdxl_pipe = None
        except Exception:
            pass
        gc.collect()
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
        _update_job(job_id, progress=29, message="VRAM cleared for video generation...")

        # Use shared seed for visual consistency across scenes
        import random as _rng
        shared_seed = _rng.randint(0, 2**31)

        # Use request params or sensible defaults
        req_frames = getattr(req, "num_frames", 49) or 49
        req_fps = getattr(req, "fps", 16) or 16
        req_resolution = getattr(req, "resolution", "480p") or "480p"

        # Quality presets: control inference steps and guidance scale
        # Higher steps = more detail and coherence, higher guidance = stronger prompt adherence
        quality = getattr(req, "quality_preset", "standard") or "standard"
        QUALITY_PRESETS = {
            "draft":    {"steps": 25, "guidance": 5.5},
            "standard": {"steps": 40, "guidance": 6.5},
            "high":     {"steps": 50, "guidance": 7.5},
        }
        qp = QUALITY_PRESETS.get(quality, QUALITY_PRESETS["standard"])
        _update_job(job_id, progress=29, message=f"Quality: {quality} ({qp['steps']} steps, guidance {qp['guidance']})")

        video_paths = []

        # Strong negative prompt to reduce AI artifacts
        neg_prompt = (
            "low quality, blurry, distorted, disfigured, bad anatomy, worst quality, "
            "objects appearing from nowhere, teleporting, sudden scene change, "
            "inconsistent subject, morphing, glitch, watermark, text overlay, subtitle, "
            "extra limbs, missing limbs, floating objects, unnatural movement, "
            "deformed face, ugly, duplicate, morbid, mutilated, poorly drawn face, "
            "bad proportions, cloned face, gross proportions, "
            "malformed limbs, missing arms, missing legs, fused fingers, too many fingers, "
            "mutation, extra fingers, extra arms, extra legs, long neck, "
            "cross-eyed, out of frame, cut off, jpeg artifacts, pixelated, grainy, "
            "static image, frozen, no motion, still frame, slideshow"
        )

        # --- Character reference images (for prompt injection, not IP-Adapter) ---
        # Wan T2V does not support IP-Adapter. Character consistency comes from
        # strong prompt-based descriptions injected per scene (handled below).
        # No silent fallback chains - if something fails, it fails visibly.
        ip_adapter_strength = getattr(req, "ip_adapter_strength", 0.6)
        ip_adapter_enabled = getattr(req, "ip_adapter_enabled", True)

        # Build character appearance lookup from request characters
        # (name -> detailed appearance description for prompt injection)
        char_appearances = {}
        if hasattr(req, "scenes") and req.scenes:
            # Characters come from the storyboard's character list
            for sc in req.scenes:
                for cname in (sc.characters or []):
                    if cname not in char_appearances:
                        char_appearances[cname] = cname  # placeholder
        # Also check for characters defined via CharacterDef in script request
        for ch in getattr(req, "characters", []) or []:
            if hasattr(ch, "name") and hasattr(ch, "appearance"):
                char_appearances[ch.name] = ch.appearance or ch.name

        # Auto-pull appearance text from the saved character library for any
        # scene character that wasn't supplied explicitly. This closes the gap
        # where the frontend sends scene character NAMES but not their
        # appearance descriptions - the library has it from the portrait
        # generator, so faces stay consistent without re-typing.
        try:
            import character_library
            missing_names = [
                n for n, v in char_appearances.items() if not v or v == n
            ]
            if missing_names:
                found = character_library.lookup_appearances(missing_names)
                for n, appearance in found.items():
                    char_appearances[n] = appearance
        except Exception as e:
            logger.warning(f"Character library lookup failed: {e}")

        # Merge with visual_anchor which often contains character descriptions
        global_char_desc = visual_identity or ""

        for idx, scene in enumerate(scene_list):
            scene_prompt = scene.get("visual", req.concept)

            # --- Character injection: embed appearance descriptions directly in prompt ---
            scene_chars = scene.get("characters", [])
            char_injection = ""
            if scene_chars:
                # Inject specific character descriptions for this scene
                char_parts = []
                for cname in scene_chars:
                    appearance = char_appearances.get(cname, "")
                    if appearance and appearance != cname:
                        char_parts.append(f"{cname} ({appearance})")
                    else:
                        char_parts.append(cname)
                char_injection = "Characters: " + ", ".join(char_parts) + ". "
            elif global_char_desc:
                char_injection = f"{global_char_desc}. "

            # Also inject any user-provided visual anchor
            user_anchor = getattr(req, "visual_anchor", "")
            if user_anchor and user_anchor != global_char_desc:
                char_injection += f"{user_anchor}. "

            # Build final prompt: character desc FIRST (most important), then scene visual
            scene_prompt = f"{char_injection}{scene_prompt}"

            # Add quality boosters
            scene_prompt = (
                f"{scene_prompt}, smooth continuous motion, cinematic quality, "
                f"consistent character appearance throughout, same person same face same outfit, "
                f"photorealistic, professional cinematography, sharp focus"
            )

            pct_base = 30 + int(idx / len(scene_list) * 55)
            char_info = f" [{len(scene_chars)} character(s)]" if scene_chars else ""
            _update_job(
                job_id,
                progress=pct_base,
                message=f"Generating scene {idx + 1}/{len(scene_list)}: {scene.get('title', '')}{char_info}",
            )

            scene_dur = scene.get("duration", 5)
            if not isinstance(scene_dur, (int, float)):
                scene_dur = 5
            scene_dur = max(3, min(30, float(scene_dur)))
            # Stretch to cover the actual narration so audio isn't truncated.
            # +0.4s for inter-scene silence padding the assembler adds later.
            if idx < len(narration_durations) and narration_durations[idx] > 0:
                scene_dur = max(scene_dur, narration_durations[idx] + 0.4)

            scene_clips = []

            # --- SDXL → Wan VACE pipeline ---
            # Step 1: SDXL generates scene IMAGE with characters baked in
            # Step 2: VACE animates it (first frame preserved, rest generated)
            # Characters WILL appear because they're in the source image.
            from scene_generator import generate_scene_video as _gen_scene

            _update_job(
                job_id, progress=pct_base + 1,
                message=f"Scene {idx+1}: SDXL image → VACE animation ({scene_dur:.0f}s)...",
            )

            vp = _gen_scene(
                prompt=scene_prompt,
                negative_prompt=neg_prompt,
                target_duration=scene_dur,
                fps=req_fps,
                num_inference_steps=qp["steps"],
                guidance_scale=qp["guidance"],
                seed=shared_seed + idx,
                preferred_engine=getattr(req, "video_engine", "auto") or "auto",
                format_id=getattr(req, "format_id", "") or None,
                progress_callback=lambda s, t, m: _update_job(
                    job_id,
                    progress=pct_base + int((s / t) * (55 / len(scene_list))),
                    message=f"Scene {idx+1}/{len(scene_list)}: {m}",
                ),
            )
            scene_clips.append(vp)

            video_paths.append(scene_clips)

        # Step 4 -- Assemble video: concatenate clips per scene, then build
        # a single audio track with proper timing (numpy-based, no moviepy audio bugs)
        from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_videoclips
        import numpy as np
        import soundfile as sf

        _update_job(job_id, progress=86, message="Assembling scenes...")

        # 4a: Build silent video for each scene (clips merged, trimmed to duration)
        final_scene_paths = []
        scene_durations = []  # actual duration of each scene video

        for idx, scene_clips in enumerate(video_paths):
            scene = scene_list[idx] if idx < len(scene_list) else {}
            target_dur = scene.get("duration", 5)
            if not isinstance(target_dur, (int, float)):
                target_dur = 5
            target_dur = max(3, min(30, float(target_dur)))

            try:
                clips = [VideoFileClip(cp) for cp in scene_clips]
                # Always strip audio from video clips - we build audio separately
                silent_clips = [c.without_audio() for c in clips]
                if len(silent_clips) > 1:
                    combined = concatenate_videoclips(silent_clips, method="compose")
                else:
                    combined = silent_clips[0]

                # Trim to exact target duration
                if combined.duration > target_dur:
                    combined = combined.subclip(0, target_dur)

                scene_out = os.path.join(OUTPUT_DIR, f"story_scene_{job_id}_{idx}.mp4")
                combined.write_videofile(
                    scene_out, fps=req_fps, codec="libx264",
                    audio=False,  # No audio in scene clips
                    logger=None,
                )
                scene_durations.append(combined.duration)
                final_scene_paths.append(scene_out)

                for c in clips:
                    c.close()
                combined.close()
            except Exception as asm_err:
                _update_job(job_id, progress=86,
                    message=f"WARNING: Scene {idx+1} assembly failed ({asm_err}). Using raw clip.")
                if scene_clips:
                    final_scene_paths.append(scene_clips[0])
                    scene_durations.append(target_dur)

            pct = 86 + int((idx + 1) / len(video_paths) * 4)
            _update_job(job_id, progress=pct, message=f"Scene {idx+1} video assembled ({target_dur:.0f}s)")

        # 4a2: Optional lip sync (LatentSync 1.6) - apply per scene using its narration audio
        if getattr(req, "enable_lip_sync", False) and narration_paths:
            try:
                import lipsync as _lipsync
                if not _lipsync.available():
                    _update_job(
                        job_id, progress=89,
                        message=f"WARNING: Lip sync requested but not available. {_lipsync.install_hint()}",
                    )
                else:
                    _update_job(job_id, progress=89, message="Applying LatentSync 1.6 lip sync...")
                    # Free VRAM before loading LatentSync UNet
                    try:
                        import scene_generator as _sg
                        _sg._unload_i2v()
                    except Exception:
                        pass
                    synced_paths = _lipsync.lip_sync_scene_clips(
                        final_scene_paths,
                        narration_paths,
                        progress_callback=lambda i, n, m: _update_job(
                            job_id, progress=89 + int((i / max(n, 1)) * 1),
                            message=f"Lip sync {i+1}/{n}: {m}",
                        ),
                    )
                    final_scene_paths = synced_paths
            except Exception as lipsync_err:
                _update_job(
                    job_id, progress=89,
                    message=f"WARNING: Lip sync failed - {lipsync_err}. Continuing with original video.",
                )

        # 4b: Concatenate all scene videos into one silent video
        _update_job(job_id, progress=90, message="Merging scenes into final video...")
        final_video = concatenate_videos(final_scene_paths, fps=req_fps)

        # 4c: Build a single audio track with proper per-scene timing and gaps
        # This avoids moviepy's audio concatenation bugs (overlap, drift, repetition)
        if narration_paths:
            _update_job(job_id, progress=91, message="Building synchronized audio track...")
            INTER_SCENE_SILENCE = 0.4  # seconds of silence between scenes
            TTS_SAMPLE_RATE = 22050  # Piper TTS output rate

            # Detect sample rate from first valid narration file
            for np_path in narration_paths:
                if np_path and os.path.exists(np_path) and os.path.getsize(np_path) > 100:
                    try:
                        _, sr = sf.read(np_path, frames=1)
                        TTS_SAMPLE_RATE = sr
                    except Exception:
                        pass
                    break

            audio_segments = []
            for idx, (narr_path, scene_dur) in enumerate(zip(narration_paths, scene_durations)):
                scene_samples = int(scene_dur * TTS_SAMPLE_RATE)

                if narr_path and os.path.exists(narr_path) and os.path.getsize(narr_path) > 100:
                    try:
                        narr_audio, sr = sf.read(narr_path)
                        # Convert stereo to mono if needed
                        if len(narr_audio.shape) > 1:
                            narr_audio = np.mean(narr_audio, axis=1)
                        # Resample if needed
                        if sr != TTS_SAMPLE_RATE:
                            from scipy import signal as sp_signal
                            narr_audio = sp_signal.resample(
                                narr_audio, int(len(narr_audio) * TTS_SAMPLE_RATE / sr)
                            )

                        if len(narr_audio) > scene_samples:
                            # Narration longer than scene: trim with fade-out
                            narr_audio = narr_audio[:scene_samples]
                            fade_samples = min(int(0.3 * TTS_SAMPLE_RATE), len(narr_audio))
                            narr_audio[-fade_samples:] *= np.linspace(1, 0, fade_samples)
                        elif len(narr_audio) < scene_samples:
                            # Narration shorter: pad with silence to fill scene duration
                            padding = np.zeros(scene_samples - len(narr_audio), dtype=np.float32)
                            narr_audio = np.concatenate([narr_audio, padding])

                        audio_segments.append(narr_audio.astype(np.float32))
                    except Exception as narr_err:
                        _update_job(job_id, progress=91,
                            message=f"WARNING: Scene {idx+1} narration failed to load ({narr_err}). Using silence.")
                        audio_segments.append(np.zeros(scene_samples, dtype=np.float32))
                else:
                    # No narration for this scene, fill with silence
                    audio_segments.append(np.zeros(scene_samples, dtype=np.float32))

                # Add inter-scene silence gap (except after last scene)
                if idx < len(scene_durations) - 1:
                    gap = np.zeros(int(INTER_SCENE_SILENCE * TTS_SAMPLE_RATE), dtype=np.float32)
                    audio_segments.append(gap)

            # Combine all audio segments
            combined_audio = np.concatenate(audio_segments)

            # Normalize to prevent clipping
            peak = np.max(np.abs(combined_audio))
            if peak > 0.95:
                combined_audio = combined_audio * 0.92 / peak

            # Write combined audio
            combined_audio_path = os.path.join(OUTPUT_DIR, f"story_audio_{job_id}.wav")
            sf.write(combined_audio_path, combined_audio, TTS_SAMPLE_RATE)

            # Merge audio onto the silent video using ffmpeg (most reliable)
            final_with_audio = os.path.join(OUTPUT_DIR, f"story_final_{job_id}.mp4")
            try:
                import subprocess
                # Get video duration
                vid_clip = VideoFileClip(final_video)
                vid_duration = vid_clip.duration
                vid_clip.close()

                subprocess.run([
                    "ffmpeg", "-y",
                    "-i", final_video,
                    "-i", combined_audio_path,
                    "-c:v", "copy",  # Don't re-encode video
                    "-c:a", "aac", "-b:a", "192k",
                    "-t", str(vid_duration),  # Match video duration exactly
                    "-shortest",
                    final_with_audio,
                ], capture_output=True, check=True, timeout=120)
                final_video = final_with_audio
            except Exception as e:
                _update_job(
                    job_id, progress=92,
                    message=f"WARNING: Audio merge failed ({e}). Video will have no audio.",
                )

        # Step 6 -- Post-processing: upscale and frame interpolation
        enable_upscale = getattr(req, "enable_upscale", False)
        enable_interp = getattr(req, "enable_interpolation", False)

        if enable_upscale:
            _update_job(job_id, progress=93, message="Upscaling video with Real-ESRGAN (2x)...")
            try:
                from upscaler import upscale_video, check_upscaler_available
                available, backends = check_upscaler_available()
                method = "realesrgan" if "realesrgan" in backends else "lanczos"
                upscaled_path = upscale_video(
                    final_video, scale=2, method=method,
                    progress_callback=lambda cur, tot, msg: _update_job(
                        job_id, progress=93 + int((cur / max(tot, 1)) * 3),
                        message=f"Upscaling: {msg}",
                    ),
                )
                if upscaled_path and os.path.exists(upscaled_path):
                    final_video = upscaled_path
                    _update_job(job_id, progress=96, message=f"Upscaled with {method}")
            except Exception as e:
                _update_job(job_id, status="failed", error=f"Upscale failed: {e}",
                    message=f"Upscale failed: {e}. Install Real-ESRGAN or disable upscaling.")
                return

        if enable_interp:
            mult = int(getattr(req, "interpolation_multiplier", 2) or 2)
            _update_job(job_id, progress=97,
                        message=f"Interpolating frames (RIFE {mult}x)...")
            from filmmaker.rife import interpolate_video
            interp_out = os.path.join(OUTPUT_DIR, f"story_smooth_{job_id}.mp4")

            def _rife_progress(cur: int, tot: int, msg: str) -> None:
                _update_job(
                    job_id,
                    progress=97 + int((cur / max(tot, 1)) * 2),
                    message=f"RIFE: {msg}",
                )

            result = interpolate_video(
                final_video, interp_out,
                multiplier=mult,
                progress_callback=_rife_progress,
            )
            if result.get("ok"):
                final_video = result["output_path"]
                _update_job(
                    job_id, progress=99,
                    message=(f"Frame interpolation done "
                             f"({result.get('fps_in') or req_fps:.0f}"
                             f"→{result.get('fps_out') or req_fps*mult:.0f} fps)"),
                )
            elif "install_hint" in result:
                # RIFE not installed on this machine: don't fail the whole
                # story job over an optional smoothness pass.
                _update_job(job_id, progress=99,
                            message=(f"RIFE skipped: {result['error']}. "
                                     f"{result['install_hint']}"))
                enable_interp = False  # keep the summary line honest
            else:
                _update_job(job_id, status="failed",
                            error=f"Frame interpolation failed: {result.get('error')}",
                            message=f"RIFE interpolation failed: {result.get('error')}")
                return

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Story generation complete! Quality: {quality}"
            + (" + upscaled" if enable_upscale else "")
            + (" + smoothed" if enable_interp else ""),
            result={
                "video_path": final_video,
                "scene_videos": video_paths,
                "narration_audio": narration_paths,
                "scenes": scene_list,
                "visual_identity": visual_identity,
                "quality_preset": quality,
            },
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"Story generation failed: {exc}",
        )


def _run_sfx(job_id: str, req: SFXRequest):
    try:
        label = req.sfx_type or req.prompt or "sound effect"
        _update_job(job_id, status="running", message=f"Generating {label} ({req.duration}s)...")
        from audio_studio import generate_sfx

        output_path = os.path.join(OUTPUT_DIR, f"sfx_{job_id}.wav")
        info = generate_sfx(
            sfx_type=req.sfx_type,
            prompt=req.prompt,
            duration=req.duration,
            output_path=output_path,
        )
        if not info or not os.path.isfile(info["path"]):
            raise RuntimeError("SFX generator returned no file")

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"{info['sfx_type']} ready ({info['method']}, {info['channels']}ch @ {info['sample_rate']}Hz)",
            result={"audio_path": info["path"], **info},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"SFX failed: {exc}")


def _run_tts(job_id: str, req: TTSRequest):
    try:
        _update_job(job_id, status="running", message="Initializing TTS engine...")
        from mpv2.classes.TtsFactory import get_tts_instance
        from reelforge import rf_clean_text_for_tts
        from audio_studio import TTS_PERSONAS, apply_audio_effects

        # Persona is a label only at this stage. The frontend snaps the
        # controls when a persona is picked, so by the time we get the
        # request the values on the sliders ARE what should run. No
        # silent overrides on the server.
        persona = TTS_PERSONAS.get(req.persona) if req.persona else None
        voice = req.voice or "Amy"
        speed = req.speed
        pitch = req.pitch
        volume = req.volume

        tts = get_tts_instance(req.engine)
        if req.engine == "piper" and voice:
            from mpv2.classes.PiperTts import PiperTTS
            tts = PiperTTS(voice_name=voice)

        clean_text = rf_clean_text_for_tts(req.text)
        raw_path = os.path.join(OUTPUT_DIR, f"tts_{job_id}_raw.wav")

        _update_job(job_id, progress=30, message=f"Synthesizing with {voice}...")
        tts.synthesize(clean_text, raw_path)

        # Post-process if any effect is non-identity OR the user wants mp3.
        needs_proc = (
            abs(speed - 1.0) > 0.005
            or abs(pitch) > 0.05
            or abs(volume - 1.0) > 0.005
            or req.output_format == "mp3"
        )
        if needs_proc:
            _update_job(job_id, progress=70, message="Applying voice effects...")
            ext = "mp3" if req.output_format == "mp3" else "wav"
            output_path = os.path.join(OUTPUT_DIR, f"tts_{job_id}.{ext}")
            apply_audio_effects(
                raw_path, output_path,
                speed=speed, pitch_semitones=pitch, volume=volume,
                output_format=ext,
            )
            try:
                if os.path.abspath(raw_path) != os.path.abspath(output_path):
                    os.remove(raw_path)
            except OSError:
                pass
        else:
            output_path = raw_path

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"TTS ready ({voice}, persona={req.persona or 'none'}).",
            result={
                "audio_path": output_path,
                "voice": voice,
                "engine": req.engine,
                "persona": req.persona or None,
                "persona_label": persona["label"] if persona else None,
                "speed": speed,
                "pitch": pitch,
                "volume": volume,
                "output_format": "mp3" if req.output_format == "mp3" else "wav",
            },
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"TTS failed: {exc}",
        )


def _run_trim(job_id: str, req: TrimRequest):
    try:
        _update_job(job_id, status="running", message="Trimming video...")

        if not os.path.isfile(req.video_path):
            raise FileNotFoundError(f"Video not found: {req.video_path}")
        if req.end_time <= req.start_time:
            raise ValueError("end_time must be greater than start_time")

        from moviepy.editor import VideoFileClip

        clip = VideoFileClip(req.video_path)
        if req.end_time > clip.duration:
            clip.close()
            raise ValueError(
                f"end_time ({req.end_time}s) exceeds video duration ({clip.duration:.2f}s)"
            )

        _update_job(job_id, progress=30, message="Cutting clip...")
        trimmed = clip.subclip(req.start_time, req.end_time)

        output_path = os.path.join(OUTPUT_DIR, f"trimmed_{job_id}.mp4")
        trimmed.write_videofile(
            output_path,
            codec="libx264",
            audio_codec="aac" if trimmed.audio else None,
            logger=None,
        )
        trimmed.close()
        clip.close()

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Trim complete.",
            result={
                "video_path": output_path,
                "start_time": req.start_time,
                "end_time": req.end_time,
            },
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"Trim failed: {exc}",
        )


def _run_merge(job_id: str, req: MergeRequest):
    try:
        _update_job(job_id, status="running", message="Merging videos...")

        if len(req.video_paths) < 2:
            raise ValueError("At least 2 video paths are required for merging")
        for p in req.video_paths:
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Video not found: {p}")

        from moviepy.editor import VideoFileClip, concatenate_videoclips

        clips = [VideoFileClip(p) for p in req.video_paths]
        _update_job(job_id, progress=30, message=f"Loaded {len(clips)} clips, concatenating...")

        if req.transition == "crossfade" and req.transition_duration > 0:
            # Apply crossfade padding between clips
            padded = []
            for i, clip in enumerate(clips):
                if i > 0:
                    padded.append(
                        clip.crossfadein(req.transition_duration)
                    )
                else:
                    padded.append(clip)
            final = concatenate_videoclips(padded, method="compose", padding=-req.transition_duration)
        else:
            final = concatenate_videoclips(clips, method="compose")

        output_path = os.path.join(OUTPUT_DIR, f"merged_{job_id}.mp4")
        final.write_videofile(
            output_path,
            codec="libx264",
            audio_codec="aac" if final.audio else None,
            logger=None,
        )
        final.close()
        for c in clips:
            c.close()

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Merge complete.",
            result={
                "video_path": output_path,
                "input_count": len(req.video_paths),
                "transition": req.transition,
            },
        )
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"Merge failed: {exc}",
        )


def _run_upscale_lanczos(job_id: str, req: UpscaleRequest,
                          output_path: str, *, scale: int) -> None:
    """Fast fallback: moviepy's lanczos resize. Not AI super-resolution,
    but it works everywhere and keeps the Fast 2x preset meaningful."""
    from moviepy.editor import VideoFileClip

    clip = VideoFileClip(req.video_path)
    new_width = int(clip.w * scale)
    new_height = int(clip.h * scale)
    _update_job(
        job_id,
        progress=20,
        message=f"Lanczos resize {clip.w}x{clip.h} -> {new_width}x{new_height}...",
    )
    resized = clip.resize((new_width, new_height))
    resized.write_videofile(
        output_path,
        codec="libx264",
        audio_codec="aac" if resized.audio else None,
        bitrate="8000k",
        logger=None,
    )
    resized.close()
    clip.close()
    _update_job(
        job_id,
        status="completed",
        progress=100,
        message="Upscale complete (lanczos).",
        result={
            "video_path": output_path,
            "backend": "lanczos",
            "scale": scale,
            "new_resolution": f"{new_width}x{new_height}",
        },
    )


def _run_upscale(job_id: str, req: UpscaleRequest):
    try:
        _update_job(job_id, status="running", message="Starting upscale...")

        if not os.path.isfile(req.video_path):
            raise FileNotFoundError(f"Video not found: {req.video_path}")

        preset_backend, preset_scale = _UPSCALE_PRESET_BACKENDS.get(
            req.preset, ("lanczos", req.scale)
        )
        backend = (req.backend or "auto").lower()
        if backend == "auto":
            backend = preset_backend
        # Preset's scale wins when the request still has the default of 2
        # (the panel's Ultra 4x and SeedVR2 4K presets should imply 4).
        scale = req.scale if req.scale != 2 else preset_scale
        output_path = os.path.join(OUTPUT_DIR, f"upscaled_{job_id}.mp4")

        if backend == "lanczos":
            _run_upscale_lanczos(job_id, req, output_path, scale=scale)
            return

        if backend == "realesrgan":
            _update_job(
                job_id,
                progress=10,
                message=f"Real-ESRGAN x{scale}: loading weights...",
            )
            from filmmaker.agents import upscale_file_realesrgan
            result = upscale_file_realesrgan(req.video_path, output_path, scale=scale)
            if not result.get("ok"):
                raise RuntimeError(result.get("error") or "Real-ESRGAN failed")
            _update_job(
                job_id,
                status="completed",
                progress=100,
                message=f"Real-ESRGAN x{result['scale']} complete.",
                result={
                    "video_path": output_path,
                    "backend": result["backend"],
                    "scale": result["scale"],
                },
            )
            return

        if backend == "seedvr2":
            _update_job(
                job_id,
                progress=10,
                message="SeedVR2: running local engine...",
            )
            from filmmaker.agents import upscale_file_seedvr2
            result = upscale_file_seedvr2(req.video_path, output_path)
            if not result.get("ok"):
                # Prefer the install hint so the user sees the fix, not just
                # a bare 'SeedVR2 not installed' error.
                raise RuntimeError(
                    result.get("install_hint")
                    or result.get("error")
                    or "SeedVR2 failed"
                )
            _update_job(
                job_id,
                status="completed",
                progress=100,
                message="SeedVR2 complete.",
                result={
                    "video_path": output_path,
                    "backend": "seedvr2",
                    "variant": result.get("variant", "3b"),
                },
            )
            return

        raise ValueError(f"Unknown upscale backend: {backend}")
    except Exception as exc:
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"Upscale failed: {exc}",
        )


def _export_profile(codec: str, quality: str) -> Dict[str, str]:
    """Map a (codec, quality) pair to the ffmpeg args the renderer applies.

    Encoders and CRFs picked to hit the intuition users have for the
    labels - 'high' should look near-lossless to eyeballs, 'low' should
    be small enough to email - without ballooning the option matrix."""
    codec = (codec or "h264").lower()
    quality = (quality or "high").lower()
    if codec not in {"h264", "h265", "prores"}:
        raise ValueError(f"Unsupported codec: {codec!r}")
    if quality not in {"high", "medium", "low"}:
        raise ValueError(f"Unsupported quality: {quality!r}")
    if codec == "prores":
        # ProRes has its own profile ladder; ignore CRF-style quality.
        profile = {"high": "3", "medium": "2", "low": "1"}[quality]  # 3=HQ, 2=422, 1=LT
        return {
            "vcodec": "prores_ks",
            "extra": f"-profile:v {profile} -pix_fmt yuv422p10le",
            "ext": "mov",
        }
    if codec == "h265":
        crf = {"high": "20", "medium": "24", "low": "28"}[quality]
        return {
            "vcodec": "libx265",
            "extra": f"-crf {crf} -preset medium -pix_fmt yuv420p",
            "ext": "mp4",
        }
    # h264 default
    crf = {"high": "18", "medium": "22", "low": "26"}[quality]
    return {
        "vcodec": "libx264",
        "extra": f"-crf {crf} -preset medium -pix_fmt yuv420p",
        "ext": "mp4",
    }


def _run_timeline_render(job_id: str, req: "TimelineRenderRequest") -> None:
    """Render a flat clip-list timeline. For each clip we trim source
    to [in_point, out_point], scale/pad to the export canvas, then
    concatenate. Watermark is a bottom-right text overlay applied
    when the license requires it (free tier).

    Progress is coarse - 10% per stage - because moviepy's own callbacks
    are inconsistent across codecs; the user gets a running message
    instead."""
    try:
        from filmmaker import licensing
        from moviepy.editor import (
            VideoFileClip, concatenate_videoclips, TextClip, CompositeVideoClip,
        )

        _update_job(job_id, status="running", progress=5,
                    message="Preparing timeline clips…")

        if not req.clips:
            raise ValueError("Timeline is empty - add at least one clip.")

        # Server-side license gate. The client passes apply_watermark, but
        # we cross-check: only Pro/Studio (or an explicit watermark_removal
        # feature) can turn the watermark off.
        entitlement = licensing.check_entitlement()
        allow_no_watermark = (
            entitlement.valid
            and (entitlement.tier in {"pro", "studio"}
                 or entitlement.has("watermark_removal"))
        )
        watermark_on = req.apply_watermark or not allow_no_watermark
        profile = _export_profile(req.codec, req.quality)

        source_clips = []
        segments = []
        try:
            for i, spec in enumerate(req.clips):
                if not os.path.isfile(spec.video_path):
                    raise FileNotFoundError(f"Clip not found: {spec.video_path}")
                src = VideoFileClip(spec.video_path)
                source_clips.append(src)
                end = spec.out_point or src.duration
                start = max(0.0, spec.in_point)
                if end <= start:
                    raise ValueError(
                        f"Clip {i}: out_point ({end}) must exceed in_point ({start})."
                    )
                end = min(end, src.duration)
                seg = src.subclip(start, end)
                # Resize to fit canvas; letterbox by centering on a
                # black background. Keeps aspect and avoids stretch.
                seg = seg.resize(height=req.height) if seg.h != req.height else seg
                if seg.w > req.width:
                    seg = seg.resize(width=req.width)
                segments.append(seg)
                _update_job(job_id, progress=5 + int(30 * (i + 1) / len(req.clips)),
                            message=f"Loaded clip {i + 1}/{len(req.clips)}")

            _update_job(job_id, progress=40, message="Concatenating…")
            final = concatenate_videoclips(segments, method="compose")
            final = final.set_fps(req.fps)

            if watermark_on:
                _update_job(job_id, progress=55, message="Applying watermark…")
                try:
                    wm = (TextClip("StudioLite", fontsize=28, color="white",
                                   stroke_color="black", stroke_width=1)
                          .set_duration(final.duration)
                          .margin(right=16, bottom=16, opacity=0)
                          .set_pos(("right", "bottom"))
                          .set_opacity(0.7))
                    final = CompositeVideoClip([final, wm])
                except Exception as wm_exc:  # noqa: BLE001
                    # TextClip needs ImageMagick - if it's missing we
                    # still deliver the render (no silent 'watermark
                    # skipped' would be worse than a warning).
                    logger.warning("Watermark skipped: %s", wm_exc)

            output = os.path.join(
                OUTPUT_DIR, f"timeline_{job_id}.{profile['ext']}"
            )
            _update_job(job_id, progress=65,
                        message=f"Encoding ({req.codec}/{req.quality})…")
            ffmpeg_params = profile["extra"].split()
            final.write_videofile(
                output,
                codec=profile["vcodec"],
                audio_codec="aac" if final.audio else None,
                fps=req.fps,
                ffmpeg_params=ffmpeg_params,
                logger=None,
            )
        finally:
            for c in source_clips:
                try:
                    c.close()
                except Exception:  # noqa: BLE001
                    pass

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Timeline export complete.",
            result={
                "video_path": output,
                "codec": req.codec,
                "quality": req.quality,
                "clip_count": len(req.clips),
                "watermark_applied": bool(watermark_on),
                "tier": entitlement.tier,
            },
        )
    except Exception as exc:  # noqa: BLE001
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"Timeline render failed: {exc}",
        )


def _run_ffmpeg(cmd: list[str]) -> None:
    import subprocess

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "unknown ffmpeg error").strip()
        raise RuntimeError(detail.splitlines()[-1] if detail else "unknown ffmpeg error")


def _require_video_path(video_path: str) -> None:
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")


def _probe_has_audio(path: str) -> bool:
    import subprocess

    proc = subprocess.run([
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        path,
    ], capture_output=True, text=True)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _atempo_chain(speed: float) -> str:
    parts = []
    remaining = speed
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.4f}")
    return ",".join(parts)


def _run_extract_audio(job_id: str, req: ExtractAudioRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Extracting audio...")
        _require_video_path(req.video_path)
        fmt = req.format.lower().strip()
        if fmt not in {"wav", "mp3"}:
            raise ValueError("format must be wav or mp3")

        output_path = os.path.join(OUTPUT_DIR, f"audio_{job_id}.{fmt}")
        cmd = ["ffmpeg", "-y", "-i", req.video_path, "-vn"]
        if fmt == "mp3":
            cmd += ["-codec:a", "libmp3lame", "-q:a", "2"]
        else:
            cmd += ["-acodec", "pcm_s16le"]
        cmd.append(output_path)
        _run_ffmpeg(cmd)

        if not os.path.exists(output_path) or os.path.getsize(output_path) <= 100:
            raise RuntimeError("No audio track was extracted from this video")
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Audio extracted.",
            result={"audio_path": output_path, "format": fmt},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Audio extraction failed: {exc}")


def _run_caption(job_id: str, req: "CaptionRequest"):
    """Burn captions into req.video_path. Transcribes with
    faster-whisper if no SRT was supplied."""
    try:
        _update_job(job_id, status="running", progress=5,
                     message="Preparing captions...")
        _require_video_path(req.video_path)

        from captions import (
            CaptionStyle,
            burn_captions_into_video,
            write_srt_file,
        )

        pos_map = {"top": 8, "middle": 5, "bottom": 2}
        style = CaptionStyle(
            font_name=req.font_name,
            font_size=req.font_size,
            primary_color=req.font_color,
            outline_color=req.outline_color,
            outline_width=req.outline_width,
            bold=req.bold,
            italic=req.italic,
            alignment=pos_map.get(req.position.lower(), 2),
            margin_v=req.margin_v,
        )

        srt_path = req.srt_path
        segments: Optional[list] = None
        if not srt_path:
            _update_job(job_id, progress=15,
                         message="Transcribing with faster-whisper...")
            from transcriber import Transcriber, TranscriptionConfig
            cfg = TranscriptionConfig(language=req.language)
            transcriber = Transcriber(cfg)
            result = transcriber.transcribe(
                req.video_path,
                progress_callback=lambda m: _update_job(
                    job_id, message=f"Whisper: {m}"
                ),
            )
            if not result.get("success"):
                raise RuntimeError(
                    f"transcription failed: {result.get('error') or 'unknown'}"
                )
            segments = result.get("segments") or []
            if not segments:
                raise RuntimeError("no speech found in audio track")
            # Persist the SRT next to the output so the user can grab it.
            srt_path = os.path.join(OUTPUT_DIR, f"captions_{job_id}.srt")
            write_srt_file(segments, srt_path)
        elif not os.path.isfile(srt_path):
            raise FileNotFoundError(f"SRT not found: {srt_path}")

        _update_job(job_id, progress=60,
                     message="Burning captions with ffmpeg...")
        output_path = os.path.join(OUTPUT_DIR, f"captioned_{job_id}.mp4")
        result = burn_captions_into_video(
            req.video_path, output_path,
            srt_path=srt_path,
            style=style,
        )
        if not result.get("ok"):
            hint = result.get("install_hint")
            msg = result.get("error") or "caption burn failed"
            raise RuntimeError(f"{msg}{(' - ' + hint) if hint else ''}")

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Captions burned in.",
            result={
                "video_path": output_path,
                "srt_path": result["srt_path"],
                "backend": result["backend"],
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc),
                     message=f"Caption burn failed: {exc}")


def _run_remove_audio(job_id: str, req: VideoPathRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Removing audio...")
        _require_video_path(req.video_path)
        output_path = os.path.join(OUTPUT_DIR, f"muted_{job_id}.mp4")
        _run_ffmpeg(["ffmpeg", "-y", "-i", req.video_path, "-c:v", "copy", "-an", output_path])
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Audio removed.",
            result={"video_path": output_path},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Remove audio failed: {exc}")


def _run_compress(job_id: str, req: CompressRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Compressing video...")
        _require_video_path(req.video_path)
        crf_by_preset = {"high": "23", "medium": "28", "low": "32"}
        preset = req.preset.lower().strip()
        if preset not in crf_by_preset:
            raise ValueError("preset must be high, medium, or low")

        output_path = os.path.join(OUTPUT_DIR, f"compressed_{job_id}.mp4")
        _run_ffmpeg([
            "ffmpeg", "-y", "-i", req.video_path,
            "-c:v", "libx264", "-preset", "medium", "-crf", crf_by_preset[preset],
            "-c:a", "aac", "-b:a", "128k",
            output_path,
        ])
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Compression complete.",
            result={"video_path": output_path, "preset": preset},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Compression failed: {exc}")


def _run_rotate_flip(job_id: str, req: RotateFlipRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Transforming video...")
        _require_video_path(req.video_path)
        if req.rotate not in {0, 90, 180, 270}:
            raise ValueError("rotate must be one of 0, 90, 180, 270")
        flip = req.flip.lower().strip()
        if flip not in {"none", "horizontal", "vertical"}:
            raise ValueError("flip must be none, horizontal, or vertical")

        filters = []
        if req.rotate == 90:
            filters.append("transpose=1")
        elif req.rotate == 180:
            filters.append("transpose=1,transpose=1")
        elif req.rotate == 270:
            filters.append("transpose=2")
        if flip == "horizontal":
            filters.append("hflip")
        elif flip == "vertical":
            filters.append("vflip")

        output_path = os.path.join(OUTPUT_DIR, f"transformed_{job_id}.mp4")
        cmd = ["ffmpeg", "-y", "-i", req.video_path]
        if filters:
            cmd += ["-vf", ",".join(filters), "-c:v", "libx264", "-preset", "fast", "-crf", "18"]
        else:
            cmd += ["-c:v", "copy"]
        cmd += ["-c:a", "copy", output_path]
        _run_ffmpeg(cmd)
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Transform complete.",
            result={"video_path": output_path, "rotate": req.rotate, "flip": flip},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Transform failed: {exc}")


def _run_reverse(job_id: str, req: ReverseRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Reversing video...")
        _require_video_path(req.video_path)
        output_path = os.path.join(OUTPUT_DIR, f"reversed_{job_id}.mp4")
        filter_complex = "[0:v]reverse[v];[0:a]areverse[a]" if req.include_audio else "[0:v]reverse[v]"
        cmd = ["ffmpeg", "-y", "-i", req.video_path, "-filter_complex", filter_complex, "-map", "[v]"]
        if req.include_audio:
            cmd += ["-map", "[a]"]
        else:
            cmd += ["-an"]
        cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "aac", output_path]
        _run_ffmpeg(cmd)
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Reverse complete.",
            result={"video_path": output_path, "include_audio": req.include_audio},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Reverse failed: {exc}")


def _run_loop(job_id: str, req: LoopRequest):
    try:
        _update_job(job_id, status="running", progress=10, message=f"Looping video {req.count} times...")
        _require_video_path(req.video_path)
        output_path = os.path.join(OUTPUT_DIR, f"looped_{job_id}.mp4")
        _run_ffmpeg([
            "ffmpeg", "-y", "-stream_loop", str(req.count - 1), "-i", req.video_path,
            "-c", "copy", output_path,
        ])
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Loop complete.",
            result={"video_path": output_path, "count": req.count},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Loop failed: {exc}")


def _run_stabilize(job_id: str, req: StabilizeRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Analyzing camera motion...")
        _require_video_path(req.video_path)
        transforms = f"stabilize_{job_id}.trf"
        output_path = os.path.join(OUTPUT_DIR, f"stabilized_{job_id}.mp4")
        _run_ffmpeg([
            "ffmpeg", "-y", "-i", req.video_path,
            "-vf", f"vidstabdetect=shakiness={req.shakiness}:accuracy={req.accuracy}:result={transforms}",
            "-f", "null", os.devnull,
        ])
        _update_job(job_id, progress=55, message="Applying stabilization...")
        _run_ffmpeg([
            "ffmpeg", "-y", "-i", req.video_path,
            "-vf", f"vidstabtransform=input={transforms}:zoom=5:smoothing=30,unsharp=5:5:0.8:3:3:0.4",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "copy", output_path,
        ])
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Stabilization complete.",
            result={"video_path": output_path, "shakiness": req.shakiness, "accuracy": req.accuracy},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Stabilization failed: {exc}")


def _run_color_correction(job_id: str, req: ColorCorrectionRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Applying color correction...")
        _require_video_path(req.video_path)
        output_path = os.path.join(OUTPUT_DIR, f"color_{job_id}.mp4")
        vf = (
            f"eq=brightness={req.brightness}:contrast={req.contrast}:saturation={req.saturation},"
            f"hue=h={req.hue}"
        )
        _run_ffmpeg([
            "ffmpeg", "-y", "-i", req.video_path,
            "-vf", vf,
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "copy", output_path,
        ])
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Color correction complete.",
            result={"video_path": output_path},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Color correction failed: {exc}")


def _run_region_effect(job_id: str, req: RegionEffectRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Applying region effect...")
        _require_video_path(req.video_path)
        mode = req.mode.lower().strip()
        if mode not in {"blur", "pixelate"}:
            raise ValueError("mode must be blur or pixelate")

        output_path = os.path.join(OUTPUT_DIR, f"region_{mode}_{job_id}.mp4")
        crop = f"crop={req.width}:{req.height}:{req.x}:{req.y}"
        if mode == "blur":
            effect = f"{crop},gblur=sigma={req.strength}"
        else:
            block = max(4, min(req.strength, 80))
            effect = f"{crop},scale=iw/{block}:ih/{block},scale={req.width}:{req.height}:flags=neighbor"
        filter_complex = f"[0:v]split[base][tmp];[tmp]{effect}[fg];[base][fg]overlay={req.x}:{req.y}[v]"
        _run_ffmpeg([
            "ffmpeg", "-y", "-i", req.video_path,
            "-filter_complex", filter_complex,
            "-map", "[v]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "copy", output_path,
        ])
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Region effect complete.",
            result={"video_path": output_path, "mode": mode},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Region effect failed: {exc}")


def _run_picture_in_picture(job_id: str, req: PictureInPictureRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Compositing picture-in-picture...")
        _require_video_path(req.video_path)
        _require_video_path(req.overlay_path)
        positions = {
            "top_left": f"{req.margin}:{req.margin}",
            "top_right": f"main_w-overlay_w-{req.margin}:{req.margin}",
            "bottom_left": f"{req.margin}:main_h-overlay_h-{req.margin}",
            "bottom_right": f"main_w-overlay_w-{req.margin}:main_h-overlay_h-{req.margin}",
            "center": "(main_w-overlay_w)/2:(main_h-overlay_h)/2",
        }
        position = req.position.lower().strip()
        if position not in positions:
            raise ValueError("position must be top_left, top_right, bottom_left, bottom_right, or center")

        output_path = os.path.join(OUTPUT_DIR, f"pip_{job_id}.mp4")
        scale_expr = f"[1:v][0:v]scale2ref=w=main_w*{req.size_percent}/100:h=-1[ov][base]"
        filter_complex = f"{scale_expr};[base][ov]overlay={positions[position]}[v]"
        _run_ffmpeg([
            "ffmpeg", "-y", "-i", req.video_path, "-i", req.overlay_path,
            "-filter_complex", filter_complex,
            "-map", "[v]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "copy", "-shortest", output_path,
        ])
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Picture-in-picture complete.",
            result={"video_path": output_path, "position": position, "size_percent": req.size_percent},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Picture-in-picture failed: {exc}")


def _run_background_music(job_id: str, req: BackgroundMusicRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Adding background music...")
        _require_video_path(req.video_path)
        if not os.path.isfile(req.audio_path):
            raise FileNotFoundError(f"Audio not found: {req.audio_path}")

        output_path = os.path.join(OUTPUT_DIR, f"music_{job_id}.mp4")
        if _probe_has_audio(req.video_path):
            filter_complex = (
                f"[0:a]volume={req.video_volume}[a0];"
                f"[1:a]volume={req.music_volume}[a1];"
                "[a0][a1]amix=inputs=2:duration=first:dropout_transition=2[a]"
            )
            cmd = [
                "ffmpeg", "-y", "-i", req.video_path, "-stream_loop", "-1", "-i", req.audio_path,
                "-filter_complex", filter_complex,
                "-map", "0:v", "-map", "[a]",
                "-c:v", "copy", "-c:a", "aac", "-shortest", output_path,
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-i", req.video_path, "-stream_loop", "-1", "-i", req.audio_path,
                "-map", "0:v", "-map", "1:a",
                "-filter:a", f"volume={req.music_volume}",
                "-c:v", "copy", "-c:a", "aac", "-shortest", output_path,
            ]
        _run_ffmpeg(cmd)
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Background music added.",
            result={"video_path": output_path},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Background music failed: {exc}")


def _run_speed(job_id: str, req: SpeedRequest):
    try:
        _update_job(job_id, status="running", progress=10, message=f"Changing speed to {req.speed}x...")
        _require_video_path(req.video_path)
        output_path = os.path.join(OUTPUT_DIR, f"speed_{job_id}.mp4")
        has_audio = req.keep_audio and _probe_has_audio(req.video_path)
        if has_audio:
            filter_complex = f"[0:v]setpts=PTS/{req.speed}[v];[0:a]{_atempo_chain(req.speed)}[a]"
            cmd = [
                "ffmpeg", "-y", "-i", req.video_path,
                "-filter_complex", filter_complex,
                "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-c:a", "aac", output_path,
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-i", req.video_path,
                "-vf", f"setpts=PTS/{req.speed}",
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                output_path,
            ]
        _run_ffmpeg(cmd)
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Speed change complete.",
            result={"video_path": output_path, "speed": req.speed, "keep_audio": req.keep_audio},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Speed change failed: {exc}")


def _run_gif(job_id: str, req: GifRequest):
    try:
        _update_job(job_id, status="running", progress=10, message="Creating GIF...")
        _require_video_path(req.video_path)
        output_path = os.path.join(OUTPUT_DIR, f"gif_{job_id}.gif")
        filter_complex = (
            f"fps={req.fps},scale={req.width}:-1:flags=lanczos,"
            "split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse"
        )
        _run_ffmpeg([
            "ffmpeg", "-y",
            "-ss", str(req.start_time), "-t", str(req.duration),
            "-i", req.video_path,
            "-filter_complex", filter_complex,
            output_path,
        ])
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="GIF complete.",
            result={"image_path": output_path, "start_time": req.start_time, "duration": req.duration},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"GIF creation failed: {exc}")


def _run_thumbnail(job_id: str, req: ThumbnailRequest):
    try:
        _update_job(job_id, status="running", progress=10,
                    message=f"Extracting thumbnail ({req.mode})...")
        _require_video_path(req.video_path)
        from thumbnails import generate_thumbnails

        result = generate_thumbnails(
            req.video_path, OUTPUT_DIR,
            mode=req.mode,
            timestamp=req.timestamp,
            timestamps=req.timestamps,
            cols=req.cols, rows=req.rows,
            width=req.width,
            overlay_path=req.overlay_path,
            overlay_position=req.overlay_position,
            overlay_opacity=req.overlay_opacity,
            job_id=job_id,
        )
        if not result.get("ok"):
            err = result.get("error", "unknown error")
            hint = result.get("install_hint")
            msg = f"{err} ({hint})" if hint else err
            _update_job(job_id, status="failed", error=err,
                        message=f"Thumbnail failed: {msg}")
            return

        # Download endpoint picks the first of video_path/audio_path/image_path,
        # so expose the user-facing deliverable there:
        #   single/grid → the PNG;  multiple → the zip of PNGs.
        if result["mode"] == "multiple":
            image_path = result.get("archive_path") or result["output_paths"][0]
        else:
            image_path = result["output_paths"][0]

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Thumbnail ({result['mode']}) complete.",
            result={
                "image_path": image_path,
                "mode": result["mode"],
                "output_paths": result["output_paths"],
                "timestamp": req.timestamp,
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc),
                    message=f"Thumbnail extraction failed: {exc}")


def _run_chroma_key(job_id: str, req: "ChromaKeyRequest"):
    try:
        _update_job(job_id, status="running", progress=5,
                    message=f"Removing chroma key ({req.mode})...")
        from chroma_key import remove_chroma_key, ChromaKeyStyle

        style = ChromaKeyStyle(
            key_color=req.key_color,
            similarity=req.similarity,
            blend=req.blend,
            out_width=req.out_width,
            out_height=req.out_height,
            fps=req.fps,
            background_color=req.background_color,
            audio=req.audio,
        )
        # Transparent output is always .webm, composited output is .mp4.
        ext = ".webm" if req.mode == "transparent" else ".mp4"
        out_path = os.path.join(OUTPUT_DIR, f"chromakey_{job_id}{ext}")

        result = remove_chroma_key(
            req.video_path, out_path,
            mode=req.mode,
            background_path=req.background_path,
            style=style,
        )
        if not result.get("ok"):
            err = result.get("error", "unknown error")
            hint = result.get("install_hint")
            msg = f"{err} ({hint})" if hint else err
            _update_job(job_id, status="failed", error=err,
                        message=f"Chroma key failed: {msg}")
            return

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Chroma key ({result['mode']}) complete.",
            result={
                "video_path": result["output_path"],
                "mode": result["mode"],
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc),
                    message=f"Chroma key failed: {exc}")


def _run_scene_detect(job_id: str, req: "SceneDetectRequest"):
    try:
        _update_job(job_id, status="running", progress=5,
                    message="Detecting scene cuts...")
        from scene_detection import detect_scenes, SceneDetectionStyle

        style = SceneDetectionStyle(
            threshold=req.threshold,
            min_scene_length=req.min_scene_length,
            extract_thumbnails=req.extract_thumbnails,
            thumb_width=req.thumb_width,
        )
        thumb_dir = os.path.join(OUTPUT_DIR, f"scenes_{job_id}")
        result = detect_scenes(req.video_path, thumb_dir, style=style)
        if not result.get("ok"):
            err = result.get("error", "unknown error")
            hint = result.get("install_hint")
            msg = f"{err} ({hint})" if hint else err
            _update_job(job_id, status="failed", error=err,
                        message=f"Scene detect failed: {msg}")
            return

        # Serialize thumbnail paths to /static URLs where present. The
        # scene detector writes into OUTPUT_DIR which is served at /static.
        scenes = []
        for sc in result["scenes"]:
            tp = sc.get("thumbnail_path")
            url = None
            if tp and os.path.isfile(tp):
                rel = os.path.relpath(tp, OUTPUT_DIR).replace(os.sep, "/")
                url = f"/static/{rel}"
            scenes.append({
                "index": sc["index"],
                "start": sc["start"],
                "end": sc["end"],
                "duration": sc["duration"],
                "score": sc.get("score", 0.0),
                "thumbnail_url": url,
            })

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Scene detect complete: {result['scene_count']} scenes.",
            result={
                "scene_count": result["scene_count"],
                "cut_count": result["cut_count"],
                "duration": result.get("duration"),
                "scenes": scenes,
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc),
                    message=f"Scene detect failed: {exc}")


def _run_collage(job_id: str, req: "CollageRequest"):
    try:
        _update_job(job_id, status="running", progress=5,
                    message=f"Building collage ({req.layout}, {len(req.video_paths)} clips)...")
        from video_collage import build_collage, CollageStyle

        style = CollageStyle(
            layout=req.layout,
            cell_width=req.cell_width,
            cell_height=req.cell_height,
            fps=req.fps,
            background=req.background,
            pip_position=req.pip_position,
            pip_scale=req.pip_scale,
            audio=req.audio,
            crf=req.crf,
        )
        out_path = os.path.join(OUTPUT_DIR, f"collage_{job_id}.mp4")
        result = build_collage(list(req.video_paths), out_path, style=style)
        if not result.get("ok"):
            err = result.get("error", "unknown error")
            hint = result.get("install_hint")
            msg = f"{err} ({hint})" if hint else err
            _update_job(job_id, status="failed", error=err,
                        message=f"Collage failed: {msg}")
            return

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Collage ({result['layout']}) complete.",
            result={
                "video_path": result["output_path"],
                "layout": result["layout"],
                "cells": result["cells"],
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc),
                    message=f"Collage failed: {exc}")


def _run_slideshow(job_id: str, req: "SlideshowRequest"):
    try:
        _update_job(job_id, status="running", progress=5,
                    message=f"Building slideshow ({len(req.images)} images)...")
        from slideshow import generate_slideshow, SlideshowStyle

        style = SlideshowStyle(
            width=req.width, height=req.height, fps=req.fps,
            per_image_duration=req.per_image_duration,
            transition=req.transition,
            transition_duration=req.transition_duration,
            kenburns=req.kenburns,
            audio_volume=req.audio_volume,
        )
        out_path = os.path.join(OUTPUT_DIR, f"slideshow_{job_id}.mp4")
        work_dir = os.path.join(OUTPUT_DIR, f"slideshow_{job_id}_work")

        result = generate_slideshow(
            list(req.images), out_path,
            style=style,
            durations=req.durations,
            kenburns_per_image=req.kenburns_per_image,
            audio_path=req.audio_path,
            work_dir=work_dir,
        )
        if not result.get("ok"):
            err = result.get("error", "unknown error")
            hint = result.get("install_hint")
            msg = f"{err} ({hint})" if hint else err
            _update_job(job_id, status="failed", error=err,
                        message=f"Slideshow failed: {msg}")
            return

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Slideshow complete ({result.get('duration_sec', 0):.1f}s).",
            result={
                "video_path": result["output_path"],
                "duration_sec": result.get("duration_sec"),
                "image_count": result.get("image_count"),
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc),
                    message=f"Slideshow failed: {exc}")


def _run_neural_render(job_id: str, req: "SceneRenderRequest"):
    """Scene Builder job: Blender -> SDXL+ControlNet refine -> mp4."""
    try:
        _update_job(job_id, status="running", progress=2,
                    message="Resolving scene spec...")
        import blender_renderer as br
        import neural_render as nr

        if req.scene_spec:
            spec_dict = dict(req.scene_spec)
        elif req.template:
            spec = br.load_template(req.template, **req.template_overrides)
            spec_dict = spec.to_dict()
        else:
            _update_job(job_id, status="failed",
                        error="scene_spec or template is required",
                        message="Scene Render failed: missing scene_spec/template")
            return

        work_dir = os.path.join(OUTPUT_DIR, f"neural_render_{job_id}_work")
        out_path = os.path.join(OUTPUT_DIR, f"neural_render_{job_id}.mp4")

        def cb(cur, total, msg):
            # Stage / build events come through with cur=0 (they update the
            # message only). Don't let those regress an already-advanced
            # progress bar — only raise progress monotonically.
            if cur > 0:
                _update_job(job_id, progress=float(cur), message=msg)
            else:
                _update_job(job_id, message=msg)

        result_path = nr.generate_neural_render(
            scene_spec=spec_dict,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            style_ref_path=req.style_ref_path,
            refine_strength=req.refine_strength,
            seed=req.seed,
            steps=req.steps,
            guidance_scale=req.guidance_scale,
            cn_depth_scale=req.cn_depth_scale,
            cn_canny_scale=req.cn_canny_scale,
            temporal_mode=req.temporal_mode,
            chunk_size=req.chunk_size,
            chunk_overlap=req.chunk_overlap,
            work_dir=work_dir,
            out_path=out_path,
            progress_callback=cb,
        )
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Scene Render complete.",
            result={"video_path": result_path, "work_dir": work_dir},
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc),
                    message=f"Scene Render failed: {exc}")


def _run_scene_storyboard(job_id: str, req: "StoryboardRequest"):
    """Multi-scene reel: render each shot, then concatenate with ffmpeg."""
    try:
        _update_job(job_id, status="running", progress=1,
                    message="Resolving storyboard...")
        import blender_renderer as br
        import neural_render as nr
        from scene_generator import _concat_clips

        if not req.scenes:
            _update_job(job_id, status="failed",
                        error="scenes is empty",
                        message="Storyboard failed: no scenes")
            return

        n = len(req.scenes)
        clip_paths: List[str] = []
        work_root = os.path.join(OUTPUT_DIR, f"storyboard_{job_id}_work")
        os.makedirs(work_root, exist_ok=True)

        for i, scene in enumerate(req.scenes):
            if scene.template not in br.TEMPLATES:
                raise RuntimeError(f"Unknown template '{scene.template}' in scene {i+1}")
            spec = br.load_template(scene.template, **scene.template_overrides)
            spec_dict = spec.to_dict()

            scene_work = os.path.join(work_root, f"scene_{i:02d}")
            scene_out = os.path.join(OUTPUT_DIR, f"storyboard_{job_id}_s{i:02d}.mp4")
            shot_label = f"Shot {i+1}/{n}"

            # Map this scene's progress into [i/n .. (i+1)/n] of the overall job.
            # Reserve the last 3% for concat.
            span_start = int((i / n) * 97)
            span_end = int(((i + 1) / n) * 97)

            def scene_cb(cur, total, msg, _s=span_start, _e=span_end, _lbl=shot_label):
                # cur=0 events are stage/build messages — update the UI label
                # but don't let the overall progress bar slide back to the
                # start of this shot's span.
                if cur > 0:
                    mapped = _s + ((cur - 0) / 100.0) * (_e - _s)
                    _update_job(job_id, progress=float(mapped),
                                message=f"{_lbl} · {msg}")
                else:
                    _update_job(job_id, message=f"{_lbl} · {msg}")

            scene_cb(0, 100, f"starting {scene.template}")
            path = nr.generate_neural_render(
                scene_spec=spec_dict,
                prompt=scene.prompt,
                negative_prompt=scene.negative_prompt or req.shared_negative_prompt,
                refine_strength=req.refine_strength,
                seed=req.seed,
                steps=req.steps,
                guidance_scale=req.guidance_scale,
                cn_depth_scale=req.cn_depth_scale,
                cn_canny_scale=req.cn_canny_scale,
                temporal_mode=req.temporal_mode,
                chunk_size=req.chunk_size,
                chunk_overlap=req.chunk_overlap,
                work_dir=scene_work,
                out_path=scene_out,
                progress_callback=scene_cb,
            )
            clip_paths.append(path)

        _update_job(job_id, progress=97, message=f"Concatenating {n} shots...")
        final_path = os.path.join(OUTPUT_DIR, f"storyboard_{job_id}.mp4")
        _concat_clips(clip_paths, final_path)

        total_duration = sum(
            float(br.load_template(s.template, **s.template_overrides).duration)
            for s in req.scenes
        )
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Storyboard complete: {n} shots · {total_duration:.1f}s",
            result={
                "video_path": final_path,
                "clip_paths": clip_paths,
                "num_scenes": n,
                "total_duration": total_duration,
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc),
                    message=f"Storyboard failed: {exc}")


# ---------------------------------------------------------------------------
# Image Studio runners (background workers)
# ---------------------------------------------------------------------------

def _img_progress_cb(job_id: str):
    return lambda s, t, m: _update_job(
        job_id, progress=int((s / max(t, 1)) * 100), message=m,
    )


def _run_image_generate(job_id: str, req: ImageGenerateRequest):
    try:
        _update_job(job_id, status="running", message="Loading image generator...")
        import imagegen

        prompt = req.prompt
        negative = req.negative_prompt
        if req.enhance_prompt and prompt.strip():
            _update_job(job_id, progress=4, message="Enhancing prompt with LLM...")
            res = imagegen.enhance_prompt(prompt, style=req.style, mode="expand",
                                          negative_prompt=negative)
            prompt = res.get("enhanced", prompt)
            if res.get("negative") and not negative:
                negative = res["negative"]

        out = imagegen.text_to_image(
            prompt=prompt,
            negative_prompt=negative or "",
            size=req.size,
            width=req.width,
            height=req.height,
            style=req.style,
            seed=req.seed,
            steps=req.steps,
            guidance=req.guidance,
            provider=req.provider,
            model=req.model,
            progress_callback=_img_progress_cb(job_id),
        )
        _update_job(
            job_id, status="completed", progress=100, message="Generated.",
            result={
                "image_path": out,
                "url": f"/static/images/{os.path.basename(out)}",
                "prompt_used": prompt,
                "negative_used": negative or "",
            },
        )
    except Exception as exc:
        logger.exception("image generate failed")
        _update_job(job_id, status="failed", error=str(exc), message=f"Failed: {exc}")


def _run_image_edit(job_id: str, req: ImageEditRequest):
    try:
        _update_job(job_id, status="running", message=f"Edit ({req.technique})...")
        import imagegen
        out = imagegen.image_to_image(
            image_path=req.image_path, prompt=req.prompt,
            negative_prompt=req.negative_prompt, strength=req.strength,
            style=req.style, seed=req.seed, steps=req.steps, guidance=req.guidance,
            provider=req.provider, technique=req.technique,
            image_guidance=req.image_guidance,
            progress_callback=_img_progress_cb(job_id),
        )
        _update_job(
            job_id, status="completed", progress=100, message="Edited.",
            result={"image_path": out, "url": f"/static/images/{os.path.basename(out)}"},
        )
    except Exception as exc:
        logger.exception("image edit failed")
        _update_job(job_id, status="failed", error=str(exc), message=f"Failed: {exc}")


def _run_image_inpaint(job_id: str, req: ImageInpaintRequest):
    try:
        _update_job(job_id, status="running", message="Loading inpaint pipeline...")
        import imagegen
        out = imagegen.inpaint(
            image_path=req.image_path, mask_path=req.mask_path,
            prompt=req.prompt, negative_prompt=req.negative_prompt,
            style=req.style, seed=req.seed, steps=req.steps, guidance=req.guidance,
            invert_mask=req.invert_mask, progress_callback=_img_progress_cb(job_id),
        )
        _update_job(
            job_id, status="completed", progress=100, message="Inpainted.",
            result={"image_path": out, "url": f"/static/images/{os.path.basename(out)}"},
        )
    except Exception as exc:
        logger.exception("image inpaint failed")
        _update_job(job_id, status="failed", error=str(exc), message=f"Failed: {exc}")


def _run_image_variation(job_id: str, req: ImageVariationRequest):
    try:
        _update_job(job_id, status="running", message="Generating variation...")
        import imagegen
        out = imagegen.variation(
            image_path=req.image_path, prompt=req.prompt,
            strength=req.strength, style=req.style, seed=req.seed,
            progress_callback=_img_progress_cb(job_id),
        )
        _update_job(
            job_id, status="completed", progress=100, message="Done.",
            result={"image_path": out, "url": f"/static/images/{os.path.basename(out)}"},
        )
    except Exception as exc:
        logger.exception("image variation failed")
        _update_job(job_id, status="failed", error=str(exc), message=f"Failed: {exc}")


def _run_image_upscale(job_id: str, req: ImageUpscaleRequest):
    try:
        _update_job(job_id, status="running", message=f"Upscaling {req.scale}x...")
        import imagegen
        out = imagegen.upscale(
            image_path=req.image_path, scale=req.scale, method=req.method,
            progress_callback=_img_progress_cb(job_id),
        )
        _update_job(
            job_id, status="completed", progress=100, message="Upscaled.",
            result={"image_path": out, "url": f"/static/images/{os.path.basename(out)}"},
        )
    except Exception as exc:
        logger.exception("image upscale failed")
        _update_job(job_id, status="failed", error=str(exc), message=f"Failed: {exc}")


def _run_image_remove_bg(job_id: str, req: ImageBgRemoveRequest):
    try:
        _update_job(job_id, status="running", message="Removing background...")
        import imagegen
        out = imagegen.remove_background(
            image_path=req.image_path, progress_callback=_img_progress_cb(job_id),
        )
        _update_job(
            job_id, status="completed", progress=100, message="Done.",
            result={"image_path": out, "url": f"/static/images/{os.path.basename(out)}"},
        )
    except Exception as exc:
        logger.exception("image remove-bg failed")
        _update_job(job_id, status="failed", error=str(exc), message=f"Failed: {exc}")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def _compute_features(has_cuda: bool) -> dict:
    """Return the feature-availability map the frontend uses to gate UI tiles.

    Only features that can be genuinely blocked by hardware or missing weights
    appear here - CPU-safe features (transcription, TTS, audio studio, video
    editor, LLM, cloud image providers) are always available and not listed.

    ``local_sdxl`` and ``local_character_portrait`` are available on CPU too
    (SDXL falls back to fp32 CPU inference - ~5-15 min per 1024px image) so
    the frontend should surface a "slow on CPU" hint rather than gating them.
    """
    features = {
        "video_generation": False,
        "qwen_edit": False,
        "lipsync": False,
        "local_sdxl": True,
        "local_character_portrait": True,
    }
    try:
        import scene_generator as _sg
        features["video_generation"] = any(e["available"] for e in _sg.list_available_engines())
    except Exception:
        pass
    try:
        import imagegen as _ig
        features["qwen_edit"] = _ig.qwen_edit_available()
    except Exception:
        pass
    try:
        import lipsync as _ls
        features["lipsync"] = _ls.available()
    except Exception:
        pass
    return features


# ---- Prompt templates / style presets -----------------------------------


class PresetSaveRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    id: Optional[str] = None
    category: str = Field(default="custom", max_length=40)
    description: str = Field(default="", max_length=500)
    positive_prompt: str = Field(default="", max_length=4000)
    negative_prompt: str = Field(default="", max_length=4000)
    recommended_settings: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)


@app.get("/api/v1/presets")
async def list_presets():
    """List built-in style/genre/shot/lighting presets plus user saved ones."""
    import prompt_presets
    return {
        "builtin": prompt_presets.list_builtin_presets(),
        "user": prompt_presets.list_user_presets(),
        "categories": prompt_presets.list_builtin_categories(),
    }


@app.get("/api/v1/formats")
async def list_formats():
    """List social-media format presets (Reels/Shorts/TikTok/Square/Feed/Landscape)."""
    import video_formats
    return {"formats": video_formats.all_presets()}


@app.get("/api/v1/beats")
async def list_beat_templates():
    """List hook/beat structure templates for Story Mode."""
    import story_beats
    return {"templates": story_beats.list_templates()}


class AudioBeatsRequest(BaseModel):
    """Detect BPM + beat times in an audio file (for Timeline beat-sync)."""
    audio_path: str


@app.post("/api/v1/audio/beats")
async def audio_beats(req: AudioBeatsRequest):
    """Return BPM, beat times (seconds), and downbeats for an audio track.

    Synchronous - detection on a 3 minute track takes under a second with
    librosa, a few seconds on the fallback path.
    """
    if not os.path.isfile(req.audio_path):
        raise HTTPException(status_code=422, detail=f"Audio not found: {req.audio_path}")
    import beat_detector
    return beat_detector.detect_beats(req.audio_path)


class SnapToBeatsRequest(BaseModel):
    """Snap a list of cut points to the nearest beat within tolerance."""
    times_s: list[float]
    beats_s: list[float]
    tolerance_s: float = Field(default=0.15, ge=0.01, le=2.0)


@app.post("/api/v1/audio/snap-to-beats")
async def audio_snap_to_beats(req: SnapToBeatsRequest):
    """Pure helper: nudge each cut in ``times_s`` to the nearest beat.

    No file I/O; the frontend passes the beats from a prior /audio/beats call.
    """
    import beat_detector
    snapped = beat_detector.snap_to_beats(req.times_s, req.beats_s, req.tolerance_s)
    return {"snapped": snapped}


class PreviewGenerateRequest(BaseModel):
    """Fast low-res proxy render for iteration."""
    prompt: str
    engine: str = "ltx23_distilled_gguf"  # fastest draft tier
    aspect: str = "9:16"
    target_duration_s: float = Field(default=1.0, ge=0.3, le=4.0)
    seed: Optional[int] = None


@app.get("/api/v1/preview/defaults")
async def preview_defaults_route(engine: str = "ltx23_distilled_gguf"):
    """Describe the preview settings used for ``engine`` (steps, fps, dims, aspects)."""
    import preview_generator
    return preview_generator.preview_defaults(engine)


class TalkingHeadRequest(BaseModel):
    """Generate a lip-synced video from a portrait + driving audio.

    Lip sync happens AT generation (not post-hoc on an existing video) using
    SadTalker or Hallo3 behind one interface. ``backend="auto"`` picks the
    highest-quality installed backend.
    """
    image_path: str
    audio_path: str
    backend: str = "auto"          # "auto" | "sadtalker" | "hallo3"
    expression_scale: float = Field(default=1.0, ge=0.0, le=3.0)
    guidance_scale: float = Field(default=2.0, ge=0.1, le=10.0)
    inference_steps: int = Field(default=20, ge=4, le=60)


class MotionStrokeRequest(BaseModel):
    """One arrow stroke in normalized (0..1) image coordinates."""
    x0: float = Field(ge=-0.5, le=1.5)
    y0: float = Field(ge=-0.5, le=1.5)
    x1: float = Field(ge=-0.5, le=1.5)
    y1: float = Field(ge=-0.5, le=1.5)
    label: str = ""


class MotionBrushRequest(BaseModel):
    """Translate arrow strokes into a motion-prompt suffix."""
    strokes: list[MotionStrokeRequest] = Field(default_factory=list)
    base_prompt: str = ""
    min_length: float = Field(default=0.02, ge=0.0, le=0.3)


@app.post("/api/v1/motion-brush/apply")
async def motion_brush_apply(req: MotionBrushRequest):
    """Convert arrow strokes to a motion-prompt suffix (and the final prompt).

    Pure: no job queued. The frontend can post the user's strokes alongside
    the current prompt and get back the enriched prompt ready to send to
    Story Mode or the single-clip generator.
    """
    import motion_brush
    strokes = [
        motion_brush.MotionStroke(
            x0=s.x0, y0=s.y0, x1=s.x1, y1=s.y1, label=s.label,
        )
        for s in req.strokes
    ]
    strokes = motion_brush.dedupe_strokes(strokes, min_length=req.min_length)
    suffix = motion_brush.format_prompt_suffix(strokes)
    return {
        "suffix": suffix,
        "final_prompt": (req.base_prompt or "").rstrip(" .,") + suffix,
        "stroke_count": len(strokes),
    }


class AmbientAudioRequest(BaseModel):
    """Generate ambient/foley audio from a text prompt (AudioLDM2 or Stable Audio)."""
    prompt: str
    duration_s: float = Field(default=5.0, gt=0.0, le=60.0)
    negative_prompt: str = "low quality, distorted, noise, silence"
    num_inference_steps: int = Field(default=50, ge=4, le=200)
    guidance_scale: float = Field(default=3.5, ge=0.0, le=15.0)
    sample_rate: int = 48000
    backend: str = "auto"  # auto | audioldm2 | stable_audio
    seed: Optional[int] = None


@app.get("/api/v1/audio/ambient/status")
async def ambient_status():
    """Which ambient-audio backends are usable right now."""
    import ambient_audio
    backends = ambient_audio.available_backends()
    return {
        "backends": backends,
        "available": bool(backends),
        "install_hint": ambient_audio.install_hint() if not backends else "",
    }


def _run_ambient_audio(job_id: str, req: "AmbientAudioRequest"):
    try:
        _update_job(job_id, status="running", progress=5,
                    message="Loading ambient audio model...")
        import ambient_audio
        out_path = os.path.join(OUTPUT_DIR, f"ambient_{job_id}.wav")
        cfg = ambient_audio.AmbientConfig(
            prompt=req.prompt,
            duration_s=req.duration_s,
            negative_prompt=req.negative_prompt,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            sample_rate=req.sample_rate,
            seed=req.seed,
            output_path=out_path,
        )
        path = ambient_audio.generate_ambient(
            cfg, backend=req.backend,
            progress_callback=lambda s, t, m: _update_job(
                job_id, progress=5 + int((s / t) * 90),
                message=f"Ambient: {m}",
            ),
        )
        _update_job(
            job_id, status="completed", progress=100,
            message="Ambient audio ready",
            result={"output_path": path,
                    "download_url": f"/api/v1/download/audio?path={path}"},
        )
    except Exception as e:
        _update_job(job_id, status="failed", error=str(e),
                    message=f"Ambient generation failed: {e}")
        traceback.print_exc()


@app.post("/api/v1/audio/ambient", response_model=JobResponse)
async def audio_ambient(req: AmbientAudioRequest):
    """Generate ambient / foley audio to layer under a clip."""
    import ambient_audio
    if req.backend not in ("auto", "audioldm2", "stable_audio"):
        raise HTTPException(status_code=422, detail=f"Unknown backend: {req.backend}")
    # pre-flight: if no backend is installed, fail fast with the install hint
    if not ambient_audio.available_backends():
        raise HTTPException(status_code=503,
                            detail=ambient_audio.install_hint())
    job_id = _create_job("ambient_audio", req.model_dump())
    thread = threading.Thread(target=_run_ambient_audio, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


class IdentityGenerateRequest(BaseModel):
    """Generate an SDXL scene image anchored to a specific person's face."""
    reference_image: str
    prompt: str
    negative_prompt: str = ""
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    num_inference_steps: int = Field(default=25, ge=4, le=80)
    guidance_scale: float = Field(default=5.0, ge=0.1, le=15.0)
    id_scale: float = Field(default=0.8, ge=0.0, le=2.0)
    seed: Optional[int] = None


@app.get("/api/v1/identity/status")
async def identity_status():
    """Is PuLID installed? If not, the install hint."""
    import identity_embedding
    ok = identity_embedding.pulid_available()
    return {
        "pulid_available": ok,
        "fallback": "ip_adapter" if not ok else "",
        "install_hint": identity_embedding.install_hint() if not ok else "",
    }


def _run_identity_generate(job_id: str, req: "IdentityGenerateRequest"):
    """Background worker for PuLID (or fallback) scene-image generation."""
    try:
        _update_job(job_id, status="running", progress=5,
                    message="Loading identity backend...")
        import identity_embedding
        out_path = os.path.join(OUTPUT_DIR, f"identity_{job_id}.png")
        cfg = identity_embedding.IdentityConfig(
            reference_image=req.reference_image,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            width=req.width, height=req.height,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            id_scale=req.id_scale,
            seed=req.seed,
            output_path=out_path,
        )
        path = identity_embedding.generate_with_identity(
            cfg,
            progress_callback=lambda s, t, m: _update_job(
                job_id, progress=5 + int((s / t) * 90),
                message=f"Identity: {m}",
            ),
        )
        _update_job(
            job_id, status="completed", progress=100,
            message="Identity image ready",
            result={"output_path": path,
                    "download_url": f"/api/v1/download/image?path={path}"},
        )
    except Exception as e:
        _update_job(job_id, status="failed", error=str(e),
                    message=f"Identity generation failed: {e}")
        traceback.print_exc()


@app.post("/api/v1/generate/identity", response_model=JobResponse)
async def generate_identity_route(req: IdentityGenerateRequest):
    """Generate a scene image anchored to a specific person's identity.

    Uses PuLID when installed; falls back to IP-Adapter conditioning on plain
    SDXL otherwise. Status endpoint reports which path will run.
    """
    if not os.path.isfile(req.reference_image):
        raise HTTPException(status_code=422,
                            detail=f"Reference image not found: {req.reference_image}")
    ext = os.path.splitext(req.reference_image)[1].lower()
    if ext not in (".jpg", ".jpeg", ".png"):
        raise HTTPException(status_code=422,
                            detail=f"Reference must be jpg/png (got {ext})")
    job_id = _create_job("identity", req.model_dump())
    thread = threading.Thread(target=_run_identity_generate,
                              args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.get("/api/v1/talking-head/status")
async def talking_head_status():
    """Which backends are installed and runnable. Install hint if none."""
    import talking_head
    backends = talking_head.available_backends()
    return {
        "backends": backends,
        "available": bool(backends),
        "install_hint": talking_head.install_hint() if not backends else "",
    }


def _run_talking_head(job_id: str, req: "TalkingHeadRequest"):
    """Background worker for talking-head generation."""
    try:
        _update_job(job_id, status="running", progress=5,
                    message="Loading talking-head backend...")
        import talking_head
        out_path = os.path.join(OUTPUT_DIR, f"talking_{job_id}.mp4")
        path = talking_head.generate_talking_head(
            image_path=req.image_path,
            audio_path=req.audio_path,
            output_path=out_path,
            backend=req.backend,
            expression_scale=req.expression_scale,
            guidance_scale=req.guidance_scale,
            inference_steps=req.inference_steps,
            progress_callback=lambda s, t, m: _update_job(
                job_id, progress=5 + int((s / t) * 90),
                message=f"Talking head: {m}",
            ),
        )
        _update_job(
            job_id, status="completed", progress=100,
            message="Talking head ready",
            result={
                "output_path": path,
                "download_url": f"/api/v1/download/video?path={path}",
            },
        )
    except Exception as e:
        _update_job(job_id, status="failed", error=str(e),
                    message=f"Talking head failed: {e}")
        traceback.print_exc()


@app.post("/api/v1/generate/talking-head", response_model=JobResponse)
async def generate_talking_head_route(req: TalkingHeadRequest):
    """Generate a lip-synced talking-head video at generation time."""
    if not os.path.isfile(req.image_path):
        raise HTTPException(status_code=422, detail=f"Portrait not found: {req.image_path}")
    if not os.path.isfile(req.audio_path):
        raise HTTPException(status_code=422, detail=f"Audio not found: {req.audio_path}")
    if req.backend not in ("auto", "sadtalker", "hallo3"):
        raise HTTPException(status_code=422, detail=f"Unknown backend: {req.backend}")
    job_id = _create_job("talking_head", req.model_dump())
    thread = threading.Thread(target=_run_talking_head, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/preview/generate", response_model=JobResponse)
async def preview_generate(req: PreviewGenerateRequest):
    """Kick off a tiny low-res draft so the user can iterate on prompt choice.

    Reuses the real scene-video pipeline but with aggressively-trimmed config
    (small dims, few steps, few frames). Expected wall-clock: 4-20 seconds
    depending on engine, vs. minutes for a full render.
    """
    import preview_generator
    cfg = preview_generator.build_preview_config(
        prompt=req.prompt, engine=req.engine, aspect=req.aspect,
        target_duration_s=req.target_duration_s, seed=req.seed,
    )

    def _runner(job_id: str):
        try:
            _update_job(job_id, status="running", progress=5, message="Preview: loading engine...")
            from scene_generator import generate_scene_video
            path = generate_scene_video(
                prompt=req.prompt,
                target_duration=cfg.target_duration_s,
                fps=cfg.fps,
                num_inference_steps=cfg.num_inference_steps,
                guidance_scale=cfg.guidance_scale,
                seed=cfg.seed,
                preferred_engine=cfg.engine,
                width=cfg.width, height=cfg.height,
                progress_callback=lambda s, t, m: _update_job(
                    job_id, progress=5 + int((s / t) * 90),
                    message=f"Preview: {m}",
                ),
            )
            _update_job(
                job_id, status="completed", progress=100,
                message="Preview ready",
                result={
                    "output_path": path,
                    "config": cfg.__dict__,
                    "download_url": f"/api/v1/download/video?path={path}",
                },
            )
        except Exception as e:
            _update_job(job_id, status="failed", error=str(e),
                        message=f"Preview failed: {e}")
            traceback.print_exc()

    job_id = _create_job("preview", {**req.model_dump(), "config": cfg.__dict__})
    thread = threading.Thread(target=_runner, args=(job_id,), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/beats/{template_id}/preview")
async def preview_beat_template(template_id: str, total_duration_s: float = 30.0):
    """Expand a beat template into concrete scene stubs with durations.

    Lets the frontend show "what beats will I get?" before committing to a
    full story-gen job. Pure read; no job queued.
    """
    import story_beats
    stubs = story_beats.build_scene_stubs(template_id, total_duration_s)
    if not stubs:
        raise HTTPException(status_code=404, detail=f"Unknown beat template: {template_id}")
    return {"template_id": template_id, "stubs": stubs,
            "pacing_hint": story_beats.pacing_hint(template_id)}


@app.get("/api/v1/characters")
async def list_characters_route():
    """List every character in the persistent library (newest first)."""
    import character_library
    return {"characters": character_library.list_characters()}


@app.delete("/api/v1/characters/{name}")
async def delete_character_route(name: str):
    """Remove a character record from the library. Portraits on disk are untouched."""
    import character_library
    ok = character_library.delete_character(name)
    if not ok:
        raise HTTPException(status_code=404, detail=f"No character named {name!r}")
    return {"status": "deleted", "name": name}


@app.post("/api/v1/presets")
async def save_preset(req: PresetSaveRequest):
    """Persist a user-defined preset. Returns the stored dict (with
    generated id if the caller didn't supply one)."""
    import prompt_presets
    try:
        return prompt_presets.save_user_preset(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.delete("/api/v1/presets/{preset_id}")
async def delete_preset(preset_id: str):
    import prompt_presets
    ok = prompt_presets.delete_user_preset(preset_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Preset not found")
    return {"deleted": True, "id": preset_id}


@app.get("/api/v1/system/status")
async def system_status():
    """Get system status: GPU, VRAM, loaded models, feature capabilities."""
    import platform as _platform
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_vram = props.total_memory / (1024 ** 3)
            # Use nvidia-smi for actual system-wide free VRAM
            free_vram = total_vram
            try:
                import subprocess
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5,
                )
                if result.returncode == 0:
                    free_vram = float(result.stdout.strip()) / 1024
            except Exception:
                reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
                free_vram = total_vram - reserved
            gpu_info = {
                "available": True,
                "gpu_name": props.name,
                "total_vram_gb": round(total_vram, 2),
                "free_vram_gb": round(free_vram, 2),
                "cuda_version": torch.version.cuda,
            }
            has_cuda = True
        else:
            gpu_info = {"available": False, "message": "No CUDA GPU detected"}
            has_cuda = False
    except ImportError:
        gpu_info = {"available": False, "message": "PyTorch not installed"}
        has_cuda = False

    active_jobs = sum(1 for j in jobs.values() if j["status"] in ("queued", "running"))
    return {
        "status": "ok",
        "gpu": gpu_info,
        "capabilities": {
            "cuda": has_cuda,
            "platform": _platform.system().lower(),  # "windows" | "linux" | "darwin"
            "features": _compute_features(has_cuda),
        },
        "active_jobs": active_jobs,
        "total_jobs": len(jobs),
        "output_dir": OUTPUT_DIR,
    }


@app.get("/api/v1/system/llm-backends")
async def list_llm_backends():
    """Report which LLM backends have credentials configured.

- Ollama is always reported; `reachable` reflects whether the daemon
      is running right now.
- Cloud backends (gemini/groq/hf) are `configured` when their env var
      is set. This is a read-only probe - we do not send a test request
      against the provider, so a valid-looking key that has been rotated
      will still show `configured: true` until the first real call fails.
- The env-var name for each backend is included so the UI can point
      the user at the right knob when a backend isn't configured yet.
    """
    from filmmaker import llm as _llm
    return {"backends": _llm.backend_status()}


@app.get("/api/v1/system/engines")
async def list_engines():
    """List available video generation engines (live availability) and TTS engines."""
    # Live availability from scene_generator (checks disk for weights)
    try:
        import scene_generator as _sg
        engine_list = _sg.list_available_engines()
    except Exception as e:
        logger.error("scene_generator import failed: %s", e)
        engine_list = []

    # Add rich metadata
    ENGINE_META = {
        "wan22_14b_gguf": {
            "tier": "quality",
            "description": "Wan 2.2 14B I2V (GGUF Q3) - highest quality, ~3-5 min/clip.",
            "resolution": "480p",
        },
        "hunyuan15_i2v_gguf": {
            "tier": "balanced",
            "description": "HunyuanVideo 1.5 I2V 480p (GGUF Q4) - cinematic motion, ~1-2 min/clip.",
            "resolution": "480p",
        },
        "ltx23_distilled_gguf": {
            "tier": "draft",
            "description": "LTX-2.3 distilled (GGUF Q3) - fastest, ~45s/clip, 24fps native.",
            "resolution": "480p",
        },
        "vace_1.3b": {
            "tier": "fallback",
            "description": "Wan VACE 1.3B - local fallback, lower quality.",
            "resolution": "480p",
        },
        "t2v_1.3b": {
            "tier": "last_resort",
            "description": "Wan T2V 1.3B - text-only, no image conditioning.",
            "resolution": "480p",
        },
    }
    video_engines = []
    for e in engine_list:
        meta = ENGINE_META.get(e["id"], {})
        video_engines.append({**e, **meta})

    # LatentSync lip-sync availability
    lip_sync = {"available": False, "install_hint": None}
    try:
        import lipsync as _ls
        lip_sync = {
            "available": _ls.available(),
            "install_hint": _ls.install_hint() if not _ls.available() else None,
        }
    except Exception:
        pass

    tts_engines = []
    try:
        from mpv2.classes.TtsFactory import list_available_engines

        tts_engines = list_available_engines()
    except ImportError:
        pass

    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except Exception:
        gpu_available = False

    return {
        "gpu_available": gpu_available,
        "video_engines": video_engines,
        "tts_engines": tts_engines,
        "lip_sync": lip_sync,
    }


# models/inventory GET lives in api/routers/models_inventory.py; other
# /api/v1/models/... endpoints (download / delete) still live here
# because they use module-local runners.


def _run_model_download(job_id: str, model_key: str):
    """Background worker for a model download."""
    try:
        import model_hub as _mh
    except Exception as e:
        _update_job(job_id, status="failed", error=f"model_hub import failed: {e}")
        _cancel_events.pop(job_id, None)
        return

    _update_job(job_id, status="running", message="Preparing download…")

    def _cb(pct: int, message: str):
        update = {"message": message}
        if pct >= 0:
            update["progress"] = pct
        _update_job(job_id, **update)

    cancel_event = _cancel_events.get(job_id)
    try:
        result = _mh.download_model(
            model_key,
            progress_callback=_cb,
            cancel_event=cancel_event,
        )
    except _mh.DownloadCancelled:
        # Not a failure - user asked for it. Partial cache is left on disk so
        # a re-download resumes rather than starting over.
        try:
            partial = _mh._cache_size_bytes(_mh.MODEL_REGISTRY[model_key]["hf_id"])
        except Exception:
            partial = 0
        gb = partial / (1024 ** 3) if partial else 0
        msg = (
            f"Cancelled. Partial: {gb:.2f} GB on disk (resumable)."
            if partial > 0
            else "Cancelled."
        )
        _update_job(job_id, status="cancelled", message=msg, error=None)
        return
    except Exception as e:
        logger.exception("Model download failed: %s", model_key)
        _update_job(job_id, status="failed", error=str(e))
        return
    finally:
        _cancel_events.pop(job_id, None)

    _update_job(
        job_id,
        status="completed",
        progress=100,
        message="Download complete.",
        result=result,
    )


@app.post("/api/v1/models/{model_key}/download", response_model=JobResponse)
async def download_model_endpoint(model_key: str, background_tasks: BackgroundTasks):
    """Start a background download job for one model.

    Idempotent-ish: if the model is already installed, returns a completed
    job immediately without touching the network. If another download job
    for the same key is already in flight, returns that existing job's id
    instead of starting a duplicate. Pre-flight checks free disk space
    against HF-reported total when available so a 28 GB pull on 5 GB free
    fails fast with a clear message instead of mid-download with an OSError.
    """
    try:
        import model_hub as _mh
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"model_hub not available: {e}")

    if model_key not in _mh.MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model_key}")

    # Dedup: reuse in-flight job for the same key.
    with _jobs_lock:
        for jid, j in jobs.items():
            if (
                j.get("kind") == "model_download"
                and j["status"] in ("queued", "running")
                and j.get("params", {}).get("model_key") == model_key
            ):
                return _job_response(jid)

    # Disk precheck. estimate_download_size returns 0 on any failure
    # (network / gated / rate-limit) - treat 0 as "unknown" and skip the
    # check rather than blocking a legitimate download on a metadata error.
    needed = _mh.estimate_download_size(model_key)
    if needed > 0:
        import shutil
        hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        target = hf_home if os.path.isdir(hf_home) else os.path.expanduser("~")
        try:
            free = shutil.disk_usage(target).free
        except OSError:
            free = None
        if free is not None and free < needed * 1.1:
            need_gb = needed / (1024 ** 3)
            free_gb = free / (1024 ** 3)
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Insufficient disk space: need ~{need_gb:.1f} GB "
                    f"(+10% headroom), only {free_gb:.1f} GB free at {target}."
                ),
            )

    job_id = _create_job("model_download", {"model_key": model_key})
    _cancel_events[job_id] = threading.Event()
    thread = threading.Thread(target=_run_model_download, args=(job_id, model_key), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/jobs/{job_id}/cancel", response_model=JobResponse)
async def cancel_job(job_id: str):
    """Cooperatively cancel any running job.

    Sets the cancel event so the runner exits at its next checkpoint,
    then terminates any tracked subprocess (ffmpeg, spawned model
    scripts) so long non-Python work doesn't hold up the exit for
    minutes. Jobs already in a terminal state are returned as-is.

    Runners that don't yet consult _should_cancel remain unaffected;
    the event still flips, so future refactors can honor it without an
    API change."""
    with _jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    if job["status"] in ("completed", "failed", "cancelled"):
        return _job_response(job_id)

    event = _cancel_events.get(job_id)
    if event is not None:
        event.set()
    killed = _terminate_job_subprocesses(job_id)
    _update_job(
        job_id,
        status="cancelling" if job["status"] != "queued" else "cancelled",
        message=(
            f"Cancelling - {killed} subprocess(es) signalled."
            if killed else "Cancelling - waiting for next runner checkpoint…"
        ),
    )
    return _job_response(job_id)


class JobRetryResponse(BaseModel):
    job_id: str
    new_job_id: str
    kind: str


@app.post("/api/v1/jobs/{job_id}/retry", response_model=JobRetryResponse)
async def retry_job(job_id: str):
    """Re-fire a completed / failed / cancelled job with the same params.

    The runner-dispatch table lives in JOB_KIND_RUNNERS below. Kinds
    that aren't registered can't be retried yet - the API returns 400
    rather than silently dropping the request.

    The retry runs in a fresh thread and gets its own job_id, so both
    the original and the retry stay visible in the jobs list. Nothing
    is deleted."""
    with _jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job["status"] not in ("completed", "failed", "cancelled"):
        raise HTTPException(
            status_code=400,
            detail=f"Job is still {job['status']}; cancel or wait for it to finish first.",
        )
    kind = job.get("kind", "")
    runner = JOB_KIND_RUNNERS.get(kind)
    if runner is None:
        raise HTTPException(
            status_code=400,
            detail=f"Job kind {kind!r} does not support retry - no runner registered.",
        )
    new_id = _create_job(kind, job.get("params") or {})
    threading.Thread(target=runner, args=(new_id, job.get("params") or {}), daemon=True).start()
    return JobRetryResponse(job_id=job_id, new_job_id=new_id, kind=kind)


# Populated as runners register themselves. Keeping this as an explicit
# dict (rather than importing from a decorator) means the retry endpoint
# can't accidentally start something dangerous - kinds have to be added
# on purpose. See _run_model_download at the bottom of the download
# endpoint for an example wiring pattern.
JOB_KIND_RUNNERS: dict[str, "callable"] = {}


def register_job_runner(kind: str):
    """Decorator: expose a runner function to the retry endpoint.

    The runner signature must be `(job_id: str, params: dict) -> None`.
    Anything else the runner needs (files, model handles) comes from
    the shared module-level state or the params dict."""
    def _dec(fn):
        JOB_KIND_RUNNERS[kind] = fn
        return fn
    return _dec


@app.delete("/api/v1/models/{model_key}")
async def delete_model_endpoint(model_key: str):
    """Delete a model's cached weights to reclaim disk space.
    Uses the HF cache's official revision-deletion API so shared blobs
    aren't nuked.
    """
    try:
        import model_hub as _mh
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"model_hub not available: {e}")
    if model_key not in _mh.MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown model: {model_key}")
    try:
        return _mh.delete_model(model_key)
    except Exception as e:
        logger.exception("Model delete failed: %s", model_key)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/generate/text2video", response_model=JobResponse)
async def generate_text2video(req: TextToVideoRequest, background_tasks: BackgroundTasks):
    """Start a text-to-video generation job."""
    if not req.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must not be empty")

    job_id = _create_job("text2video", req.model_dump())
    thread = threading.Thread(target=_run_text2video, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/generate/image2video", response_model=JobResponse)
async def generate_image2video(req: ImageToVideoRequest, background_tasks: BackgroundTasks):
    """Start an image-to-video generation job."""
    if not req.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    if not os.path.isfile(req.image_path):
        raise HTTPException(status_code=422, detail=f"Image file not found: {req.image_path}")

    job_id = _create_job("image2video", req.model_dump())
    thread = threading.Thread(target=_run_image2video, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


class CharacterDef(BaseModel):
    name: str = ""
    role: str = "Lead"
    appearance: str = ""

class ScriptRequest(BaseModel):
    concept: str
    num_scenes: int = 4
    genre: str = "Cinematic"
    mood: str = "Epic"
    characters: list[CharacterDef] = []  # Characters to include in the script


@app.post("/api/v1/generate/script")
async def generate_script(req: ScriptRequest):
    """Generate a story script (scenes with titles, visuals, narration) WITHOUT video generation.
    This is synchronous and returns scenes directly."""
    if not req.concept.strip():
        raise HTTPException(status_code=422, detail="concept must not be empty")

    try:
        from mpv2.llm_provider import generate_text, select_backend, select_model
        from reelforge import load_config
        import json as _json, re as _re

        cfg = load_config()
        backend = cfg.get("llm_backend", "ollama")
        select_backend(backend)
        if backend == "ollama":
            select_model(cfg.get("ollama_model") or "llama3.2:3b")
        else:
            gguf = cfg.get("gguf_model", "")
            if gguf:
                select_model(gguf)

        # Build character block if characters provided
        char_block = ""
        if req.characters:
            char_lines = []
            for c in req.characters:
                if c.name.strip() and c.appearance.strip():
                    char_lines.append(f"- {c.name} ({c.role}): {c.appearance}")
            if char_lines:
                char_block = f"""
CHARACTERS (use these EXACT descriptions in EVERY scene):
{chr(10).join(char_lines)}

CRITICAL: Every scene's visual description MUST include the character name followed by their EXACT appearance description above. Copy the appearance word-for-word. Characters must look IDENTICAL across all scenes.
"""

        prompt = f"""You are a professional cinematographer writing a shot list for a {req.num_scenes}-scene short film.

STORY: {req.concept}
GENRE: {req.genre}
MOOD: {req.mood}
{char_block}
CRITICAL RULES FOR VISUAL DESCRIPTIONS:
- The MAIN SUBJECT must be described with IDENTICAL words in EVERY scene (same breed, same color, same clothing, same features)
- Example: if scene 1 says "a fluffy white and gray husky with bright blue eyes", then ALL scenes must use those EXACT same words for the dog
- NEVER introduce new characters or subjects that weren't established in scene 1
- Each visual description must specify: exact camera angle (close-up, medium, wide, aerial), camera movement (static, slow pan left, tracking), lighting (warm, cool, natural, dramatic), what the subject is DOING (specific action, not vague)
- Describe CONTINUOUS motion that the AI can generate as video - subjects moving smoothly, not teleporting
- Avoid describing rapid scene changes within one shot - each scene is ONE continuous camera shot

Return ONLY a JSON array (make sure to close the array with ]):
[
  {{"title": "Scene Title", "visual": "DETAILED shot description with EXACT same subject description, specific camera angle, specific motion, specific lighting", "narration": "Engaging voiceover 2-3 sentences", "duration": 5}},
  ...
]

The narration should tell a cohesive, engaging story that flows naturally scene to scene. Each scene's narration should connect to the previous one."""

        response = generate_text(prompt)
        response = response.replace("```json", "").replace("```", "").strip()

        # Parse - handle incomplete JSON from LLM
        scenes = []
        try:
            scenes = _json.loads(response)
        except _json.JSONDecodeError:
            # Try finding array with closing bracket
            match = _re.search(r'\[.*\]', response, _re.DOTALL)
            if match:
                try:
                    scenes = _json.loads(match.group())
                except _json.JSONDecodeError:
                    pass

            # LLM often returns array without closing bracket - fix it
            if not scenes:
                match = _re.search(r'\[', response)
                if match:
                    arr_text = response[match.start():]
                    # Try adding missing closing bracket
                    if not arr_text.rstrip().endswith(']'):
                        # Find the last complete object (ends with })
                        last_brace = arr_text.rfind('}')
                        if last_brace > 0:
                            arr_text = arr_text[:last_brace + 1] + ']'
                    try:
                        scenes = _json.loads(arr_text)
                    except _json.JSONDecodeError:
                        pass

            # Last resort: extract individual JSON objects
            if not scenes:
                obj_matches = _re.findall(r'\{[^{}]*\}', response)
                for obj_str in obj_matches:
                    try:
                        obj = _json.loads(obj_str)
                        if "title" in obj or "visual" in obj:
                            scenes.append(obj)
                    except _json.JSONDecodeError:
                        pass

        if not isinstance(scenes, list) or not scenes:
            # Fallback
            scenes = [
                {"title": f"Scene {i+1}", "visual": f"{req.concept}, scene {i+1}, {req.genre.lower()}, {req.mood.lower()}", "narration": "", "duration": 5}
                for i in range(req.num_scenes)
            ]

        # Normalize scene data - LLM sometimes returns arrays for fields
        clean_scenes = []
        for s in scenes[:req.num_scenes]:
            if not isinstance(s, dict):
                continue
            visual = s.get("visual", "")
            if isinstance(visual, list):
                visual = ", ".join(str(v) for v in visual)
            narration = s.get("narration", "")
            if isinstance(narration, list):
                narration = " ".join(str(n) for n in narration)
            duration = s.get("duration", 5)
            if not isinstance(duration, (int, float)):
                try:
                    duration = float(duration)
                except (ValueError, TypeError):
                    duration = 5
            duration = max(2, min(12, int(duration)))
            clean_scenes.append({
                "title": str(s.get("title", f"Scene {len(clean_scenes)+1}"))[:50],
                "visual": str(visual),
                "narration": str(narration),
                "duration": duration,
            })

        return {"scenes": clean_scenes, "concept": req.concept, "genre": req.genre, "mood": req.mood}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/generate/story", response_model=JobResponse)
async def generate_story(req: StoryRequest, background_tasks: BackgroundTasks):
    """Start a multi-scene story generation job."""
    if not req.concept.strip():
        raise HTTPException(status_code=422, detail="concept must not be empty")

    job_id = _create_job("story", req.model_dump())
    thread = threading.Thread(target=_run_story, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
async def get_job(job_id: str):
    """Get job status and progress."""
    return _job_response(job_id)


@app.get("/api/v1/jobs/{job_id}/download")
async def download_result(job_id: str):
    """Download the generated video or audio file."""
    with _jobs_lock:
        job = jobs.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job["status"] != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job is not completed (current status: {job['status']})",
        )
    if not job.get("result"):
        raise HTTPException(status_code=404, detail="No result available for this job")

    # Determine file path from result
    result = job["result"]
    file_path = result.get("video_path") or result.get("audio_path") or result.get("image_path")
    if not file_path or not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="Result file not found on disk")

    lower_path = file_path.lower()
    if lower_path.endswith(".mp4"):
        media_type = "video/mp4"
    elif lower_path.endswith(".webm"):
        media_type = "video/webm"
    elif lower_path.endswith(".gif"):
        media_type = "image/gif"
    elif lower_path.endswith(".png"):
        media_type = "image/png"
    elif lower_path.endswith(".zip"):
        media_type = "application/zip"
    elif lower_path.endswith(".mp3"):
        media_type = "audio/mpeg"
    else:
        media_type = "audio/wav"
    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=os.path.basename(file_path),
    )


@app.post("/api/v1/audio/tts", response_model=JobResponse)
async def text_to_speech(req: TTSRequest, background_tasks: BackgroundTasks):
    """Generate text-to-speech audio."""
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")

    job_id = _create_job("tts", req.model_dump())
    thread = threading.Thread(target=_run_tts, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/audio/sfx", response_model=JobResponse)
async def generate_sfx(req: SFXRequest, background_tasks: BackgroundTasks):
    """Generate a procedural sound effect (rain, thunder, etc.) as a .wav file."""
    job_id = _create_job("sfx", req.model_dump())
    thread = threading.Thread(target=_run_sfx, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.get("/api/v1/audio/voices")
async def audio_voices():
    """Catalog of TTS voices and personas for the UI's TTS panel."""
    from audio_studio import list_personas, list_piper_voices
    return {"personas": list_personas(), "voices": list_piper_voices()}


# ---- Voice isolation + normalize: file upload (multipart) ----------------

UPLOADS_DIR = os.path.join(OUTPUT_DIR, "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)
app.mount("/static/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")


# Per-file upload ceiling. Overridable at runtime with the env var
# STUDIOLITE_MAX_UPLOAD_MB - set to 0 to disable the cap (not recommended
# on any host with a public network face). 2 GiB fits every reasonable
# short-film source clip and keeps a single malicious upload from filling
# the disk.
_MAX_UPLOAD_BYTES = int(os.environ.get(
    "STUDIOLITE_MAX_UPLOAD_MB", "2048")) * 1024 * 1024

# Whitelist of allowed extension → (leading magic bytes) mappings. The
# magic-byte check catches the common trick of renaming an arbitrary
# payload to .mp4. It is not a full media validator - the downstream
# ffprobe/ffmpeg call is the real gate - but it rejects the obvious
# junk before we spend disk on it. Video uses a broad "starts with any
# of these prefixes" check because container flavors (ISOM, MP42, QT...)
# differ by 4 bytes; audio uses stricter fixed prefixes.
_ALLOWED_UPLOAD_MAGIC: Dict[str, tuple[bytes, ...]] = {
    # Video containers: MP4/MOV share `ftyp` at offset 4; MKV starts with
    # EBML header; WebM is EBML too; AVI starts with RIFF...AVI .
    ".mp4":  (b"ftyp", b"free", b"mdat"),
    ".mov":  (b"ftyp", b"moov", b"free"),
    ".avi":  (b"RIFF",),
    ".mkv":  (b"\x1a\x45\xdf\xa3",),
    ".webm": (b"\x1a\x45\xdf\xa3",),
    # Audio.
    ".mp3":  (b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"),
    ".wav":  (b"RIFF",),
    ".m4a":  (b"ftyp",),
    ".aac":  (b"\xff\xf1", b"\xff\xf9", b"ADIF"),
    ".flac": (b"fLaC",),
    ".ogg":  (b"OggS",),
    # Images.
    ".png":  (b"\x89PNG\r\n\x1a\n",),
    ".jpg":  (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".webp": (b"RIFF",),
    ".gif":  (b"GIF87a", b"GIF89a"),
}

# Sanitize filename component: strip any path separators, control chars,
# and keep the last extension. Prevents ../ escapes or NUL smuggling.
_UNSAFE_FILENAME_RE = None


def _sanitize_filename(name: str, default: str = "input.bin") -> str:
    global _UNSAFE_FILENAME_RE
    if _UNSAFE_FILENAME_RE is None:
        import re
        _UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
    base = os.path.basename(name or default).strip() or default
    # Drop any embedded null bytes and trim to a reasonable length.
    base = base.replace("\x00", "")[:120]
    return _UNSAFE_FILENAME_RE.sub("_", base) or default


def _magic_bytes_for(ext: str) -> tuple[bytes, ...]:
    return _ALLOWED_UPLOAD_MAGIC.get(ext.lower(), tuple())


def _save_upload(file: UploadFile, prefix: str,
                  allowed_exts: Optional[set[str]] = None,
                  max_bytes: Optional[int] = None) -> str:
    """Stream an UploadFile to disk with hard size and content checks.

- `allowed_exts`: e.g. {".mp4", ".mkv"}. Enforced against the sanitized
      filename's extension. Also drives the magic-byte lookup.
- `max_bytes`: per-file cap. Defaults to _MAX_UPLOAD_BYTES.

    Reads in 1 MiB chunks so the request never lives in RAM in full,
    kills the write if the cap is breached, and deletes the partial
    file before raising so the disk stays clean."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    if allowed_exts is not None and ext not in allowed_exts:
        raise HTTPException(
            status_code=415,
            detail=f"Extension {ext!r} not allowed. Accepted: {sorted(allowed_exts)}",
        )
    safe_name = _sanitize_filename(file.filename or f"input{ext}")
    dest = os.path.join(UPLOADS_DIR, f"{prefix}_{uuid.uuid4().hex[:8]}_{safe_name}")
    cap = max_bytes if max_bytes is not None else _MAX_UPLOAD_BYTES
    if cap == 0:
        cap = float("inf")  # explicitly disabled

    magic = _magic_bytes_for(ext)
    header = b""
    written = 0
    try:
        with open(dest, "wb") as f:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if cap != float("inf") and written > cap:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeded {cap/(1024*1024):.0f} MiB cap.",
                    )
                if magic and len(header) < 16:
                    header += chunk[: 16 - len(header)]
                    if len(header) >= min(16, len(magic[0])):
                        # Check any-of-magic-prefixes match. For ISO-BMFF
                        # containers (mp4/mov/m4a) the magic sits at
                        # offset 4 not 0, so we scan the first 16 bytes.
                        head16 = header[:16]
                        if not any(m in head16 or head16.startswith(m) for m in magic):
                            raise HTTPException(
                                status_code=415,
                                detail=f"File content does not look like a valid {ext} file.",
                            )
                f.write(chunk)
    except HTTPException:
        try:
            os.remove(dest)
        except OSError:
            pass
        raise
    finally:
        file.file.close()
    return dest


_ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
_ALLOWED_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
_ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


@app.post("/api/v1/edit/upload")
async def edit_upload(file: UploadFile = File(...)):
    """Upload a video for edit utility endpoints."""
    saved = _save_upload(file, prefix="edit",
                         allowed_exts=_ALLOWED_VIDEO_EXTS)
    return {
        "video_path": saved,
        "filename": os.path.basename(saved),
        "size_bytes": os.path.getsize(saved),
    }


@app.post("/api/v1/edit/upload-audio")
async def edit_upload_audio(file: UploadFile = File(...)):
    """Upload an audio file for edit utility endpoints."""
    saved = _save_upload(file, prefix="edit_audio",
                         allowed_exts=_ALLOWED_AUDIO_EXTS)
    return {
        "audio_path": saved,
        "filename": os.path.basename(saved),
        "size_bytes": os.path.getsize(saved),
    }


def _run_isolate(job_id: str, input_path: str):
    try:
        _update_job(job_id, status="running", message="Separating vocals from background...")
        from audio_studio import isolate_voice

        result = isolate_voice(input_path)
        if "error" in result:
            raise RuntimeError(result["error"])

        # The output_path key in download_result expects audio_path; expose
        # the vocals there for backward-compat, plus full URLs for both stems.
        vocals = result.get("vocals")
        background = result.get("background")
        method = result.get("method", "ffmpeg_filter")

        # Move outputs under uploads dir so they can be served via static mount.
        def _to_static(path: str, label: str) -> str:
            if not path or not os.path.isfile(path):
                return ""
            name = f"{label}_{job_id}.wav"
            target = os.path.join(UPLOADS_DIR, name)
            try:
                import shutil
                shutil.move(path, target)
            except Exception:
                target = path
            return target

        vocals_path = _to_static(vocals, "vocals") if vocals else ""
        bg_path = _to_static(background, "background") if background else ""

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Voice isolation complete ({method}).",
            result={
                "audio_path": vocals_path or bg_path,
                "vocals_path": vocals_path,
                "background_path": bg_path,
                "vocals_url": f"/static/uploads/{os.path.basename(vocals_path)}" if vocals_path else "",
                "background_url": f"/static/uploads/{os.path.basename(bg_path)}" if bg_path else "",
                "method": method,
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Isolate failed: {exc}")
    finally:
        # Clean up upload after processing
        try:
            if os.path.isfile(input_path):
                os.remove(input_path)
        except OSError:
            pass


def _run_normalize(job_id: str, input_path: str, target_db: float):
    try:
        _update_job(job_id, status="running", message=f"Normalizing to {target_db:.1f} dB...")
        from audio_studio import normalize_audio

        out_name = f"normalized_{job_id}.wav"
        target_path = os.path.join(UPLOADS_DIR, out_name)
        normalize_audio(input_path, output_path=target_path, target_db=target_db)

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Normalize complete.",
            result={
                "audio_path": target_path,
                "audio_url": f"/static/uploads/{out_name}",
                "target_db": target_db,
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Normalize failed: {exc}")
    finally:
        try:
            if os.path.isfile(input_path):
                os.remove(input_path)
        except OSError:
            pass


@app.post("/api/v1/audio/isolate", response_model=JobResponse)
async def audio_isolate(file: UploadFile = File(...)):
    """Separate vocals from background. Accepts any audio/video file."""
    saved = _save_upload(file, prefix="iso")
    job_id = _create_job("isolate", {"filename": file.filename})
    thread = threading.Thread(target=_run_isolate, args=(job_id, saved), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/audio/normalize", response_model=JobResponse)
async def audio_normalize(file: UploadFile = File(...), target_db: float = -3.0):
    """Normalize an audio file to a target dB level. Accepts any audio/video file."""
    target_db = max(-30.0, min(0.0, float(target_db)))
    saved = _save_upload(file, prefix="norm")
    job_id = _create_job("normalize", {"filename": file.filename, "target_db": target_db})
    thread = threading.Thread(target=_run_normalize, args=(job_id, saved, target_db), daemon=True)
    thread.start()
    return _job_response(job_id)


# ---- Audio effects: denoise + equalizer + background music -----------------


def _run_denoise(job_id: str, input_path: str, style):
    try:
        _update_job(job_id, status="running", message=f"Denoising ({style.method})...")
        from audio_effects import denoise_audio
        ext = "mp3" if style.output_format == "mp3" else "wav"
        out_name = f"denoised_{job_id}.{ext}"
        target_path = os.path.join(UPLOADS_DIR, out_name)
        res = denoise_audio(input_path, target_path, style=style)
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or "Denoise failed")
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Denoise complete.",
            result={
                "audio_path": target_path,
                "audio_url": f"/static/uploads/{out_name}",
                "backend": res.get("backend"),
                "method": style.method,
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Denoise failed: {exc}")
    finally:
        try:
            if os.path.isfile(input_path):
                os.remove(input_path)
        except OSError:
            pass


@app.post("/api/v1/audio/denoise", response_model=JobResponse)
async def audio_denoise(
    file: UploadFile = File(...),
    method: str = "afftdn",
    noise_reduction_db: float = -25.0,
    noise_floor_db: float = -40.0,
    smoothing: float = 0.002,
    output_format: str = "wav",
):
    """Reduce background noise with ``afftdn`` (FFT) or ``anlmdn`` (NLM)."""
    from audio_effects import DenoiseStyle
    style = DenoiseStyle(
        method=method if method in ("afftdn", "anlmdn") else "afftdn",
        noise_reduction_db=float(noise_reduction_db),
        noise_floor_db=float(noise_floor_db),
        smoothing=float(smoothing),
        output_format=output_format if output_format in ("wav", "mp3") else "wav",
    )
    saved = _save_upload(file, prefix="dn")
    job_id = _create_job("denoise", {"filename": file.filename, "method": style.method})
    thread = threading.Thread(target=_run_denoise, args=(job_id, saved, style), daemon=True)
    thread.start()
    return _job_response(job_id)


def _run_equalizer(job_id: str, input_path: str, style):
    try:
        _update_job(job_id, status="running", message=f"Equalizing ({style.preset})...")
        from audio_effects import equalize_audio
        ext = "mp3" if style.output_format == "mp3" else "wav"
        out_name = f"eq_{job_id}.{ext}"
        target_path = os.path.join(UPLOADS_DIR, out_name)
        res = equalize_audio(input_path, target_path, style=style)
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or "Equalizer failed")
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Equalizer complete.",
            result={
                "audio_path": target_path,
                "audio_url": f"/static/uploads/{out_name}",
                "backend": res.get("backend"),
                "preset": style.preset,
                "bands_hz": res.get("bands_hz"),
                "gains_db": res.get("gains_db"),
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Equalizer failed: {exc}")
    finally:
        try:
            if os.path.isfile(input_path):
                os.remove(input_path)
        except OSError:
            pass


@app.post("/api/v1/audio/equalizer", response_model=JobResponse)
async def audio_equalizer(
    file: UploadFile = File(...),
    preset: str = "flat",
    gains_csv: str = "",
    output_format: str = "wav",
):
    """Apply a 10-band graphic equalizer. ``preset`` or ``gains_csv`` (10
    comma-separated dB values, -18..+18) selects the curve."""
    from audio_effects import EqStyle
    gains: list = []
    if gains_csv:
        try:
            gains = [float(x) for x in gains_csv.split(",") if x.strip()]
        except ValueError:
            gains = []
    style = EqStyle(
        preset=preset or "flat",
        gains_db=gains,
        output_format=output_format if output_format in ("wav", "mp3") else "wav",
    )
    saved = _save_upload(file, prefix="eq")
    job_id = _create_job("equalizer", {"filename": file.filename, "preset": style.preset})
    thread = threading.Thread(target=_run_equalizer, args=(job_id, saved, style), daemon=True)
    thread.start()
    return _job_response(job_id)


def _run_background_music(job_id: str, voice_path: str, music_path: str, style):
    try:
        _update_job(job_id, status="running", message="Mixing background music...")
        from audio_effects import mix_background_music
        ext = "mp3" if style.output_format == "mp3" else "wav"
        out_name = f"bgmix_{job_id}.{ext}"
        target_path = os.path.join(UPLOADS_DIR, out_name)
        res = mix_background_music(voice_path, music_path, target_path, style=style)
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or "Mix failed")
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Background music mix complete.",
            result={
                "audio_path": target_path,
                "audio_url": f"/static/uploads/{out_name}",
                "backend": res.get("backend"),
                "duration": res.get("duration"),
            },
        )
    except Exception as exc:
        _update_job(job_id, status="failed", error=str(exc), message=f"Mix failed: {exc}")
    finally:
        for p in (voice_path, music_path):
            try:
                if p and os.path.isfile(p):
                    os.remove(p)
            except OSError:
                pass


@app.post("/api/v1/audio/background-music", response_model=JobResponse)
async def audio_background_music(
    voice: UploadFile = File(...),
    music: UploadFile = File(...),
    music_volume: float = 0.3,
    voice_volume: float = 1.0,
    duck: bool = True,
    duck_threshold: float = 0.05,
    duck_ratio: float = 8.0,
    fade_in: float = 1.0,
    fade_out: float = 2.0,
    loop_music: bool = True,
    output_format: str = "wav",
):
    """Mix a music bed under a voice/dialog track. Optional sidechain
    ducking dips the music when the voice is present."""
    from audio_effects import BackgroundMusicStyle
    style = BackgroundMusicStyle(
        music_volume=float(music_volume),
        voice_volume=float(voice_volume),
        duck=bool(duck),
        duck_threshold=float(duck_threshold),
        duck_ratio=float(duck_ratio),
        fade_in=float(fade_in),
        fade_out=float(fade_out),
        loop_music=bool(loop_music),
        output_format=output_format if output_format in ("wav", "mp3") else "wav",
    )
    voice_saved = _save_upload(voice, prefix="bgv")
    music_saved = _save_upload(music, prefix="bgm")
    job_id = _create_job("background_music", {
        "voice_filename": voice.filename,
        "music_filename": music.filename,
        "duck": style.duck,
    })
    thread = threading.Thread(
        target=_run_background_music,
        args=(job_id, voice_saved, music_saved, style),
        daemon=True,
    )
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/trim", response_model=JobResponse)
async def trim_video(req: TrimRequest, background_tasks: BackgroundTasks):
    """Trim a video to a specific time range."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")

    job_id = _create_job("trim", req.model_dump())
    thread = threading.Thread(target=_run_trim, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/merge", response_model=JobResponse)
async def merge_videos(req: MergeRequest, background_tasks: BackgroundTasks):
    """Merge/concatenate multiple videos."""
    if len(req.video_paths) < 2:
        raise HTTPException(status_code=422, detail="At least 2 video paths are required")
    for p in req.video_paths:
        if not os.path.isfile(p):
            raise HTTPException(status_code=422, detail=f"Video file not found: {p}")

    job_id = _create_job("merge", req.model_dump())
    thread = threading.Thread(target=_run_merge, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/upscale", response_model=JobResponse)
async def upscale_video(req: UpscaleRequest, background_tasks: BackgroundTasks):
    """Upscale video resolution."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")

    job_id = _create_job("upscale", req.model_dump())
    thread = threading.Thread(target=_run_upscale, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/extract-audio", response_model=JobResponse)
async def edit_extract_audio(req: ExtractAudioRequest):
    """Extract a video's audio track as WAV or MP3."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("extract_audio", req.model_dump())
    thread = threading.Thread(target=_run_extract_audio, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/caption", response_model=JobResponse)
async def edit_caption(req: CaptionRequest):
    """Burn captions into a video. If `srt_path` is omitted the audio
    is transcribed via faster-whisper and the resulting SRT is both
    saved alongside the output and reported in the job result."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422,
                            detail=f"Video file not found: {req.video_path}")
    if req.srt_path and not os.path.isfile(req.srt_path):
        raise HTTPException(status_code=422,
                            detail=f"SRT not found: {req.srt_path}")
    job_id = _create_job("caption", req.model_dump())
    thread = threading.Thread(target=_run_caption, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/remove-audio", response_model=JobResponse)
async def edit_remove_audio(req: VideoPathRequest):
    """Remove the audio track from a video."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("remove_audio", req.model_dump())
    thread = threading.Thread(target=_run_remove_audio, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/compress", response_model=JobResponse)
async def edit_compress(req: CompressRequest):
    """Compress video using a quality preset."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("compress", req.model_dump())
    thread = threading.Thread(target=_run_compress, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/rotate-flip", response_model=JobResponse)
async def edit_rotate_flip(req: RotateFlipRequest):
    """Rotate and/or flip video orientation."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("rotate_flip", req.model_dump())
    thread = threading.Thread(target=_run_rotate_flip, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


class KeyframeAnimateRequest(BaseModel):
    start_image_path: str
    end_image_path: str
    frames: int = Field(default=30, ge=6, le=240)
    fps: int = Field(default=24, ge=6, le=60)
    easing: str = Field(default="ease_in_out")
    # `blend` is the only method the plain ffmpeg backend can do. `i2v`
    # would route to a diffusion pipeline (not wired here - the UI shows
    # it as "requires GPU", and the panel disables it when it's absent).
    method: str = Field(default="blend")


def _run_keyframe_animate(job_id: str, req: KeyframeAnimateRequest):
    """Alpha-blend start_image → end_image into an mp4 of ``frames`` frames
    at ``fps`` fps. The easing curve is applied by mapping the linear
    frame index through an easing function and feeding the resulting
    alpha to ffmpeg's blend filter one frame at a time. On failure the
    job status flips to failed with the ffmpeg stderr tail."""
    import math
    import subprocess as _sp
    if _should_cancel(job_id):
        _update_job(job_id, status="cancelled", message="Cancelled before start.")
        return
    _update_job(job_id, status="running", message="Rendering blend…", progress=0.0)
    out_path = os.path.join(UPLOADS_DIR, f"keyframe_{uuid.uuid4().hex[:8]}.mp4")

    def _ease(t: float, kind: str) -> float:
        # Standard easing curves. `t` is 0..1.
        if kind == "linear":
            return t
        if kind == "ease_in":
            return t * t
        if kind == "ease_out":
            return 1 - (1 - t) * (1 - t)
        if kind == "ease_in_out":
            return 3 * t * t - 2 * t * t * t
        if kind == "bounce":
            # Cheap bounce approximation.
            return 1 - abs(math.cos(t * math.pi)) * (1 - t)
        return t

    try:
        # We render the sequence in a single ffmpeg call: two image
        # inputs looped, and a `blend` filter whose `all_expr` uses
        # a keyframe-count-based alpha so we don't have to spawn one
        # process per frame. This keeps the runtime bounded even for
        # a 240-frame max.
        n = int(req.frames)
        fps = int(req.fps)
        # Build a piecewise expression that varies alpha per output
        # frame index N; easing is precomputed into a small LUT so the
        # ffmpeg expression stays readable.
        lut = [_ease(i / max(1, n - 1), req.easing) for i in range(n)]
        # Emit alpha as: alpha(N) = lut[N] evaluated via `if` chain.
        # Ffmpeg's expression can't index arrays cleanly, but a
        # ``lerp(A,B,N/(n-1))`` shape produces the linear case and
        # covers 99% of user intent. For the actual easing we render
        # to individual frames via a small python loop then concat - 
        # much simpler and lets us report progress accurately.
        import tempfile
        from PIL import Image
        start_img = Image.open(req.start_image_path).convert("RGBA")
        end_img = Image.open(req.end_image_path).convert("RGBA")
        # Resize both to the smaller of the two so blending has a
        # consistent surface.
        w = min(start_img.size[0], end_img.size[0])
        h = min(start_img.size[1], end_img.size[1])
        # Fold to even dims - libx264 refuses odd width/height.
        w -= w % 2
        h -= h % 2
        start_img = start_img.resize((w, h))
        end_img = end_img.resize((w, h))
        with tempfile.TemporaryDirectory(prefix="kf_") as tmp:
            for i in range(n):
                if _should_cancel(job_id):
                    _update_job(job_id, status="cancelled",
                                message="Cancelled mid-render.")
                    return
                a = lut[i]
                frame = Image.blend(start_img, end_img, a)
                frame.convert("RGB").save(
                    os.path.join(tmp, f"f_{i:05d}.png"), "PNG",
                )
                if i % max(1, n // 20) == 0:
                    _update_job(job_id, progress=i / n,
                                message=f"Blending frame {i}/{n}")
            cmd = [
                "ffmpeg", "-y",
                "-framerate", str(fps),
                "-i", os.path.join(tmp, "f_%05d.png"),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p",
                out_path,
            ]
            proc = _sp.Popen(cmd, stdout=_sp.PIPE, stderr=_sp.PIPE)
            _register_subprocess(job_id, proc)
            _, err = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError((err or b"").decode("utf-8", "replace")[-400:])
        _update_job(
            job_id,
            status="completed",
            progress=1.0,
            message=f"Wrote {out_path}",
            result={"video_path": out_path, "frames": n, "fps": fps},
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("keyframe animate failed")
        _update_job(job_id, status="failed", error=str(e))
    finally:
        _clear_subprocesses(job_id)


@register_job_runner("keyframe_animate")
def _keyframe_animate_runner(job_id: str, params: dict) -> None:
    """Retry-friendly entry point. Reconstructs the request from the
    stored params dict and dispatches into the same worker."""
    req = KeyframeAnimateRequest(**params)
    _run_keyframe_animate(job_id, req)


@register_job_runner("timeline_render")
def _timeline_render_runner(job_id: str, params: dict) -> None:
    req = TimelineRenderRequest(**params)
    _run_timeline_render(job_id, req)


@app.post("/api/v1/edit/timeline-render", response_model=JobResponse)
async def edit_timeline_render(req: TimelineRenderRequest):
    """Render a flat timeline of clips into a single mp4/mov with the
    chosen codec/quality preset. Adds the free-tier watermark unless the
    installed license grants ``watermark_removal`` or is Pro/Studio."""
    if not req.clips:
        raise HTTPException(status_code=422, detail="Timeline has no clips.")
    for spec in req.clips:
        if not os.path.isfile(spec.video_path):
            raise HTTPException(status_code=422,
                                detail=f"Clip not found: {spec.video_path}")
    job_id = _create_job("timeline_render", req.model_dump())
    threading.Thread(target=_run_timeline_render, args=(job_id, req),
                     daemon=True).start()
    return _job_response(job_id)


# --- Batch render --------------------------------------------------------
# A batch is a lightweight wrapper around N timeline_render jobs. The
# individual jobs still show up in the Jobs panel and honor cancel/retry
# on their own; the batch record aggregates their status so a "render
# 12 shots overnight" workflow has one thing to watch instead of twelve.

class BatchRenderItem(BaseModel):
    name: Optional[str] = None
    render: TimelineRenderRequest


class BatchRenderRequest(BaseModel):
    name: Optional[str] = None
    items: List[BatchRenderItem]


_batches: Dict[str, Dict] = {}
_batches_lock = threading.Lock()


def _batch_status(batch_id: str) -> Optional[Dict]:
    """Snapshot of a batch: aggregate counts + per-item job status. Reads
    the live job dict so cancel/retry on individual items reflects here
    without a separate write path."""
    with _batches_lock:
        batch = _batches.get(batch_id)
        if batch is None:
            return None
        items_snapshot = list(batch["items"])
        name = batch["name"]
        created_at = batch["created_at"]

    counts = {"queued": 0, "running": 0, "completed": 0,
              "failed": 0, "cancelled": 0}
    resolved = []
    for it in items_snapshot:
        job = jobs.get(it["job_id"])
        status = (job or {}).get("status", "queued")
        counts[status] = counts.get(status, 0) + 1
        resolved.append({
            "job_id": it["job_id"],
            "name": it.get("name"),
            "status": status,
            "progress": (job or {}).get("progress", 0.0),
            "message": (job or {}).get("message", ""),
            "result": (job or {}).get("result"),
            "error": (job or {}).get("error"),
        })
    total = len(items_snapshot)
    done = counts["completed"] + counts["failed"] + counts["cancelled"]
    return {
        "batch_id": batch_id,
        "name": name,
        "created_at": created_at,
        "total": total,
        "done": done,
        "in_flight": total - done,
        "counts": counts,
        "items": resolved,
    }


@app.post("/api/v1/edit/batch-render")
async def edit_batch_render(req: BatchRenderRequest):
    """Queue a batch of timeline renders. Every clip in every item is
    validated up front - a batch that fails half-through with the other
    half already rendered is worse than one that fails at submit."""
    if not req.items:
        raise HTTPException(status_code=422, detail="Batch has no items.")
    for i, item in enumerate(req.items):
        if not item.render.clips:
            raise HTTPException(
                status_code=422,
                detail=f"Batch item {i}: timeline has no clips.")
        for spec in item.render.clips:
            if not os.path.isfile(spec.video_path):
                raise HTTPException(
                    status_code=422,
                    detail=f"Batch item {i}: clip not found: "
                           f"{spec.video_path}")

    batch_id = uuid.uuid4().hex[:12]
    items_meta = []
    for item in req.items:
        job_id = _create_job("timeline_render", item.render.model_dump())
        threading.Thread(target=_run_timeline_render,
                         args=(job_id, item.render), daemon=True).start()
        items_meta.append({"job_id": job_id, "name": item.name})
    with _batches_lock:
        _batches[batch_id] = {
            "name": req.name,
            "created_at": time.time(),
            "items": items_meta,
        }
    return _batch_status(batch_id)


@app.get("/api/v1/edit/batch-render/{batch_id}")
async def edit_batch_render_status(batch_id: str):
    status = _batch_status(batch_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Batch not found.")
    return status


@app.delete("/api/v1/edit/batch-render/{batch_id}")
async def edit_batch_render_cancel(batch_id: str):
    """Cancel every still-running item in the batch. Completed items
    stay completed. Idempotent."""
    with _batches_lock:
        batch = _batches.get(batch_id)
        items = list(batch["items"]) if batch else []
    if batch is None:
        raise HTTPException(status_code=404, detail="Batch not found.")
    cancelled = 0
    for it in items:
        event = _cancel_events.get(it["job_id"])
        if event and not event.is_set():
            event.set()
            cancelled += 1
    return {"batch_id": batch_id, "requested_cancel": cancelled}


@app.post("/api/v1/edit/keyframe-animate", response_model=JobResponse)
async def edit_keyframe_animate(req: KeyframeAnimateRequest):
    """Alpha-blend two keyframe images into an mp4 of N frames at ``fps``
    using the specified easing curve. Only the ``blend`` method is wired
    server-side today - GPU-backed I2V / frame-interpolation modes live
    in the video-gen stack and will be routed here when they land."""
    for path in (req.start_image_path, req.end_image_path):
        if not os.path.isfile(path):
            raise HTTPException(status_code=422, detail=f"Image not found: {path}")
    if req.method != "blend":
        raise HTTPException(
            status_code=400,
            detail=f"Method {req.method!r} not implemented on the server-side blend runner.",
        )
    job_id = _create_job("keyframe_animate", req.model_dump())
    threading.Thread(target=_run_keyframe_animate, args=(job_id, req), daemon=True).start()
    return _job_response(job_id)


@app.post("/api/v1/edit/reverse", response_model=JobResponse)
async def edit_reverse(req: ReverseRequest):
    """Reverse video playback, optionally including audio."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("reverse", req.model_dump())
    thread = threading.Thread(target=_run_reverse, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/loop", response_model=JobResponse)
async def edit_loop(req: LoopRequest):
    """Loop a video multiple times."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("loop", req.model_dump())
    thread = threading.Thread(target=_run_loop, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/stabilize", response_model=JobResponse)
async def edit_stabilize(req: StabilizeRequest):
    """Stabilize shaky footage using ffmpeg vidstab."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("stabilize", req.model_dump())
    thread = threading.Thread(target=_run_stabilize, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/color-correction", response_model=JobResponse)
async def edit_color_correction(req: ColorCorrectionRequest):
    """Adjust brightness, contrast, saturation, and hue."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("color_correction", req.model_dump())
    thread = threading.Thread(target=_run_color_correction, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/region-effect", response_model=JobResponse)
async def edit_region_effect(req: RegionEffectRequest):
    """Blur or pixelate a rectangular video region."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("region_effect", req.model_dump())
    thread = threading.Thread(target=_run_region_effect, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/picture-in-picture", response_model=JobResponse)
async def edit_picture_in_picture(req: PictureInPictureRequest):
    """Overlay one video on another."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    if not os.path.isfile(req.overlay_path):
        raise HTTPException(status_code=422, detail=f"Overlay video file not found: {req.overlay_path}")
    job_id = _create_job("picture_in_picture", req.model_dump())
    thread = threading.Thread(target=_run_picture_in_picture, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/background-music", response_model=JobResponse)
async def edit_background_music(req: BackgroundMusicRequest):
    """Mix or add background music to a video."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    if not os.path.isfile(req.audio_path):
        raise HTTPException(status_code=422, detail=f"Audio file not found: {req.audio_path}")
    job_id = _create_job("background_music", req.model_dump())
    thread = threading.Thread(target=_run_background_music, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/speed", response_model=JobResponse)
async def edit_speed(req: SpeedRequest):
    """Change video playback speed."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("speed", req.model_dump())
    thread = threading.Thread(target=_run_speed, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/gif", response_model=JobResponse)
async def edit_gif(req: GifRequest):
    """Convert a video segment to an animated GIF."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("gif", req.model_dump())
    thread = threading.Thread(target=_run_gif, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/thumbnail", response_model=JobResponse)
async def edit_thumbnail(req: ThumbnailRequest):
    """Extract a PNG thumbnail from a video timestamp."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("thumbnail", req.model_dump())
    thread = threading.Thread(target=_run_thumbnail, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/info")
async def edit_video_info(req: VideoInfoRequest):
    """Return ffprobe metadata for a video (duration, dims, codec, fps,
    audio sample rate, bitrate) synchronously. No job dispatched -
    probing is cheap enough to run in-request."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    import video_info as _vi
    return _vi.inspect_video(req.video_path)


@app.post("/api/v1/edit/scene-detect", response_model=JobResponse)
async def edit_scene_detect(req: SceneDetectRequest):
    """Detect scene cuts with ffmpeg's scdet filter and optionally pull
    one thumbnail per scene. 422 if the source doesn't exist on disk."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    job_id = _create_job("scene_detect", req.model_dump())
    thread = threading.Thread(target=_run_scene_detect, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


class SocialExportRequest(BaseModel):
    """One-click reshape of a finished video for Reels/Shorts/TikTok/etc."""
    video_path: str
    format_id: str = "reels"  # see video_formats.FORMAT_PRESETS
    fit_mode: str = "pad_blur"  # pad_blur, pad_black, crop, stretch
    subtitle_path: str = ""     # optional SRT/VTT to burn in
    normalize_loudness: bool = True
    max_duration_s: Optional[float] = Field(default=None, ge=1.0, le=600.0)
    caption_font_size_pct: float = Field(default=0.045, ge=0.015, le=0.12)
    # Optional upscale pre-pass before reshape. When enabled, the source is
    # resized by ``upscale_factor`` using the chosen backend first, then
    # reshaped - so a 480p generation can ship as crisp 1080p on the feed.
    upscale: bool = False
    upscale_factor: int = Field(default=2, ge=2, le=4)
    upscale_backend: str = "lanczos"  # "lanczos" | "realesrgan"


def _run_social_export(job_id: str, req: "SocialExportRequest"):
    """Background worker that reshapes a video for a social platform.

    Optional pre-pass: if ``upscale`` is enabled, run a lanczos or
    Real-ESRGAN upscale first. The reshape then runs against the upscaled
    intermediate so the final clip sits at the platform's native resolution.
    """
    try:
        _update_job(job_id, status="running", progress=5,
                    message=f"Preparing {req.format_id} export...")
        import social_export
        import video_formats
        preset = video_formats.resolve_format(req.format_id)
        out_name = f"social_{preset.id}_{job_id}.mp4"
        out_path = os.path.join(OUTPUT_DIR, out_name)

        source_path = req.video_path
        upscale_intermediate = None
        if req.upscale:
            backend = (req.upscale_backend or "lanczos").lower()
            _update_job(job_id, progress=8,
                        message=f"Upscale pre-pass: {backend} x{req.upscale_factor}...")
            upscale_intermediate = os.path.join(OUTPUT_DIR, f"social_upscale_{job_id}.mp4")
            try:
                if backend == "realesrgan":
                    from filmmaker.agents import upscale_file_realesrgan
                    result = upscale_file_realesrgan(
                        source_path, upscale_intermediate, scale=req.upscale_factor,
                    )
                    if not result.get("ok"):
                        raise RuntimeError(result.get("error") or "Real-ESRGAN failed")
                else:
                    from moviepy.editor import VideoFileClip
                    with VideoFileClip(source_path) as clip:
                        resized = clip.resize(
                            (int(clip.w * req.upscale_factor),
                             int(clip.h * req.upscale_factor)),
                        )
                        resized.write_videofile(
                            upscale_intermediate, codec="libx264",
                            audio_codec="aac" if resized.audio else None,
                            bitrate="8000k", logger=None,
                        )
                        resized.close()
                source_path = upscale_intermediate
                _update_job(job_id, progress=40, message="Upscale complete.")
            except Exception as ue:
                # Don't fail the whole job for a failed pre-pass - the reshape
                # still produces a usable output from the original source.
                logger.warning(f"social export upscale failed: {ue}")
                _update_job(job_id, progress=12,
                            message=f"Upscale skipped: {ue}. Reshaping original source.")
                source_path = req.video_path

        style = social_export.SocialExportStyle(
            format_id=req.format_id,
            fit_mode=req.fit_mode,
            subtitle_path=req.subtitle_path,
            normalize_loudness=req.normalize_loudness,
            max_duration_s=req.max_duration_s,
            caption_font_size_pct=req.caption_font_size_pct,
        )
        _update_job(job_id, progress=50,
                    message=f"Reshaping to {preset.width}x{preset.height} @ {preset.target_fps}fps...")
        summary = social_export.run_export(source_path, out_path, style)
        if not summary.get("ok"):
            _update_job(job_id, status="failed",
                        error=summary.get("stderr") or "ffmpeg export failed",
                        message="Social export failed")
            return

        # Clean up upscale intermediate once the final file is written.
        if upscale_intermediate and os.path.isfile(upscale_intermediate):
            try:
                os.remove(upscale_intermediate)
            except OSError:
                pass

        _update_job(
            job_id, status="completed", progress=100,
            message=f"{preset.label}: export ready",
            result={
                "output_path": summary["output_path"],
                "format": summary["format"],
                "download_url": f"/api/v1/download/video?path={out_path}",
            },
        )
    except Exception as e:
        _update_job(job_id, status="failed", error=str(e),
                    message=f"Social export failed: {e}")
        traceback.print_exc()


@app.post("/api/v1/export/social", response_model=JobResponse)
async def export_social(req: SocialExportRequest):
    """Reshape a finished video for a social platform: aspect, duration cap,
    LUFS normalization, optional burned captions, H.264 under the platform's
    bitrate ceiling. 422 up front on missing files or unknown format."""
    import video_formats
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video not found: {req.video_path}")
    if req.format_id not in video_formats.FORMAT_PRESETS:
        raise HTTPException(status_code=422, detail=f"Unknown format_id: {req.format_id}")
    if req.subtitle_path and not os.path.isfile(req.subtitle_path):
        raise HTTPException(status_code=422, detail=f"Subtitle file not found: {req.subtitle_path}")
    if req.fit_mode not in ("pad_blur", "pad_black", "crop", "stretch"):
        raise HTTPException(status_code=422, detail=f"Unknown fit_mode: {req.fit_mode}")
    job_id = _create_job("social_export", req.model_dump())
    thread = threading.Thread(target=_run_social_export, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/collage", response_model=JobResponse)
async def edit_collage(req: CollageRequest):
    """Tile two or more clips into a grid, split screen or PIP. 422s
    on the obvious misuses (too few clips for the picked layout, or a
    path that doesn't exist on disk) before the job queues."""
    from video_collage import LAYOUTS
    if req.layout not in LAYOUTS:
        raise HTTPException(status_code=422, detail=f"Unknown layout: {req.layout}")
    _cols, _rows, min_in, max_in = LAYOUTS[req.layout]
    if len(req.video_paths) < min_in:
        raise HTTPException(status_code=422,
                            detail=f"{req.layout} needs at least {min_in} clips")
    if len(req.video_paths) > max_in:
        raise HTTPException(status_code=422,
                            detail=f"{req.layout} accepts at most {max_in} clips")
    for p in req.video_paths:
        if not os.path.isfile(p):
            raise HTTPException(status_code=422, detail=f"Video file not found: {p}")
    job_id = _create_job("collage", req.model_dump())
    thread = threading.Thread(target=_run_collage, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/chroma-key", response_model=JobResponse)
async def edit_chroma_key(req: ChromaKeyRequest):
    """Remove a chroma-key color from a video. ``mode=transparent`` produces
    a VP9+alpha .webm; other modes composite over a color, image or video
    background. Up-front 422 catches the common input mistakes before the
    job queues so the user doesn't wait on a failure they'd have seen now."""
    if not os.path.isfile(req.video_path):
        raise HTTPException(status_code=422, detail=f"Video file not found: {req.video_path}")
    if req.mode in ("image", "video"):
        if not req.background_path or not os.path.isfile(req.background_path):
            raise HTTPException(
                status_code=422,
                detail=f"Background not found: {req.background_path}",
            )
    job_id = _create_job("chroma_key", req.model_dump())
    thread = threading.Thread(target=_run_chroma_key, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/edit/slideshow", response_model=JobResponse)
async def edit_slideshow(req: SlideshowRequest):
    """Assemble a slideshow mp4 from a list of images with optional
    transitions, Ken Burns motion and background music. Upfront validation
    catches the common misuses (no images, missing file on disk) with a
    422 instead of a job that fails a second later."""
    if not req.images:
        raise HTTPException(status_code=422, detail="At least one image is required.")
    for p in req.images:
        if not os.path.isfile(p):
            raise HTTPException(status_code=422, detail=f"Image not found: {p}")
    if req.audio_path and not os.path.isfile(req.audio_path):
        raise HTTPException(status_code=422, detail=f"Audio not found: {req.audio_path}")
    job_id = _create_job("slideshow", req.model_dump())
    thread = threading.Thread(target=_run_slideshow, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


# ---------------------------------------------------------------------------
# Scene Builder (Neural 3D Render) endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/scene/templates")
async def scene_templates():
    """List available 3D scene templates for the Scene Builder UI."""
    import blender_renderer as br
    return {"templates": br.list_templates()}


@app.post("/api/v1/scene/preview")
async def scene_preview(req: SceneRenderRequest):
    """Resolve scene_spec/template into a canonical SceneSpec dict for
    client-side Three.js preview. Does not run Blender or diffusers.
    """
    import blender_renderer as br
    if req.scene_spec:
        spec = br.SceneSpec.from_dict(req.scene_spec)
    elif req.template:
        spec = br.load_template(req.template, **req.template_overrides)
    else:
        raise HTTPException(status_code=422,
                            detail="scene_spec or template is required.")
    return {"scene_spec": spec.to_dict(), "num_frames": spec.num_frames}


@app.post("/api/v1/scene/render", response_model=JobResponse)
async def scene_render(req: SceneRenderRequest):
    """Kick off the full Neural 3D Render job."""
    import blender_renderer as br
    if not req.scene_spec and not req.template:
        raise HTTPException(status_code=422,
                            detail="scene_spec or template is required.")
    if req.template and req.template not in br.TEMPLATES:
        raise HTTPException(status_code=422,
                            detail=f"Unknown template '{req.template}'.")
    if req.style_ref_path and not os.path.isfile(req.style_ref_path):
        raise HTTPException(status_code=422,
                            detail=f"style_ref_path not found: {req.style_ref_path}")
    if req.temporal_mode not in ("per_frame", "animatediff"):
        raise HTTPException(status_code=422,
                            detail="temporal_mode must be 'per_frame' or 'animatediff'")
    job_id = _create_job("neural_render", req.model_dump())
    thread = threading.Thread(target=_run_neural_render, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.post("/api/v1/scene/storyboard", response_model=JobResponse)
async def scene_storyboard(req: StoryboardRequest):
    """Render a multi-scene reel. Each scene is a neural-render pass; the
    resulting mp4s are concatenated into one final file."""
    import blender_renderer as br
    if not req.scenes:
        raise HTTPException(status_code=422, detail="scenes must not be empty.")
    if len(req.scenes) > 12:
        raise HTTPException(status_code=422,
                            detail="at most 12 scenes per storyboard.")
    for i, s in enumerate(req.scenes):
        if s.template not in br.TEMPLATES:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown template '{s.template}' at scene index {i}."
            )
        if not s.prompt.strip():
            raise HTTPException(
                status_code=422,
                detail=f"Empty prompt at scene index {i}."
            )
    if req.temporal_mode not in ("per_frame", "animatediff"):
        raise HTTPException(status_code=422,
                            detail="temporal_mode must be 'per_frame' or 'animatediff'")
    job_id = _create_job("scene_storyboard", req.model_dump())
    thread = threading.Thread(target=_run_scene_storyboard, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


# ---------------------------------------------------------------------------
# Image Studio endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/images/catalog")
async def images_catalog():
    """Return everything the Images UI needs: providers, models, sizes, styles."""
    import imagegen
    return imagegen.catalog()


@app.post("/api/v1/images/enhance-prompt")
async def images_enhance_prompt(req: PromptEnhanceRequest):
    """Run a raw prompt through the LLM to enrich (expand) or compress (shorten).
    When ``image_path`` is set, BLIP captions the image first so the LLM is
    grounded in actual scene content (used by Edit / Variation / Inpaint).
    Always returns both an enhanced positive prompt AND a negative prompt.
    Surfaces LLM errors to the caller instead of silently echoing the input."""
    import imagegen
    try:
        result = imagegen.enhance_prompt(
            req.prompt,
            style=req.style,
            mode=req.mode,
            image_path=req.image_path,
            negative_prompt=req.negative_prompt,
        )
    except Exception as e:
        logger.exception("enhance-prompt failed")
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")
    return {
        "original": req.prompt,
        "enhanced": result.get("enhanced", ""),
        "negative": result.get("negative", ""),
        "image_caption": result.get("image_caption", ""),
        "mode": req.mode,
    }


@app.post("/api/v1/images/generate", response_model=JobResponse)
async def images_generate(req: ImageGenerateRequest):
    """Text-to-image. Returns a job; poll /api/v1/jobs/{id}."""
    job_id = _create_job("image_generate", req.model_dump())
    threading.Thread(target=_run_image_generate, args=(job_id, req), daemon=True).start()
    return _job_response(job_id)


@app.post("/api/v1/images/edit", response_model=JobResponse)
async def images_edit(req: ImageEditRequest):
    """Image-to-image: modify an existing image with a prompt."""
    if not os.path.isfile(req.image_path):
        raise HTTPException(status_code=422, detail=f"Image not found: {req.image_path}")
    job_id = _create_job("image_edit", req.model_dump())
    threading.Thread(target=_run_image_edit, args=(job_id, req), daemon=True).start()
    return _job_response(job_id)


@app.post("/api/v1/images/inpaint", response_model=JobResponse)
async def images_inpaint(req: ImageInpaintRequest):
    """Mask-based local edit. Mask: white = edit, black = keep."""
    if not os.path.isfile(req.image_path):
        raise HTTPException(status_code=422, detail=f"Image not found: {req.image_path}")
    if not os.path.isfile(req.mask_path):
        raise HTTPException(status_code=422, detail=f"Mask not found: {req.mask_path}")
    job_id = _create_job("image_inpaint", req.model_dump())
    threading.Thread(target=_run_image_inpaint, args=(job_id, req), daemon=True).start()
    return _job_response(job_id)


@app.post("/api/v1/images/variation", response_model=JobResponse)
async def images_variation(req: ImageVariationRequest):
    """\"More like this\" - low-strength img2img on the same prompt."""
    if not os.path.isfile(req.image_path):
        raise HTTPException(status_code=422, detail=f"Image not found: {req.image_path}")
    job_id = _create_job("image_variation", req.model_dump())
    threading.Thread(target=_run_image_variation, args=(job_id, req), daemon=True).start()
    return _job_response(job_id)


@app.post("/api/v1/images/upscale", response_model=JobResponse)
async def images_upscale(req: ImageUpscaleRequest):
    """Upscale 2x or 4x via Real-ESRGAN (if installed) or Lanczos."""
    if not os.path.isfile(req.image_path):
        raise HTTPException(status_code=422, detail=f"Image not found: {req.image_path}")
    job_id = _create_job("image_upscale", req.model_dump())
    threading.Thread(target=_run_image_upscale, args=(job_id, req), daemon=True).start()
    return _job_response(job_id)


@app.post("/api/v1/images/remove-bg", response_model=JobResponse)
async def images_remove_bg(req: ImageBgRemoveRequest):
    """Cut out subject; transparent PNG out. Requires rembg."""
    if not os.path.isfile(req.image_path):
        raise HTTPException(status_code=422, detail=f"Image not found: {req.image_path}")
    job_id = _create_job("image_remove_bg", req.model_dump())
    threading.Thread(target=_run_image_remove_bg, args=(job_id, req), daemon=True).start()
    return _job_response(job_id)


@app.post("/api/v1/images/upload")
async def images_upload(file: UploadFile = File(...)):
    """Upload an image so it can be referenced by image_path in subsequent calls.
    Uses the streaming/validated helper so a malicious file can't blow up
    RAM or masquerade under a benign extension."""
    ext = (os.path.splitext(file.filename or "")[1].lower() or ".png")
    if ext not in _ALLOWED_IMAGE_EXTS:
        raise HTTPException(status_code=415,
                            detail=f"Unsupported file type: {ext}. Allowed: {sorted(_ALLOWED_IMAGE_EXTS)}")
    safe_name = _sanitize_filename(file.filename or f"upload{ext}")
    out_path = os.path.join(IMAGES_DIR, f"upload_{uuid.uuid4().hex[:8]}_{safe_name}")
    magic = _magic_bytes_for(ext)
    header = b""
    written = 0
    cap = _MAX_UPLOAD_BYTES
    try:
        with open(out_path, "wb") as f:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if cap and written > cap:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeded {cap/(1024*1024):.0f} MiB cap.",
                    )
                if magic and len(header) < 16:
                    header += chunk[: 16 - len(header)]
                    if len(header) >= min(16, len(magic[0])):
                        if not any(m in header[:16] or header[:16].startswith(m) for m in magic):
                            raise HTTPException(status_code=415,
                                                detail=f"File content does not look like a valid {ext} image.")
                f.write(chunk)
    except HTTPException:
        try:
            os.remove(out_path)
        except OSError:
            pass
        raise
    finally:
        file.file.close()
    return {
        "image_path": out_path,
        "url": f"/static/images/{os.path.basename(out_path)}",
        "size_bytes": written,
    }


@app.get("/api/v1/images/history")
async def images_history(limit: int = 50):
    """Recent image generations on disk, newest first."""
    import imagegen
    items = imagegen.list_history(limit=limit)
    return {
        "images": [
            {**i, "url": f"/static/images/{i['filename']}"} for i in items
        ],
    }


@app.get("/api/v1/jobs")
async def list_jobs(limit: int = 20):
    """List recent jobs, newest first."""
    with _jobs_lock:
        sorted_jobs = sorted(jobs.items(), key=lambda x: x[1]["created_at"], reverse=True)
    result = []
    for job_id, job in sorted_jobs[:limit]:
        result.append(
            {
                "job_id": job_id,
                "kind": job["kind"],
                "status": job["status"],
                "progress": job["progress"],
                "message": job.get("message", ""),
                "created_at": job["created_at"],
                "elapsed": round(time.time() - job["created_at"], 2),
            }
        )
    return {"jobs": result, "total": len(jobs)}


# ---------------------------------------------------------------------------
# IP-Adapter endpoints
# ---------------------------------------------------------------------------

@app.get("/api/v1/ip-adapter/status")
async def ip_adapter_status():
    """Get IP-Adapter status and dependency check."""
    try:
        from ip_adapter import get_ip_adapter_manager
        manager = get_ip_adapter_manager()
        return manager.get_status()
    except ImportError:
        return {"enabled": False, "error": "ip_adapter module not found"}
    except Exception as e:
        return {"enabled": False, "error": str(e)}


@app.post("/api/v1/ip-adapter/upload-reference")
async def upload_reference_image(
    file: UploadFile = File(...),
    char_id: str = "main_subject",
):
    """Upload a character reference image for IP-Adapter."""
    ref_dir = os.path.join(OUTPUT_DIR, "ip_adapter_refs")
    os.makedirs(ref_dir, exist_ok=True)

    ext = os.path.splitext(file.filename or "ref.png")[1] or ".png"
    ref_path = os.path.join(ref_dir, f"{char_id}_{int(time.time())}{ext}")

    content = await file.read()
    with open(ref_path, "wb") as f:
        f.write(content)

    # Register with IP-Adapter manager
    try:
        from ip_adapter import get_ip_adapter_manager
        manager = get_ip_adapter_manager()
        manager.register_character(char_id, reference_images=[ref_path])
        manager.enable()
        return {
            "status": "ok",
            "char_id": char_id,
            "ref_path": ref_path,
            "message": f"Reference image registered for character '{char_id}'",
        }
    except Exception as e:
        return {"status": "ok", "ref_path": ref_path, "warning": f"Saved but registration failed: {e}"}


@app.post("/api/v1/ip-adapter/configure")
async def configure_ip_adapter(enabled: bool = True, strength: float = 0.6):
    """Enable/disable IP-Adapter and set strength."""
    try:
        from ip_adapter import get_ip_adapter_manager
        manager = get_ip_adapter_manager()
        if enabled:
            manager.enable(strength)
        else:
            manager.disable()
        return {"enabled": manager.enabled, "strength": manager.strength}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/ip-adapter/dependencies")
async def ip_adapter_dependencies():
    """Check which IP-Adapter dependencies are installed."""
    deps = {"insightface": False, "onnxruntime": False, "clip_vision": False, "diffusers": False, "cuda": False}
    try:
        import insightface
        deps["insightface"] = True
    except ImportError:
        pass
    try:
        import onnxruntime
        deps["onnxruntime"] = True
    except ImportError:
        pass
    try:
        from transformers import CLIPVisionModelWithProjection
        deps["clip_vision"] = True
    except ImportError:
        pass
    try:
        from diffusers import WanPipeline
        deps["diffusers"] = True
    except ImportError:
        pass
    import torch
    deps["cuda"] = torch.cuda.is_available()

    all_ok = all(deps.values())
    install_cmd = ""
    if not all_ok:
        missing = [k for k, v in deps.items() if not v and k not in ("cuda",)]
        pkg_map = {"insightface": "insightface", "onnxruntime": "onnxruntime-gpu", "clip_vision": "transformers", "diffusers": "diffusers"}
        install_cmd = "pip install " + " ".join(pkg_map.get(m, m) for m in missing)

    return {"dependencies": deps, "all_installed": all_ok, "install_command": install_cmd}


# ---------------------------------------------------------------------------
# Character Portrait Generation
# ---------------------------------------------------------------------------

class CharacterPortraitRequest(BaseModel):
    """Generate actual character reference images from description."""
    name: str
    description: str  # Brief traits like "30s woman, red hair, trench coat"
    visual_prompt: str = ""  # Detailed visual prompt (optional, auto-generated if empty)
    views: list[str] = ["front"]  # Which views to generate: front, three_quarter, side, back
    style: str = "photorealistic"  # photorealistic, anime, 3d_render
    register_ip_adapter: bool = True  # Auto-register as IP-Adapter reference


VIEW_PROMPT_TEMPLATES = {
    "front": "front view portrait, looking directly at camera, centered composition, studio lighting, neutral background",
    "three_quarter": "three-quarter view portrait, slightly turned to the side, elegant pose, studio lighting, neutral background",
    "side": "side profile view, facing left, clean silhouette visible, studio lighting, neutral background",
    "back": "back view, showing hair and outfit from behind, turned away from camera, studio lighting, neutral background",
}


def _build_character_prompt(name: str, description: str, visual_prompt: str, view: str, style: str) -> str:
    """Build a detailed image generation prompt for a character view."""
    base = visual_prompt if visual_prompt.strip() else description

    view_suffix = VIEW_PROMPT_TEMPLATES.get(view, VIEW_PROMPT_TEMPLATES["front"])

    style_map = {
        "photorealistic": "photorealistic, highly detailed skin texture, real person, professional photography, 8k, sharp focus",
        "anime": "anime style, cel shaded, clean lines, vibrant colors, detailed anime character design, high quality illustration",
        "3d_render": "3D rendered character, Pixar style, high quality 3D model, subsurface scattering, ambient occlusion, detailed textures",
    }
    style_suffix = style_map.get(style, style_map["photorealistic"])

    prompt = f"Character portrait of {name}: {base}, {view_suffix}, {style_suffix}, character reference sheet quality, consistent design"
    return prompt


def _run_character_portrait(job_id: str, req: CharacterPortraitRequest):
    """Generate character portrait images in background thread.

    Uses a shared seed across all views for consistency.
    Generates front view first, then uses it as IP-Adapter reference for other views.
    """
    try:
        _update_job(job_id, status="running", progress=5, message="Loading image generation model...")

        from reelforge import rf_generate_image, rf_load_sdxl_pipeline
        from PIL import Image as PILImage
        import shutil
        import random

        # Shared seed ensures same "identity" interpretation across views
        shared_seed = random.randint(0, 2**31)

        views = req.views or ["front"]
        total_views = len(views)
        generated_paths = {}

        # Always generate front view first (it becomes the reference for other views)
        if "front" in views and views[0] != "front":
            views.remove("front")
            views.insert(0, "front")

        front_image = None  # PIL Image of front view, used as IP-Adapter ref

        # Multi-view consistency: rely on shared seed (IP-Adapter download
        # for SDXL can hang for 10+ minutes, so skip it entirely)
        ip_adapter_loaded = False

        for i, view in enumerate(views):
            progress = 10 + (80 * i // total_views)
            _update_job(job_id, progress=progress, message=f"Generating {view} view ({i+1}/{total_views})...")

            prompt = _build_character_prompt(req.name, req.description, req.visual_prompt, view, req.style)

            # For non-front views, use front image as IP-Adapter reference
            ip_ref = None
            if i > 0 and front_image is not None and ip_adapter_loaded:
                ip_ref = front_image

            image_path = rf_generate_image(
                prompt=prompt,
                provider="sdxl_turbo",
                style=req.style,
                aspect_ratio="1:1",
                seed=shared_seed,
                ip_adapter_image=ip_ref,
            )

            # Save front view as reference for subsequent views
            if view == "front" and front_image is None:
                try:
                    front_image = PILImage.open(image_path).convert("RGB").resize((224, 224), PILImage.LANCZOS)
                except Exception:
                    pass

            # Move to character portraits directory
            safe_name = req.name.lower().replace(" ", "_")[:30]
            char_filename = f"{safe_name}_{view}_{uuid.uuid4().hex[:8]}.png"
            dest_path = os.path.join(CHAR_PORTRAITS_DIR, char_filename)
            shutil.move(image_path, dest_path)

            generated_paths[view] = {
                "path": dest_path,
                "filename": char_filename,
                "url": f"/static/portraits/{char_filename}",
            }

        # (IP-Adapter for SDXL multi-view skipped - download too slow;
        #  shared seed provides adequate cross-view consistency)

        # Register with IP-Adapter if requested
        ip_adapter_status = None
        if req.register_ip_adapter:
            try:
                from ip_adapter import get_ip_adapter_manager
                manager = get_ip_adapter_manager()
                ref_paths = [v["path"] for v in generated_paths.values()]
                safe_id = req.name.lower().replace(" ", "_")[:30]
                manager.register_character(safe_id, reference_images=ref_paths)
                manager.enable()
                ip_adapter_status = f"Registered {len(ref_paths)} reference(s) for IP-Adapter"
            except Exception as e:
                ip_adapter_status = f"Generated but IP-Adapter registration failed: {e}"

        # Persist to character library so Story Mode can auto-pull the
        # appearance text when a scene names this character without any
        # explicit CharacterDef in the request.
        try:
            import character_library
            front_url = ""
            if "front" in generated_paths:
                front_url = generated_paths["front"]["url"]
            elif generated_paths:
                front_url = next(iter(generated_paths.values())).get("url", "")
            # Prefer the detailed visual prompt as the appearance text when
            # supplied; fall back to the short description.
            appearance = (req.visual_prompt or req.description or "").strip()
            character_library.save_character(
                name=req.name,
                appearance=appearance,
                description=req.description or "",
                style=req.style or "photorealistic",
                portrait_url=front_url,
            )
        except Exception as e:
            logger.warning(f"Character library save failed for {req.name}: {e}")

        _update_job(
            job_id,
            status="completed",
            progress=100,
            message=f"Generated {total_views} character view(s) for {req.name}",
            result={
                "character_name": req.name,
                "portraits": generated_paths,
                "ip_adapter": ip_adapter_status,
            },
        )

    except Exception as e:
        _update_job(job_id, status="failed", error=str(e), message=f"Portrait generation failed: {e}")
        traceback.print_exc()


@app.post("/api/v1/characters/generate-portrait", response_model=JobResponse)
async def generate_character_portrait(req: CharacterPortraitRequest, background_tasks: BackgroundTasks):
    """Generate character reference portrait images using SDXL.

    Creates actual character images (front, side, 3/4 views) from text description.
    These are automatically registered as IP-Adapter references for consistency
    across movie scenes.
    """
    if not req.name.strip():
        raise HTTPException(status_code=422, detail="Character name is required")
    if not req.description.strip() and not req.visual_prompt.strip():
        raise HTTPException(status_code=422, detail="Either description or visual_prompt is required")

    job_id = _create_job("character_portrait", req.model_dump())
    thread = threading.Thread(target=_run_character_portrait, args=(job_id, req), daemon=True)
    thread.start()
    return _job_response(job_id)


@app.get("/api/v1/characters/portraits/{char_name}")
async def list_character_portraits(char_name: str):
    """List all generated portrait images for a character (use '_all' for all characters)."""
    portraits = []
    if os.path.isdir(CHAR_PORTRAITS_DIR):
        for f in sorted(os.listdir(CHAR_PORTRAITS_DIR)):
            if not f.endswith(".png"):
                continue
            # Filter by character name unless requesting all
            if char_name != "_all":
                safe_name = char_name.lower().replace(" ", "_")[:30]
                if not f.startswith(safe_name):
                    continue
            view = "unknown"
            for v in ["front", "three_quarter", "side", "back"]:
                if f"_{v}_" in f:
                    view = v
                    break
            portraits.append({
                "filename": f,
                "url": f"/static/portraits/{f}",
                "view": view,
            })
    return {"character": char_name, "portraits": portraits}


@app.get("/api/v1/characters/list")
async def list_characters():
    """List all characters that have generated portraits, grouped by name.
    Used by Story Mode to import characters from Character Studio."""
    characters = {}
    if os.path.isdir(CHAR_PORTRAITS_DIR):
        for f in sorted(os.listdir(CHAR_PORTRAITS_DIR)):
            if not f.endswith(".png"):
                continue
            # Extract character name from filename: "captain_wolf_front_abc123.png"
            # Views can have underscores (three_quarter), so match views first then extract name
            view = "front"
            char_key = None
            for v in ["three_quarter", "front", "side", "back"]:  # longest match first
                marker = f"_{v}_"
                if marker in f:
                    view = v
                    char_key = f[:f.index(marker)]
                    break
            if char_key is None:
                # No known view found, use filename minus last 2 parts (hash.png)
                parts = f.rsplit("_", 1)
                char_key = parts[0] if len(parts) >= 2 else f.replace(".png", "")

            if char_key not in characters:
                # Convert key back to display name: "captain_wolf" -> "Captain Wolf"
                display_name = " ".join(w.capitalize() for w in char_key.split("_"))
                characters[char_key] = {
                    "id": char_key,
                    "name": display_name,
                    "portraits": [],
                    "front_url": None,
                }
            characters[char_key]["portraits"].append({
                "filename": f,
                "url": f"/static/portraits/{f}",
                "view": view,
            })
            # Keep track of front view for thumbnail
            if view == "front" and not characters[char_key]["front_url"]:
                characters[char_key]["front_url"] = f"/static/portraits/{f}"

    # Also pull appearance info from IP-Adapter manager job history
    result = []
    for key, char in characters.items():
        # Try to find the original generation job for this character
        appearance = ""
        for job in jobs.values():
            if job.get("kind") == "character_portrait":
                params = job.get("params", {})
                if params.get("name", "").lower().replace(" ", "_")[:30] == key:
                    appearance = params.get("description", "")
                    if params.get("visual_prompt"):
                        appearance = params["visual_prompt"]
                    break
        char["appearance"] = appearance
        result.append(char)

    return {"characters": result}


# ---------------------------------------------------------------------------
# Logs (env-vars endpoints live in api/routers/env_vars.py)
# ---------------------------------------------------------------------------


@app.get("/api/v1/system/logs")
async def get_logs(lines: int = 100):
    """Get recent application logs."""
    log_file = os.path.join(OUTPUT_DIR, "videogen.log")
    log_lines = []
    if os.path.exists(log_file):
        try:
            with open(log_file, "r", encoding="utf-8", errors="replace") as f:
                all_lines = f.readlines()
                log_lines = all_lines[-lines:]
        except Exception:
            pass
    # Also get recent job status as pseudo-logs
    job_logs = []
    for jid, j in sorted(jobs.items(), key=lambda x: x[1].get("created_at", 0), reverse=True)[:20]:
        job_logs.append({
            "job_id": jid[:8],
            "kind": j.get("kind", ""),
            "status": j["status"],
            "progress": j["progress"],
            "message": j.get("message", ""),
            "error": j.get("error"),
            "elapsed": round(time.time() - j["created_at"], 1),
        })
    return {
        "log_lines": [l.rstrip() for l in log_lines],
        "log_file": log_file,
        "recent_jobs": job_logs,
    }


# ---------------------------------------------------------------------------
# Telemetry / diagnostics (opt-in, local-only - see filmmaker/telemetry.py)
# ---------------------------------------------------------------------------

# Telemetry endpoints live in api/routers/telemetry.py; license endpoints
# in api/routers/licensing.py. Both are wired in via app.include_router
# alongside health further up. Only endpoints still tangled with module-
# scoped state in this file (jobs, GPU probe, filesystem globals) remain
# inline; new work should go in api/routers/.


@app.post("/api/v1/system/hf-token-test")
async def test_hf_token(token: str):
    """Test a HuggingFace token and save it if valid."""
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        info = api.whoami()
        # Token works - save it
        os.environ["HF_TOKEN"] = token
        # Persist to .env
        env_file = os.path.join(ROOT_DIR, ".env")
        env_lines = []
        if os.path.exists(env_file):
            with open(env_file, "r", encoding="utf-8") as f:
                env_lines = f.readlines()
        found = False
        for i, line in enumerate(env_lines):
            if line.strip().startswith("HF_TOKEN="):
                env_lines[i] = f"HF_TOKEN={token}\n"
                found = True
                break
        if not found:
            env_lines.append(f"HF_TOKEN={token}\n")
        with open(env_file, "w", encoding="utf-8") as f:
            f.writelines(env_lines)
        return {"status": "ok", "user": info.get("name", "unknown"), "message": f"Token valid. Authenticated as {info.get('name', 'unknown')}."}
    except Exception as e:
        return {"status": "error", "message": f"Token invalid: {e}"}


# ---------------------------------------------------------------------------
# Live transcription (WebSocket)
# ---------------------------------------------------------------------------

@app.websocket("/api/v1/transcribe/live")
async def live_transcribe_ws(websocket: WebSocket):
    """
    Streaming transcription over WebSocket.

    Query params:
        session: client-supplied session id (also used for output filenames)
        model: whisper model size (tiny|base|small|medium|large-v2|large-v3)
        language: ISO 639-1 source language code, or omit for auto-detect
        translate: "1" to translate to English

    Wire protocol:
        Binary frames -> raw PCM int16 little-endian, mono, 16 kHz
        Text frame "stop" -> finalize and close
        Server sends JSON:
            {"type":"ready","session":...}
            {"type":"status","stage":"loading_model"|"model_ready",...}
            {"type":"final"|"partial","start":..,"end":..,"text":..}
            {"type":"complete","transcripts":{"txt":..,"srt":..,"json":..}}
            {"type":"error","message":..}
    """
    import asyncio

    if not await _ws_authorized(websocket):
        return
    # Accept before touching `transcriber`: its module-level faster_whisper
    # import takes ~5-10s cold and would block the event loop, so the
    # handshake (and any client retry) missed the UI's 8s connect timeout.
    await websocket.accept()
    qp = websocket.query_params
    session_id = qp.get("session") or str(uuid.uuid4())
    model_size = qp.get("model", "base")
    language = qp.get("language") or None
    translate = qp.get("translate") == "1"

    transcriber: Optional["LiveTranscriber"] = None
    model_ready = asyncio.Event()
    stop_event = asyncio.Event()
    audio_queue: "asyncio.Queue[bytes]" = asyncio.Queue(maxsize=200)

    async def receiver_task():
        """Pull frames off the WS as fast as possible so the OS buffer never fills."""
        try:
            while not stop_event.is_set():
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    stop_event.set()
                    break
                if msg.get("bytes") is not None:
                    try:
                        audio_queue.put_nowait(msg["bytes"])
                    except asyncio.QueueFull:
                        # Drop oldest if processor is way behind
                        try:
                            audio_queue.get_nowait()
                            audio_queue.put_nowait(msg["bytes"])
                        except Exception:
                            pass
                elif msg.get("text"):
                    cmd = msg["text"].strip().lower()
                    if cmd == "stop":
                        stop_event.set()
                        break
                    elif cmd == "ping":
                        try:
                            await websocket.send_json({"type": "pong"})
                        except Exception:
                            pass
        except WebSocketDisconnect:
            stop_event.set()

    async def processor_task():
        """Drain the audio queue, run decode in a thread so it never blocks the loop."""
        await model_ready.wait()
        # While recording: feed audio and run rolling decodes.
        while not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(audio_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            transcriber.feed_pcm16(chunk)
            # Drain any other queued chunks before deciding to decode
            while True:
                try:
                    extra = audio_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                transcriber.feed_pcm16(extra)
            result = await asyncio.to_thread(transcriber.maybe_decode)
            if result:
                for fs in result["final"]:
                    await websocket.send_json({"type": "final", **fs})
                for ps in result["partial"]:
                    await websocket.send_json({"type": "partial", **ps})
        # Once stop was signaled, feed any leftover audio into the buffer WITHOUT
        # running another rolling decode - flush() will handle the tail. Skipping
        # the extra decode pass keeps stop→complete under the client watchdog.
        while True:
            try:
                extra = audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            transcriber.feed_pcm16(extra)

    def _make_transcriber() -> "LiveTranscriber":
        from transcriber import LiveTranscriber
        return LiveTranscriber(
            session_id=session_id,
            transcripts_dir=TRANSCRIPTS_DIR,
            model_size=model_size,
            language=language,
            translate_to_english=translate,
        )

    try:
        transcriber = await asyncio.to_thread(_make_transcriber)
        await websocket.send_json({"type": "ready", "session": session_id, "device": transcriber.device})
        await websocket.send_json({"type": "status", "stage": "loading_model", "model": model_size})

        # Load the model in a thread so the event loop stays responsive.
        await asyncio.to_thread(transcriber._ensure_model)
        await websocket.send_json({"type": "status", "stage": "model_ready"})
        model_ready.set()

        recv = asyncio.create_task(receiver_task())
        proc = asyncio.create_task(processor_task())
        client_alive = True
        try:
            await asyncio.gather(recv, proc)
        except WebSocketDisconnect:
            client_alive = False
            stop_event.set()

        # Final flush, bounded so a stuck decode can't pin the socket.
        try:
            result = await asyncio.wait_for(asyncio.to_thread(transcriber.flush), timeout=20.0)
        except asyncio.TimeoutError:
            logger.warning("Live transcribe flush timed out; using already-persisted transcript.")
            result = None
        except Exception:
            logger.exception("Live transcribe flush failed")
            result = None

        if client_alive and result:
            for fs in result.get("final", []):
                try:
                    await websocket.send_json({"type": "final", **fs})
                except Exception:
                    client_alive = False
                    break

        urls = transcriber.transcript_urls(base_url="/static/transcripts")
        if client_alive:
            try:
                await websocket.send_json({"type": "complete", "transcripts": urls})
            except Exception:
                pass

    except WebSocketDisconnect:
        if transcriber:
            try:
                await asyncio.wait_for(asyncio.to_thread(transcriber.flush), timeout=20.0)
            except Exception:
                pass
    except Exception as e:
        logger.exception("Live transcribe error")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
        if transcriber:
            try:
                await asyncio.wait_for(asyncio.to_thread(transcriber.flush), timeout=20.0)
            except Exception:
                pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Live screen OCR (Screen Transcribe)
# ---------------------------------------------------------------------------

@app.get("/api/v1/screen/monitors")
async def screen_monitors():
    """List monitors available to the server for local screen capture."""
    from screen_ocr import enumerate_monitors
    return {"monitors": enumerate_monitors()}


# ---------------------------------------------------------------------------
# Local LLM post-processing (Restructure with LLM)
# ---------------------------------------------------------------------------

@app.get("/api/v1/llm/models")
async def llm_models(host: Optional[str] = None):
    """Probe an Ollama instance and return its installed models +
    the style presets the UI should expose.

    Query params:
        host - optional override (default: OLLAMA_HOST env, then http://localhost:11434)
    """
    from llm_filter import is_ollama_reachable, list_models, list_styles, OLLAMA_HOST, DEFAULT_MODEL, _resolve_host
    resolved = _resolve_host(host)
    reachable = is_ollama_reachable(resolved)
    return {
        "available": reachable,
        "host": resolved,
        "default_host": OLLAMA_HOST,
        "default_model": DEFAULT_MODEL,
        "models": list_models(resolved) if reachable else [],
        "styles": list_styles(),
    }


@app.post("/api/v1/screen/restructure")
async def screen_restructure(req: RestructureRequest):
    """Run the saved screen-transcript text through the chosen Ollama model
    with a style preset (or a custom prompt), then render Markdown / DOCX / PDF."""
    import asyncio
    from llm_filter import restructure
    from doc_writer import markdown_to_docx, markdown_to_pdf

    txt_path = os.path.join(SCREEN_TRANSCRIPTS_DIR, f"{req.session_id}.txt")
    if not os.path.isfile(txt_path):
        raise HTTPException(status_code=404, detail=f"session not found: {req.session_id}")
    with open(txt_path, encoding="utf-8") as f:
        raw = f.read()
    if not raw.strip():
        raise HTTPException(status_code=400, detail="session transcript is empty")

    try:
        result = await asyncio.to_thread(
            restructure,
            raw,
            model=req.model,
            style=req.style,
            custom_prompt=req.custom_prompt,
            temperature=req.temperature,
            host=req.host,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    md = result["markdown"]
    if not md.strip():
        raise HTTPException(status_code=502, detail="Model returned an empty response.")

    base = os.path.join(SCREEN_TRANSCRIPTS_DIR, f"{req.session_id}.restructured")
    md_path = base + ".md"
    docx_path = base + ".docx"
    pdf_path = base + ".pdf"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    title = req.title or f"Restructured: {req.session_id}"
    await asyncio.to_thread(markdown_to_docx, md, docx_path, title)
    await asyncio.to_thread(markdown_to_pdf, md, pdf_path, title)

    return {
        "markdown": md,
        "stats": {
            "input_chars": result["input_chars"],
            "output_chars": result["output_chars"],
            "elapsed_seconds": result["elapsed"],
        },
        "model": result["model"],
        "style": result["style"],
        "files": {
            "md": f"/static/screen_transcripts/{req.session_id}.restructured.md",
            "docx": f"/static/screen_transcripts/{req.session_id}.restructured.docx",
            "pdf": f"/static/screen_transcripts/{req.session_id}.restructured.pdf",
        },
    }


@app.websocket("/api/v1/screen/live")
async def live_screen_ws(websocket: WebSocket):
    """
    Streaming screen OCR over WebSocket.

    Query params:
        session - client session id (also used for output filenames)
        source - "browser" (default) or "local"
        confidence - float, OCR confidence floor (default 0.5)
        diff - int, perceptual-hash distance below which a frame is
                      treated as unchanged (default 4)
        monitor - int, mss monitor index when source=local (default 1)
        fps - float, capture rate when source=local (default 1.0)

    Wire protocol:
        Client (browser source):
            binary frames -> JPEG/PNG bytes
            text "stop"   -> finalize and close
        Client (local source):
            no binary frames needed - server samples on its own
            text "stop"   -> finalize and close

        Server -> client (JSON):
            {"type":"ready","session":...,"source":...}
            {"type":"status","stage":"loading_model"|"model_ready",...}
            {"type":"line","t":..,"text":..,"conf":..,"bbox":..}
            {"type":"frame","frame_skipped":bool,"reason":..,"phash_diff":..}
            {"type":"complete","transcripts":{...},"stats":{...}}
            {"type":"error","message":...}
    """
    import asyncio
    from screen_ocr import LiveScreenOCR, capture_local_jpeg

    if not await _ws_authorized(websocket):
        return
    await websocket.accept()
    qp = websocket.query_params
    session_id = qp.get("session") or str(uuid.uuid4())
    source = (qp.get("source") or "browser").lower()
    confidence = float(qp.get("confidence") or 0.6)
    diff = int(qp.get("diff") or 4)
    max_repeats = int(qp.get("max_repeats") or 2)
    drop_garbage = (qp.get("drop_garbage") or "1") != "0"
    monitor = int(qp.get("monitor") or 1)
    fps = float(qp.get("fps") or 1.0)
    fps = max(0.2, min(fps, 5.0))

    ocr: Optional["LiveScreenOCR"] = None
    stop_event = asyncio.Event()
    frame_queue: "asyncio.Queue[bytes]" = asyncio.Queue(maxsize=8)

    async def receiver_task():
        """Pull frames from the WS (browser source) or just watch for the
        stop signal (local source)."""
        try:
            while not stop_event.is_set():
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    stop_event.set()
                    break
                if source == "browser" and msg.get("bytes") is not None:
                    # Drop oldest if the processor can't keep up - we want the
                    # most recent screen state, not a backlog of stale frames.
                    try:
                        frame_queue.put_nowait(msg["bytes"])
                    except asyncio.QueueFull:
                        try:
                            frame_queue.get_nowait()
                            frame_queue.put_nowait(msg["bytes"])
                        except Exception:
                            pass
                elif msg.get("text"):
                    cmd = msg["text"].strip().lower()
                    if cmd == "stop":
                        stop_event.set()
                        break
                    elif cmd == "ping":
                        try:
                            await websocket.send_json({"type": "pong"})
                        except Exception:
                            pass
        except WebSocketDisconnect:
            stop_event.set()

    async def local_capture_task():
        """For source=local, sample the screen at `fps` and enqueue JPEGs."""
        interval = 1.0 / fps
        while not stop_event.is_set():
            try:
                jpeg = await asyncio.to_thread(capture_local_jpeg, monitor, None, 65)
                try:
                    frame_queue.put_nowait(jpeg)
                except asyncio.QueueFull:
                    try:
                        frame_queue.get_nowait()
                        frame_queue.put_nowait(jpeg)
                    except Exception:
                        pass
            except Exception as e:
                logger.warning(f"local screen capture failed: {e}")
                await websocket.send_json({"type": "error", "message": f"capture failed: {e}"})
                stop_event.set()
                return
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    async def processor_task():
        """Drain the frame queue and OCR each frame in a worker thread."""
        while not stop_event.is_set() or not frame_queue.empty():
            try:
                frame = await asyncio.wait_for(frame_queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            # Drop any older queued frames before OCR'ing - process the freshest one
            while True:
                try:
                    frame = frame_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            result = await asyncio.to_thread(ocr.process_frame, frame)
            if result.get("frame_skipped"):
                await websocket.send_json({
                    "type": "frame",
                    "frame_skipped": True,
                    "reason": result.get("reason"),
                    "phash_diff": result.get("phash_diff"),
                })
                continue
            for line in result.get("new_lines", []):
                await websocket.send_json({"type": "line", **line})
            await websocket.send_json({
                "type": "frame",
                "frame_skipped": False,
                "lines": len(result.get("new_lines", [])),
            })

    try:
        ocr = LiveScreenOCR(
            session_id=session_id,
            transcripts_dir=SCREEN_TRANSCRIPTS_DIR,
            confidence_floor=confidence,
            frame_diff_threshold=diff,
            max_repeats=max_repeats,
            drop_garbage=drop_garbage,
        )
        await websocket.send_json({
            "type": "ready",
            "session": session_id,
            "source": source,
            "device": ocr.device,
        })
        await websocket.send_json({"type": "status", "stage": "loading_model"})
        await asyncio.to_thread(ocr.ensure_engine)
        await websocket.send_json({"type": "status", "stage": "model_ready"})

        tasks = [
            asyncio.create_task(receiver_task()),
            asyncio.create_task(processor_task()),
        ]
        if source == "local":
            tasks.append(asyncio.create_task(local_capture_task()))
        await asyncio.gather(*tasks)

        flush_info = await asyncio.to_thread(ocr.flush)
        urls = ocr.transcript_urls(base_url="/static/screen_transcripts")
        await websocket.send_json({
            "type": "complete",
            "transcripts": urls,
            "stats": flush_info.get("stats", {}),
        })

    except WebSocketDisconnect:
        if ocr:
            try:
                await asyncio.to_thread(ocr.flush)
            except Exception:
                pass
    except Exception as e:
        logger.exception("Live screen OCR error")
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
        if ocr:
            try:
                await asyncio.to_thread(ocr.flush)
            except Exception:
                pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Offline video transcription: audio (whisper) + screen OCR, separately
# ---------------------------------------------------------------------------

def _ffmpeg_extract_frames(video_path: str, frames_dir: str, fps: float, max_width: int = 1280) -> int:
    """Sample frames from a video at the given fps using ffmpeg.

    Writes frame_000001.jpg, frame_000002.jpg, ... into frames_dir. Scales
    down so OCR doesn't waste cycles on 4K. Returns the number of frames
    written. Raises RuntimeError if ffmpeg fails."""
    import subprocess
    import glob
    os.makedirs(frames_dir, exist_ok=True)
    pattern = os.path.join(frames_dir, "frame_%06d.jpg")
    vf = f"fps={fps:g},scale='min({max_width},iw)':-2"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", video_path,
        "-vf", vf,
        "-q:v", "4",
        pattern,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {proc.stderr.decode('utf-8', 'replace')[:500]}")
    return len(glob.glob(os.path.join(frames_dir, "frame_*.jpg")))


def _video_probe_duration(video_path: str) -> Optional[float]:
    """Best-effort duration probe via ffprobe."""
    import subprocess
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20,
        )
        if out.returncode == 0:
            return float(out.stdout.decode("utf-8", "replace").strip())
    except Exception:
        pass
    return None


def _run_video_transcribe(
    job_id: str,
    video_path: str,
    audio_model: str,
    language: Optional[str],
    translate: bool,
    do_audio: bool,
    do_screen: bool,
    fps: float,
    confidence: float,
    drop_garbage: bool,
):
    """Background worker: produces an audio transcript and/or a screen OCR
    transcript from a single video file. Both outputs land in the existing
    static mounts under the session id, so the existing download URLs work."""
    import json as _json
    import glob
    import shutil

    session_id = f"video-{job_id[:8]}"
    duration = _video_probe_duration(video_path)
    audio_urls: Dict[str, str] = {}
    screen_urls: Dict[str, str] = {}

    try:
        _update_job(job_id, status="running", progress=2, message="Preparing video...")

        # --- Audio leg --------------------------------------------------
        if do_audio:
            from transcriber import Transcriber, TranscriptionConfig
            _update_job(job_id, progress=5, message="Loading whisper model...")
            cfg = TranscriptionConfig(
                model_size=audio_model,
                language=(language or None),
                translate_to_english=bool(translate),
            )
            tx = Transcriber(cfg)

            last_msg = {"v": ""}
            def _audio_progress(msg: str):
                # Coarse progress: whisper has no real % until segments come in.
                last_msg["v"] = msg
                _update_job(job_id, message=f"Audio: {msg}")

            result = tx.transcribe(video_path, progress_callback=_audio_progress)
            if not result.get("success"):
                raise RuntimeError(f"Audio transcription failed: {result.get('error')}")

            segments = result.get("segments") or []
            text = result.get("text") or ""

            txt_path = os.path.join(TRANSCRIPTS_DIR, f"{session_id}.txt")
            srt_path = os.path.join(TRANSCRIPTS_DIR, f"{session_id}.srt")
            json_path = os.path.join(TRANSCRIPTS_DIR, f"{session_id}.json")
            with open(txt_path, "w", encoding="utf-8") as fh:
                # One segment per line so the .txt is a readable transcript,
                # not a single long blob.
                for seg in segments:
                    line = (seg.get("text") or "").strip()
                    if line:
                        fh.write(line + "\n")
                if not segments and text:
                    fh.write(text)
            with open(srt_path, "w", encoding="utf-8") as fh:
                fh.write(tx.generate_srt(segments))
            with open(json_path, "w", encoding="utf-8") as fh:
                _json.dump({
                    "session": session_id,
                    "language": result.get("language"),
                    "segments": segments,
                }, fh, indent=2, ensure_ascii=False)

            audio_urls = {
                "txt": f"/static/transcripts/{session_id}.txt",
                "srt": f"/static/transcripts/{session_id}.srt",
                "json": f"/static/transcripts/{session_id}.json",
            }
            _update_job(
                job_id,
                progress=55 if do_screen else 95,
                message=f"Audio done: {len(segments)} segment(s).",
            )

        # --- Screen OCR leg --------------------------------------------
        if do_screen:
            from screen_ocr import LiveScreenOCR
            _update_job(job_id, message="Sampling video frames...")

            frames_dir = os.path.join(UPLOADS_DIR, f"frames_{job_id[:8]}")
            try:
                n_frames = _ffmpeg_extract_frames(video_path, frames_dir, fps=fps)
            except Exception as e:
                raise RuntimeError(f"Frame sampling failed: {e}")

            if n_frames == 0:
                _update_job(job_id, message="No frames extracted (silent / unreadable video?).")
            else:
                ocr = LiveScreenOCR(
                    session_id=session_id,
                    transcripts_dir=SCREEN_TRANSCRIPTS_DIR,
                    confidence_floor=confidence,
                    drop_garbage=drop_garbage,
                )
                ocr.ensure_engine()
                _update_job(job_id, message=f"OCRing {n_frames} frames at {fps:g} fps...")

                frame_paths = sorted(glob.glob(os.path.join(frames_dir, "frame_*.jpg")))
                done = 0
                base = 55 if do_audio else 5
                span = (95 - base)
                for fp in frame_paths:
                    try:
                        with open(fp, "rb") as fh:
                            frame_bytes = fh.read()
                        ocr.process_frame(frame_bytes)
                    except Exception as e:
                        logger.warning(f"frame OCR failed for {os.path.basename(fp)}: {e}")
                    finally:
                        try:
                            os.remove(fp)
                        except OSError:
                            pass
                    done += 1
                    # Throttle progress updates to ~1/sec worth of frames
                    if done == 1 or done == n_frames or done % max(1, n_frames // 50) == 0:
                        pct = base + int(span * (done / max(1, n_frames)))
                        _update_job(job_id, progress=pct, message=f"OCR: frame {done}/{n_frames}")

                ocr.flush()
                screen_urls = {
                    "txt": f"/static/screen_transcripts/{session_id}.txt",
                    "json": f"/static/screen_transcripts/{session_id}.json",
                }

            # cleanup frames dir if it still exists
            try:
                shutil.rmtree(frames_dir, ignore_errors=True)
            except OSError:
                pass

        result_payload = {
            "session_id": session_id,
            "duration": duration,
            "audio_transcripts": audio_urls or None,
            "screen_transcripts": screen_urls or None,
        }
        _update_job(
            job_id,
            status="completed",
            progress=100,
            message="Video transcription complete.",
            result=result_payload,
        )
    except Exception as exc:
        logger.exception("Video transcription failed")
        _update_job(job_id, status="failed", error=str(exc), message=f"Video transcribe failed: {exc}")
    finally:
        try:
            if os.path.isfile(video_path):
                os.remove(video_path)
        except OSError:
            pass


@app.post("/api/v1/video/transcribe", response_model=JobResponse)
async def video_transcribe(
    file: UploadFile = File(...),
    audio_model: str = "base",
    language: str = "",
    translate: bool = False,
    do_audio: bool = True,
    do_screen: bool = True,
    fps: float = 1.0,
    confidence: float = 0.6,
    drop_garbage: bool = True,
):
    """Run faster-whisper on the audio and RapidOCR on sampled frames of a
    video, in one job. Each leg produces its own transcript files served
    via the existing static mounts."""
    if not (do_audio or do_screen):
        raise HTTPException(status_code=400, detail="Enable at least one of do_audio / do_screen.")
    fps = max(0.1, min(float(fps), 10.0))
    confidence = max(0.0, min(float(confidence), 1.0))
    lang = (language or "").strip() or None

    saved = _save_upload(file, prefix="vid")
    job_id = _create_job("video_transcribe", {
        "filename": file.filename,
        "do_audio": do_audio,
        "do_screen": do_screen,
        "audio_model": audio_model,
        "language": lang,
        "translate": translate,
        "fps": fps,
        "confidence": confidence,
    })
    thread = threading.Thread(
        target=_run_video_transcribe,
        args=(job_id, saved, audio_model, lang, translate, do_audio, do_screen,
              fps, confidence, drop_garbage),
        daemon=True,
    )
    thread.start()
    return _job_response(job_id)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# Make sure ffmpeg/ffprobe are findable. Some Windows shells don't pick up
# the registry PATH entry that winget adds, which causes audio_studio's
# ffmpeg subprocess calls to fail with WinError 2.
def _ensure_ffmpeg_on_path():
    import shutil
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    if os.name == "nt":
        candidates = [
            r"C:\Program Files\WinGet\Links",
            r"C:\Program Files\Gyan.FFmpeg\bin",
            r"C:\ffmpeg\bin",
            r"C:\ProgramData\chocolatey\bin",
        ]
        exe = "ffmpeg.exe"
    else:
        candidates = [
            "/usr/bin", "/usr/local/bin", "/snap/bin",
            "/opt/homebrew/bin", os.path.expanduser("~/.local/bin"),
        ]
        exe = "ffmpeg"
    for c in candidates:
        if os.path.isfile(os.path.join(c, exe)):
            os.environ["PATH"] = c + os.pathsep + os.environ.get("PATH", "")
            return

_ensure_ffmpeg_on_path()


# ---------------------------------------------------------------------------
# Library - local video organizer (T1: scan + dedupe + browse)
# ---------------------------------------------------------------------------
LIBRARY_DIR = os.path.join(OUTPUT_DIR, "library")
os.makedirs(LIBRARY_DIR, exist_ok=True)
os.makedirs(os.path.join(LIBRARY_DIR, "thumbs"), exist_ok=True)
app.mount("/static/library/thumbs", StaticFiles(directory=os.path.join(LIBRARY_DIR, "thumbs")),
          name="library_thumbs")

from library import LibraryStore
from library.jobs import ScanJob, EmbedJob, FaceIndexJob
from library.transcribe import TranscribeJob
from library.reencode import ReencodeJob, TARGET_CODECS, LEGACY_CODECS
from library import dedupe as _lib_dedupe, thumbs as _lib_thumbs
from library import people as _lib_people, faces as _lib_faces

_library_store = LibraryStore(os.path.join(LIBRARY_DIR, "library.sqlite3"))
# job_id -> ScanJob thread, so we can cancel individually
_library_scans: dict[str, "ScanJob"] = {}


class LibraryAddRootRequest(BaseModel):
    path: str = Field(..., min_length=1)
    include_glob: Optional[str] = None
    exclude_glob: Optional[str] = None


class LibraryStartScanRequest(BaseModel):
    root_ids: Optional[list] = None   # None = scan every root


class LibraryAddRootsBatchRequest(BaseModel):
    paths: list = Field(..., description="One or more directory paths.")
    include_glob: Optional[str] = None
    exclude_glob: Optional[str] = None


class LibraryBatchDeleteRequest(BaseModel):
    video_ids: list
    delete_file: bool = False
    remove_empty_folders: bool = True


class LibraryCleanupEmptyFoldersRequest(BaseModel):
    root_ids: Optional[list] = None   # None = every configured root
    dry_run: bool = False


class LibraryDeletionPlanRequest(BaseModel):
    include_exact: bool = True
    include_near: bool = True
    near_threshold: int = 8
    keeper_strategy: str = "largest"   # largest|smallest|oldest|newest|shortest_path
    cluster_keeper_overrides: Optional[dict] = None


@app.get("/api/v1/library/stats")
async def library_stats():
    return _library_store.stats()


@app.get("/api/v1/library/roots")
async def library_list_roots():
    return {"roots": _library_store.list_roots()}


@app.post("/api/v1/library/roots")
async def library_add_root(req: LibraryAddRootRequest):
    if not os.path.isdir(req.path):
        raise HTTPException(400, f"Not a directory: {req.path}")
    root_id = _library_store.add_root(req.path, req.include_glob or "", req.exclude_glob or "")
    if root_id is None:
        raise HTTPException(500, "Could not add root")
    return {"root_id": root_id, "roots": _library_store.list_roots()}


@app.delete("/api/v1/library/roots/{root_id}")
async def library_delete_root(root_id: int):
    n = _library_store.remove_root(root_id)
    return {"deleted": n, "roots": _library_store.list_roots()}


@app.get("/api/v1/library/videos")
async def library_list_videos(limit: int = 200, offset: int = 0,
                              root_id: Optional[int] = None,
                              q: Optional[str] = None,
                              include_missing: bool = False,
                              kind: Optional[str] = None):
    videos, total = _library_store.list_videos(
        root_id=root_id, limit=max(1, min(1000, limit)),
        offset=max(0, offset), query=q, include_missing=include_missing,
        kind=(kind if kind in ("video", "image") else None),
    )
    return {"total": total, "videos": [v.__dict__ for v in videos]}


@app.get("/api/v1/library/videos/{video_id}")
async def library_get_video(video_id: int):
    v = _library_store.get_video(video_id)
    if not v:
        raise HTTPException(404, "Video not found")
    return v.__dict__


@app.delete("/api/v1/library/videos/{video_id}")
async def library_delete_video(video_id: int, delete_file: bool = False):
    v = _library_store.get_video(video_id)
    if not v:
        raise HTTPException(404, "Video not found")
    file_deleted = False
    file_error: Optional[str] = None
    if delete_file:
        try:
            if os.path.isfile(v.abs_path):
                os.remove(v.abs_path)
                file_deleted = True
        except OSError as e:
            file_error = str(e)
    _library_store.delete_video(video_id)
    _lib_thumbs.clear_thumb(LIBRARY_DIR, video_id)
    return {"deleted_index": True, "file_deleted": file_deleted, "file_error": file_error}


@app.get("/api/v1/library/videos/{video_id}/thumb")
async def library_thumb(video_id: int):
    v = _library_store.get_video(video_id)
    if not v:
        raise HTTPException(404, "Video not found")
    if not os.path.isfile(v.abs_path):
        raise HTTPException(410, "Source file gone")
    if v.kind == "image":
        path = _lib_thumbs.ensure_image_thumb(LIBRARY_DIR, video_id, v.abs_path)
    else:
        path = _lib_thumbs.ensure_thumb(LIBRARY_DIR, video_id, v.abs_path)
    if not path or not os.path.isfile(path):
        raise HTTPException(500, "Could not generate thumbnail")
    return FileResponse(path, media_type="image/jpeg")


_VIDEO_MIME_MAP = {
    ".mp4": "video/mp4", ".m4v": "video/mp4",
    ".mov": "video/quicktime", ".qt": "video/quicktime",
    ".mkv": "video/x-matroska", ".webm": "video/webm",
    ".avi": "video/x-msvideo", ".wmv": "video/x-ms-wmv",
    ".flv": "video/x-flv", ".ogv": "video/ogg",
    ".3gp": "video/3gpp", ".3g2": "video/3gpp2",
    ".mpg": "video/mpeg", ".mpeg": "video/mpeg",
    ".ts": "video/mp2t", ".m2ts": "video/mp2t", ".mts": "video/mp2t",
    ".rm": "application/vnd.rn-realmedia", ".rmvb": "application/vnd.rn-realmedia-vbr",
}

_IMAGE_MIME_MAP = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".jfif": "image/jpeg", ".jpe": "image/jpeg",
    ".png": "image/png", ".apng": "image/apng",
    ".webp": "image/webp", ".avif": "image/avif",
    ".gif": "image/gif",
    ".bmp": "image/bmp", ".dib": "image/bmp",
    ".tif": "image/tiff", ".tiff": "image/tiff",
    ".ico": "image/x-icon", ".cur": "image/x-icon",
    ".heic": "image/heic", ".heif": "image/heif",
    ".svg": "image/svg+xml",
}


@app.get("/api/v1/library/videos/{video_id}/stream")
async def library_stream(video_id: int):
    """Direct-serve the video file. HTTP Range support comes from FileResponse.
    Browsers only natively play a subset (mp4/webm/ogv) - the rest still stream
    but may only render when opened in a native player. The mime type at least
    won't be a lie."""
    v = _library_store.get_video(video_id)
    if not v:
        raise HTTPException(404, "Video not found")
    if not os.path.isfile(v.abs_path):
        raise HTTPException(410, "Source file gone")
    ext = os.path.splitext(v.abs_path)[1].lower()
    mime = _IMAGE_MIME_MAP.get(ext) or _VIDEO_MIME_MAP.get(ext) or "application/octet-stream"
    return FileResponse(v.abs_path, media_type=mime,
                        filename=os.path.basename(v.abs_path))


@app.get("/api/v1/library/duplicates")
async def library_duplicates(near_threshold: int = 8):
    threshold = max(0, min(32, near_threshold))
    return _lib_dedupe.combined_clusters(_library_store, near_threshold=threshold)


@app.post("/api/v1/library/duplicates/plan")
async def library_deletion_plan(req: LibraryDeletionPlanRequest):
    """Preview 'delete all but one' - what the user will see in the review
    modal before the batch delete actually runs. Pure read: nothing on disk
    or in the index changes."""
    return _lib_dedupe.build_deletion_plan(
        _library_store,
        include_exact=req.include_exact,
        include_near=req.include_near,
        near_threshold=max(0, min(32, req.near_threshold)),
        keeper_strategy=req.keeper_strategy,
        cluster_keeper_overrides=req.cluster_keeper_overrides,
    )


@app.post("/api/v1/library/videos/batch-delete")
async def library_batch_delete(req: LibraryBatchDeleteRequest):
    """Apply a deletion plan. Returns per-id results so the review UI can
    show which succeeded and which failed instead of a single yes/no."""
    from library import scanner as _lib_scanner
    results = []
    total_freed = 0
    files_removed = 0
    deleted_paths: list = []
    for vid in req.video_ids:
        try:
            vid_i = int(vid)
        except Exception:
            results.append({"id": vid, "status": "skipped", "reason": "bad id"})
            continue
        v = _library_store.get_video(vid_i)
        if not v:
            results.append({"id": vid_i, "status": "skipped", "reason": "not found"})
            continue
        file_deleted = False
        file_error: Optional[str] = None
        if req.delete_file:
            try:
                if os.path.isfile(v.abs_path):
                    size = v.size_bytes or os.path.getsize(v.abs_path)
                    os.remove(v.abs_path)
                    file_deleted = True
                    total_freed += int(size or 0)
                    files_removed += 1
                    deleted_paths.append(v.abs_path)
            except OSError as e:
                file_error = str(e)
        removed = _library_store.delete_video(vid_i)
        _lib_thumbs.clear_thumb(LIBRARY_DIR, vid_i)
        results.append({
            "id": vid_i,
            "abs_path": v.abs_path,
            "status": "failed" if file_error else "ok",
            "removed_index": removed,
            "file_deleted": file_deleted,
            "file_error": file_error,
        })
    folders_removed: list = []
    if req.remove_empty_folders and deleted_paths:
        root_paths = [r["path"] for r in _library_store.list_roots()]
        cleanup = _lib_scanner.cleanup_empty_parents(deleted_paths, root_paths)
        folders_removed = cleanup["removed"]
    return {
        "results": results,
        "files_deleted": files_removed,
        "bytes_freed": total_freed,
        "folders_removed": folders_removed,
    }


@app.post("/api/v1/library/cleanup/empty-folders")
async def library_cleanup_empty_folders(req: LibraryCleanupEmptyFoldersRequest):
    """Walk each configured root bottom-up and remove any effectively-empty
    subfolder. Root paths themselves are never removed, and folders that
    hold only Thumbs.db / .DS_Store / desktop.ini are treated as empty."""
    from library import scanner as _lib_scanner
    all_roots = _library_store.list_roots()
    if req.root_ids:
        ids = {int(x) for x in req.root_ids}
        selected = [r["path"] for r in all_roots if r["id"] in ids]
    else:
        selected = [r["path"] for r in all_roots]
    if not selected:
        raise HTTPException(400, "No library roots to clean")
    return _lib_scanner.cleanup_empty_folders(selected, dry_run=req.dry_run)


@app.post("/api/v1/library/roots/batch")
async def library_add_roots_batch(req: LibraryAddRootsBatchRequest):
    """Add multiple watched folders in one go. Ignores blank lines and
    de-duplicates so the user can paste a whole list from anywhere."""
    added: list = []
    skipped: list = []
    seen: set = set()
    for raw in req.paths:
        p = (raw or "").strip().strip('"').strip("'")
        if not p or p in seen:
            continue
        seen.add(p)
        if not os.path.isdir(p):
            skipped.append({"path": p, "reason": "not a directory"})
            continue
        rid = _library_store.add_root(p, req.include_glob or "", req.exclude_glob or "")
        if rid:
            added.append({"path": p, "root_id": rid})
        else:
            skipped.append({"path": p, "reason": "could not add"})
    return {"added": added, "skipped": skipped, "roots": _library_store.list_roots()}


@app.post("/api/v1/library/scan")
async def library_scan(req: LibraryStartScanRequest):
    root_ids = req.root_ids
    if not root_ids:
        root_ids = [r["id"] for r in _library_store.list_roots()]
    if not root_ids:
        raise HTTPException(400, "No library roots to scan - add one first.")

    job_id = _create_job("library_scan", {"root_ids": root_ids})
    # Bridge library-job payload → shared jobs dict so /api/v1/jobs and the
    # Jobs panel see progress just like any other render job.
    def _on_update(payload: dict) -> None:
        status = payload.get("status") or "running"
        _update_job(
            job_id,
            status=status,
            progress=float(payload.get("progress") or 0.0),
            message=payload.get("message") or "",
            result={"counts": payload.get("counts"), "scan_id": payload.get("scan_id")},
            error=payload.get("error"),
        )

    thread = ScanJob(_library_store, root_ids, on_update=_on_update,
                     cancel_event=_cancel_events.get(job_id))
    _library_scans[job_id] = thread
    _update_job(job_id, status="running")
    thread.start()
    return {"job_id": job_id, "root_ids": root_ids}


@app.get("/api/v1/library/scans")
async def library_scan_history(limit: int = 20):
    return {"scans": _library_store.list_scans(limit=max(1, min(100, limit)))}


# ---------- T2: content index (CLIP embeddings + search + clusters) --------

class LibraryEmbedRequest(BaseModel):
    with_tags: bool = True


class LibrarySearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = 24
    min_score: float = 0.15


class LibraryClusterRequest(BaseModel):
    k: Optional[int] = None


@app.get("/api/v1/library/index-stats")
async def library_index_stats():
    """T2-aware stats - how many videos are embedded, which model, dim."""
    try:
        from library import index as _lib_index  # lazy
        return _lib_index.stats(_library_store)
    except Exception as e:
        # Fall back to base stats so a torch failure never breaks the panel.
        base = _library_store.stats()
        base.update({"embedded": 0, "embed_model": "", "embed_dim": 0, "error": str(e)})
        return base


@app.post("/api/v1/library/embed")
async def library_embed(req: LibraryEmbedRequest):
    job_id = _create_job("library_embed", {"with_tags": req.with_tags})

    def _on_update(payload: dict) -> None:
        _update_job(
            job_id,
            status=payload.get("status") or "running",
            progress=float(payload.get("progress") or 0.0),
            message=payload.get("message") or "",
            result={"counts": payload.get("counts")},
            error=payload.get("error"),
        )

    thread = EmbedJob(_library_store, on_update=_on_update,
                     cancel_event=_cancel_events.get(job_id),
                     with_tags=req.with_tags)
    _library_scans[job_id] = thread  # reuse the same registry so cancel works
    _update_job(job_id, status="running")
    thread.start()
    return {"job_id": job_id}


@app.post("/api/v1/library/search")
async def library_search(req: LibrarySearchRequest):
    try:
        from library import index as _lib_index  # lazy
        hits = _lib_index.semantic_search(
            _library_store, req.query,
            top_k=max(1, min(100, req.top_k)),
            min_score=max(-1.0, min(1.0, req.min_score)),
        )
        return {"query": req.query, "hits": [{"video": h.video, "score": h.score} for h in hits]}
    except Exception as e:
        raise HTTPException(500, f"Search failed: {e}")


@app.post("/api/v1/library/cluster")
async def library_cluster(req: LibraryClusterRequest):
    try:
        from library import index as _lib_index  # lazy
        clusters = _lib_index.build_clusters(_library_store, k=req.k)
        return {"clusters": clusters}
    except Exception as e:
        raise HTTPException(500, f"Clustering failed: {e}")


@app.get("/api/v1/library/cluster/{cluster_id}")
async def library_cluster_members(cluster_id: int, limit: int = 60):
    videos = _library_store.videos_in_cluster(cluster_id)[:max(1, min(500, limit))]
    return {"cluster_id": cluster_id, "videos": [v.__dict__ for v in videos]}


# ---------- Speech-to-text index (whisper on every library video) ----------

class LibraryTranscribeRequest(BaseModel):
    model_size: str = "tiny"                # tiny|base|small|medium|large-v2|large-v3
    language: Optional[str] = None          # ISO 639-1, or None for auto-detect


class LibrarySearchTranscriptsRequest(BaseModel):
    query: str = Field(..., min_length=1)
    limit: int = 24


@app.post("/api/v1/library/transcribe")
async def library_transcribe(req: LibraryTranscribeRequest):
    """Kick off a background pass that transcribes every un-indexed video."""
    job_id = _create_job("library_transcribe", {"model_size": req.model_size,
                                                 "language": req.language})

    def _on_update(payload: dict) -> None:
        _update_job(
            job_id,
            status=payload.get("status") or "running",
            progress=float(payload.get("progress") or 0.0),
            message=payload.get("message") or "",
            result={"counts": payload.get("counts"), "model": payload.get("model")},
            error=payload.get("error"),
        )

    thread = TranscribeJob(
        _library_store,
        on_update=_on_update,
        cancel_event=_cancel_events.get(job_id),
        model_size=req.model_size,
        language=req.language,
    )
    _library_scans[job_id] = thread
    _update_job(job_id, status="running")
    thread.start()
    return {"job_id": job_id}


@app.get("/api/v1/library/videos/{video_id}/transcript")
async def library_get_transcript(video_id: int):
    v = _library_store.get_video(video_id)
    if not v:
        raise HTTPException(404, "Video not found")
    t = _library_store.get_transcript(video_id)
    if t is None:
        raise HTTPException(404, "No transcript indexed for this video yet.")
    return {"video_id": video_id, "transcript": t}


@app.delete("/api/v1/library/videos/{video_id}/transcript")
async def library_delete_transcript(video_id: int):
    _library_store.clear_transcript(video_id)
    return {"cleared": video_id}


@app.post("/api/v1/library/search-transcripts")
async def library_search_transcripts(req: LibrarySearchTranscriptsRequest):
    """FTS5 search across every stored transcript. Returns hits with a
    short highlighted snippet and the video metadata."""
    hits = _library_store.search_transcripts(req.query, limit=max(1, min(100, req.limit)))
    return {"query": req.query, "hits": hits}


# ---------- Faces: detect + cluster into persons (opt-in) -----------------

_FACES_THUMB_DIR = os.path.join(LIBRARY_DIR, "face_thumbs")
os.makedirs(_FACES_THUMB_DIR, exist_ok=True)
app.mount("/static/library/face_thumbs", StaticFiles(directory=_FACES_THUMB_DIR),
          name="library_face_thumbs")


class LibraryFacesSettingsRequest(BaseModel):
    enabled: bool


class LibraryPersonRenameRequest(BaseModel):
    name: Optional[str] = None


class LibraryForgetPersonRequest(BaseModel):
    remember_as_forgotten: bool = False


@app.get("/api/v1/library/faces/settings")
async def library_faces_settings():
    enabled = _lib_people.faces_enabled(_library_store)
    return {
        "enabled": enabled,
        "models_present": _lib_faces.models_present(LIBRARY_DIR),
        "model": _lib_faces.EMBED_MODEL,
        "dim": _lib_faces.EMBED_DIM,
    }


@app.put("/api/v1/library/faces/settings")
async def library_faces_settings_update(req: LibraryFacesSettingsRequest):
    _lib_people.set_faces_enabled(_library_store, req.enabled)
    return {"enabled": req.enabled}


@app.post("/api/v1/library/faces/index")
async def library_faces_index():
    """Kick off a background face-detection + clustering pass over every
    un-indexed video. Refuses to run if the global faces toggle is off."""
    if not _lib_people.faces_enabled(_library_store):
        raise HTTPException(400, "Face recognition is disabled. "
                                  "Enable it under Library → Faces settings.")
    job_id = _create_job("library_faces_index", {})

    def _on_update(payload: dict) -> None:
        _update_job(
            job_id,
            status=payload.get("status") or "running",
            progress=float(payload.get("progress") or 0.0),
            message=payload.get("message") or "",
            result={"counts": payload.get("counts")},
            error=payload.get("error"),
        )

    thread = FaceIndexJob(
        _library_store, LIBRARY_DIR,
        on_update=_on_update, cancel_event=_cancel_events.get(job_id),
    )
    _library_scans[job_id] = thread
    _update_job(job_id, status="running")
    thread.start()
    return {"job_id": job_id}


@app.post("/api/v1/library/faces/recluster")
async def library_faces_recluster():
    """One-shot full re-cluster of every face. Preserves `name` by majority
    vote mapping old→new cluster ids."""
    if not _lib_people.faces_enabled(_library_store):
        raise HTTPException(400, "Face recognition is disabled.")
    return _lib_people.recluster_all(_library_store)


@app.get("/api/v1/library/persons")
async def library_list_persons():
    return {"persons": _lib_people.list_persons(_library_store)}


@app.get("/api/v1/library/persons/{person_id}")
async def library_get_person(person_id: int, limit_faces: int = 60):
    detail = _lib_people.person_detail(_library_store, person_id,
                                        limit_faces=max(1, min(500, limit_faces)))
    if detail is None:
        raise HTTPException(404, "Person not found")
    return detail


@app.patch("/api/v1/library/persons/{person_id}/name")
async def library_rename_person(person_id: int, req: LibraryPersonRenameRequest):
    ok = _lib_people.rename_person(_library_store, person_id, req.name)
    if not ok:
        raise HTTPException(404, "Person not found")
    return {"renamed": person_id, "name": req.name}


@app.delete("/api/v1/library/persons/{person_id}/forget")
async def library_forget_person(person_id: int, remember_as_forgotten: bool = False):
    """Hard-delete every face + thumb for one cluster. Optionally stash
    the centroid so a future scan skips re-detecting the identity."""
    return _lib_people.forget_person(
        _library_store, person_id,
        remember_as_forgotten=remember_as_forgotten,
    )


@app.delete("/api/v1/library/faces")
async def library_faces_wipe_all():
    """Full privacy wipe — drops every face + person + thumb. Does NOT
    touch the forgotten-centroids barrier."""
    return _lib_people.wipe_all(_library_store)


# ---------- Batch re-encode of legacy formats -----------------------------

class LibraryReencodeRequest(BaseModel):
    video_ids: Optional[list] = None  # explicit list; if omitted, every legacy video
    target_codec: str = "h264"        # h264 | h265
    crf: int = 20                     # 18=lossless-ish, 23=default, 28=small
    replace_original: bool = False    # move source to .legacy sidecar


_REENCODE_DIR = os.path.join(LIBRARY_DIR, "reencoded")
os.makedirs(_REENCODE_DIR, exist_ok=True)
app.mount("/static/library/reencoded", StaticFiles(directory=_REENCODE_DIR),
          name="library_reencoded")


@app.get("/api/v1/library/legacy-videos")
async def library_legacy_videos(limit: int = 1000):
    """List videos whose codec is legacy (mpeg2 / wmv / rmvb / dv / etc.).
    Anything a probe hasn't touched is excluded - a null codec is un-probed,
    not legacy."""
    videos = _library_store.list_legacy_videos(limit=max(1, min(5000, limit)))
    return {
        "target_codecs": sorted(TARGET_CODECS.keys()),
        "legacy_codecs": sorted(LEGACY_CODECS),
        "videos": [v.__dict__ for v in videos],
        "total": len(videos),
        "total_bytes": sum(v.size_bytes for v in videos),
    }


@app.post("/api/v1/library/reencode")
async def library_reencode(req: LibraryReencodeRequest):
    """Kick off a background ffmpeg-conversion job.

    Passing `video_ids=None` targets every currently-legacy video, so a
    frontend can offer a one-click "modernize the whole library" flow
    without maintaining its own selection state."""
    if req.target_codec not in TARGET_CODECS:
        raise HTTPException(400, f"Unknown target_codec {req.target_codec!r}; "
                                  f"pick one of {sorted(TARGET_CODECS)}")
    if req.video_ids is None:
        ids: list = [v.id for v in _library_store.list_legacy_videos(limit=5000)]
    else:
        ids = [int(x) for x in req.video_ids if str(x).isdigit()]
    if not ids:
        raise HTTPException(400, "No videos to re-encode. Run a scan first or pass "
                                  "explicit video_ids.")

    job_id = _create_job("library_reencode", {
        "count": len(ids),
        "target_codec": req.target_codec,
        "crf": req.crf,
        "replace_original": req.replace_original,
    })

    def _on_update(payload: dict) -> None:
        _update_job(
            job_id,
            status=payload.get("status") or "running",
            progress=float(payload.get("progress") or 0.0),
            message=payload.get("message") or "",
            result={"counts": payload.get("counts"),
                    "results": payload.get("results")},
            error=payload.get("error"),
        )

    thread = ReencodeJob(
        _library_store,
        video_ids=ids,
        output_dir=_REENCODE_DIR,
        on_update=_on_update,
        target_codec=req.target_codec,
        crf=req.crf,
        replace_original=req.replace_original,
        cancel_event=_cancel_events.get(job_id),
    )
    _library_scans[job_id] = thread
    _update_job(job_id, status="running")
    thread.start()
    return {"job_id": job_id, "count": len(ids)}


# ---------- T3: quality enhancement (Real-ESRGAN + optional GFPGAN) --------
_ENHANCE_DIR = os.path.join(LIBRARY_DIR, "enhanced")
os.makedirs(_ENHANCE_DIR, exist_ok=True)
app.mount("/static/library/enhanced", StaticFiles(directory=_ENHANCE_DIR),
          name="library_enhanced")


class LibraryEnhanceRequest(BaseModel):
    preset: str = "quality_2x"
    face_restore: bool = False


@app.get("/api/v1/library/videos/{video_id}/enhance-recommend")
async def library_enhance_recommend(video_id: int):
    from library import enhance as _lib_enh
    v = _library_store.get_video(video_id)
    if not v:
        raise HTTPException(404, "Video not found")
    recs = _lib_enh.recommend(v)
    return {
        "video_id": video_id,
        "recommendations": [
            {"preset": r.preset, "reason": r.reason, "priority": r.priority,
             "face_restore": r.face_restore}
            for r in recs
        ],
        "face_restore_available": _lib_enh.face_restore_available(),
        "presets": list(_lib_enh.PRESETS.keys()),
    }


@app.post("/api/v1/library/videos/{video_id}/enhance")
async def library_enhance(video_id: int, req: LibraryEnhanceRequest):
    from library.enhance import EnhanceJob, PRESETS
    v = _library_store.get_video(video_id)
    if not v:
        raise HTTPException(404, "Video not found")
    if req.preset not in PRESETS:
        raise HTTPException(400, f"Unknown preset: {req.preset}")
    job_id = _create_job("library_enhance", {
        "video_id": video_id, "preset": req.preset, "face_restore": req.face_restore,
    })

    def _on_update(payload: dict) -> None:
        _update_job(
            job_id,
            status=payload.get("status") or "running",
            progress=float(payload.get("progress") or 0.0),
            message=payload.get("message") or "",
            result={"output_path": payload.get("output_path"), "video_id": video_id,
                    "preset": req.preset},
            error=payload.get("error"),
        )

    thread = EnhanceJob(
        _library_store, video_id, req.preset, _ENHANCE_DIR,
        on_update=_on_update, face_restore=req.face_restore,
        cancel_event=_cancel_events.get(job_id),
    )
    _library_scans[job_id] = thread
    _update_job(job_id, status="running")
    thread.start()
    return {"job_id": job_id}


# ---------------------------------------------------------------------------
# Film Studio - multi-agent short-film pipeline (T1)
# ---------------------------------------------------------------------------

FILMS_DIR = os.path.join(OUTPUT_DIR, "films")
EXPORTS_DIR = os.path.join(OUTPUT_DIR, "exports")
os.makedirs(EXPORTS_DIR, exist_ok=True)
os.makedirs(FILMS_DIR, exist_ok=True)
app.mount("/static/films", StaticFiles(directory=FILMS_DIR), name="films")


class FilmCreateRequest(BaseModel):
    brief: str = Field(..., min_length=8, description="One-paragraph pitch.")
    title: Optional[str] = None
    config: Optional[Dict] = None  # llm_backend, llm_model, style, target_minutes, per_stage


class FilmEditArtifactRequest(BaseModel):
    data: Dict


class FilmSetGatesRequest(BaseModel):
    gates: Dict[str, bool]


class FilmConfigPatchRequest(BaseModel):
    patch: Dict[str, Any]


class FilmSetChoiceRequest(BaseModel):
    chosen_index: int


def _film_meta_dict(project) -> Dict:
    m = project.meta
    return {
        "id": m.id,
        "title": m.title,
        "brief": m.brief,
        "created_at": m.created_at,
        "updated_at": m.updated_at,
        "config": {
            "llm_backend": m.config.llm_backend,
            "llm_model": m.config.llm_model,
            "llm_host": m.config.llm_host,
            "style": m.config.style,
            "target_minutes": m.config.target_minutes,
            "quality": m.config.quality,
            "sdxl_variant": m.config.sdxl_variant,
            "motion_backend": m.config.motion_backend,
            "voice_backend": m.config.voice_backend,
            "music_backend": m.config.music_backend,
            "upscale_backend": m.config.upscale_backend,
            "lipsync_backend": m.config.lipsync_backend,
            "transitions_backend": m.config.transitions_backend,
            "per_stage": m.config.per_stage,
        },
    }


def _film_state_dict(project) -> Dict:
    s = project.state
    return {
        "stage_status": s.stage_status,
        "current_stage": s.current_stage,
        "is_paused": s.is_paused,
        "pause_requested": s.pause_requested,
        "last_error": s.last_error,
        "gates": s.gates,
        "started_at": s.started_at,
        "finished_at": s.finished_at,
    }


def _film_stages_dict() -> list:
    from filmmaker.stages import STAGES as _STAGES
    return [{
        "key": s.key,
        "label": s.label,
        "description": s.description,
        "gated_by_default": s.gated_by_default,
    } for s in _STAGES]


@app.get("/api/v1/films/stages")
async def film_list_stages():
    """The pipeline shape - static; used by the frontend to render the timeline."""
    return {"stages": _film_stages_dict()}


class LipsyncEvalRequest(BaseModel):
    """Shape for POST /api/v1/lipsync/eval. ``project_id`` is required
    because the lipsync drivers resolve each backend's user-owned venv
    config relative to that project's output root. ``corpus`` is a list
    of (reference, audio) pairs that already live on disk, project-
    relative; ``backends`` picks which of musetalk/latentsync/
    echomimicv3 to compare."""
    project_id: str
    corpus: List[Dict[str, Optional[str]]]
    backends: List[str] = ["musetalk", "latentsync", "echomimicv3"]


@app.post("/api/v1/lipsync/eval")
async def lipsync_eval(req: LipsyncEvalRequest):
    """Run the local lipsync-eval protocol across the chosen backends.

    Returns a MatrixScorecard dict with per-backend aggregate metrics
    and a per-metric ranking. Heavy metrics (SyncNet, LMD, FID, FVD)
    only produce verdicts when their adapter env vars are set
    (LIPSYNC_EVAL_SYNCNET_BIN etc.); the light structural metrics
    (duration drift, frame-count delta) always run.
    """
    from filmmaker import projects as _fp, lipsync_eval as _le
    from dataclasses import asdict as _asdict
    try:
        proj = _fp.load(OUTPUT_DIR, req.project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")

    import os as _os
    corpus: List[tuple] = []
    for pair in req.corpus:
        ref = pair.get("reference") or ""
        if not ref:
            raise HTTPException(422, "corpus item missing 'reference'")
        ref_abs = _os.path.join(proj.dir, str(ref).replace("/", _os.sep))
        audio = pair.get("audio")
        audio_abs = (_os.path.join(proj.dir, str(audio).replace("/", _os.sep))
                     if audio else None)
        corpus.append((ref_abs, audio_abs))

    drivers = {name: _le.studiolite_backend_driver(proj, name)
               for name in req.backends}
    out_dir = _os.path.join(proj.dir, "artifacts", "lipsync_eval")
    card = _le.run_matrix(drivers, corpus, out_dir)
    return _asdict(card)


@app.get("/api/v1/backends")
async def list_backends(stage: Optional[str] = None):
    """Expose the backend registry so the frontend sources VRAM, licence,
    and roadmap flags from one place. Optional ``stage`` filter narrows
    the response to a single stage's backends (e.g. ``?stage=upscale``).

    Response shape is a flat dict ready for JSON encoding - each backend
    carries its spec and quant variants verbatim from backend_registry."""
    from filmmaker import backend_registry as _br
    from dataclasses import asdict as _asdict
    specs = _br.for_stage(stage) if stage else _br.all_specs()
    return {
        "backends": [_asdict(s) for s in specs],
        "cloud_providers": _cloud_providers_dict(),
    }


def _cloud_providers_dict() -> Dict[str, bool]:
    """Soft report of which cloud providers are configured. The UI shows
    this on the settings page; we never leak the actual tokens."""
    try:
        from filmmaker import cloud_burst as _cb
        return _cb.providers_configured()
    except Exception:
        return {}


@app.get("/api/v1/films/templates")
async def film_list_templates():
    """Starter templates for the "new project" screen. Static - the
    catalog lives in filmmaker/film_templates.py so contributions are
    a regular code review, not a database migration."""
    from filmmaker import film_templates
    return {"templates": [t.as_dict() for t in film_templates.list_templates()]}


class FilmFromTemplateRequest(BaseModel):
    template_id: str
    title: Optional[str] = None
    brief_override: Optional[str] = None       # falls back to template.sample_brief
    config_override: Optional[Dict] = None     # merged on top of template config


@app.post("/api/v1/films/from-template")
async def film_create_from_template(req: FilmFromTemplateRequest):
    """Spawn a project pre-populated from a template. The caller may
    override the brief and any config knob; anything they leave out
    picks up the template's defaults."""
    from filmmaker import film_templates, projects as _fp
    try:
        template = film_templates.get_template(req.template_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    brief = (req.brief_override or template.sample_brief).strip()
    if len(brief) < 8:
        raise HTTPException(
            status_code=422,
            detail="Brief must be at least 8 characters - override the "
                   "template's sample brief with something meaningful.",
        )
    config = film_templates.template_config(template.id)
    if req.config_override:
        config.update(req.config_override)
    try:
        proj = _fp.create(OUTPUT_DIR, brief=brief,
                          title=req.title or template.name,
                          config_dict=config)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {
        "project": _film_meta_dict(proj),
        "state": _film_state_dict(proj),
        "template": template.as_dict(),
    }


@app.get("/api/v1/films")
async def film_list():
    from filmmaker import projects as _fp
    return {"projects": _fp.list_all(OUTPUT_DIR)}


@app.post("/api/v1/films")
async def film_create(req: FilmCreateRequest):
    from filmmaker import projects as _fp
    try:
        proj = _fp.create(OUTPUT_DIR, brief=req.brief, title=req.title, config_dict=req.config)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {
        "project": _film_meta_dict(proj),
        "state": _film_state_dict(proj),
    }


@app.get("/api/v1/films/{project_id}")
async def film_get(project_id: str):
    from filmmaker import projects as _fp
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    # Include artifact filenames so the frontend can render viewer panes.
    artifacts = {}
    for spec in _film_stages_dict():
        art = proj.read_artifact(spec["key"])  # type: ignore[arg-type]
        if art is not None:
            artifacts[spec["key"]] = art
    silent_path = os.path.join(FILMS_DIR, project_id, "final.mp4")
    mixed_path  = os.path.join(FILMS_DIR, project_id, "final_mixed.mp4")
    return {
        "project": _film_meta_dict(proj),
        "state": _film_state_dict(proj),
        "artifacts": artifacts,
        "final_url": (
            f"/static/films/{project_id}/final.mp4"
            if os.path.exists(silent_path) else None
        ),
        "final_mixed_url": (
            f"/static/films/{project_id}/final_mixed.mp4"
            if os.path.exists(mixed_path) else None
        ),
    }


@app.delete("/api/v1/films/{project_id}")
async def film_delete(project_id: str):
    from filmmaker import projects as _fp, orchestrator as _fo
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    if _fo.manager.is_running(project_id):
        raise HTTPException(409, "Pause the run before deleting.")
    proj.delete()
    return {"deleted": project_id}


@app.post("/api/v1/films/{project_id}/run")
async def film_run(project_id: str):
    """Start (or resume) the pipeline for this project."""
    from filmmaker import projects as _fp, orchestrator as _fo
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    # If the current stage sits at needs_review, advance it to done so the
    # orchestrator moves on to the next one when we resume.
    st = proj.state
    for k, v in list(st.stage_status.items()):
        if v == "needs_review":
            proj.set_stage_status(k, "done")  # type: ignore[arg-type]
    only_stale = any(v == "stale" for v in proj.state.stage_status.values())
    started = await _fo.manager.start(proj, only_stale=only_stale)
    if not started:
        raise HTTPException(409, "A run is already active for this project.")
    return {"started": True, "state": _film_state_dict(proj)}


@app.post("/api/v1/films/{project_id}/pause")
async def film_pause(project_id: str):
    from filmmaker import projects as _fp, orchestrator as _fo
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    ok = _fo.manager.request_pause(proj)
    return {"pause_requested": ok, "state": _film_state_dict(proj)}


@app.post("/api/v1/films/{project_id}/rewind/{stage_key}")
async def film_rewind(project_id: str, stage_key: str):
    """Reset the given stage and everything downstream back to pending."""
    from filmmaker import projects as _fp, orchestrator as _fo
    from filmmaker.stages import STAGE_KEYS, stage_index
    if stage_key not in STAGE_KEYS:
        raise HTTPException(400, f"Unknown stage: {stage_key}")
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    if _fo.manager.is_running(project_id):
        raise HTTPException(409, "Pause the run before rewinding.")
    idx = stage_index(stage_key)  # type: ignore[arg-type]
    state = proj.state
    for k in STAGE_KEYS[idx:]:
        state.stage_status[k] = "pending"
    state.current_stage = None
    state.last_error = None
    state.is_paused = False
    proj.save_state(state)
    return {"rewound_to": stage_key, "state": _film_state_dict(proj)}


@app.patch("/api/v1/films/{project_id}/config")
async def film_patch_config(project_id: str, req: FilmConfigPatchRequest):
    """Partially update a project's config (backends, quality, target_minutes).
    Rejects while running; resets the directly affected stage to pending and
    cascades downstream so a subsequent run picks up the new backend."""
    from filmmaker import projects as _fp, orchestrator as _fo
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    if _fo.manager.is_running(project_id):
        raise HTTPException(409, "Pause the run before editing config.")
    try:
        affected = _fp.apply_config_patch(proj, req.patch)
    except ValueError as e:
        raise HTTPException(422, str(e))
    for stage_key in affected:
        state = proj.state
        if state.stage_status.get(stage_key) in ("done", "needs_review", "stale", "failed"):
            proj.set_stage_status(stage_key, "pending")  # type: ignore[arg-type]
        proj.mark_downstream_stale(stage_key)  # type: ignore[arg-type]
    return {
        "project": _film_meta_dict(proj),
        "state": _film_state_dict(proj),
        "affected_stages": affected,
    }


@app.get("/api/v1/films/{project_id}/vbench")
async def film_vbench_scorecard(project_id: str, refresh: bool = False):
    """VBench-2.0 scorecard for a project's motion_shots clips.

    By default returns the persisted scorecard (``artifacts/vbench2.json``)
    if one exists so the UI can show the last-known result without
    re-running the harness. ``?refresh=true`` rescans and overwrites.
    """
    from filmmaker import projects as _fp, vbench2 as _vb
    from dataclasses import asdict as _asdict
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")

    import os as _os
    import json as _json
    stored = _os.path.join(proj.dir, "artifacts", "vbench2.json")
    if not refresh and _os.path.exists(stored):
        try:
            with open(stored, "r", encoding="utf-8") as f:
                return _json.load(f)
        except Exception:
            # Fall through to a fresh run if the stored file is unreadable.
            pass
    card = _vb.score_project(proj, store=True)
    return _asdict(card)


@app.get("/api/v1/vbench/corpus")
async def vbench_prompt_corpus(dir: Optional[str] = None):
    """VBench-2.0 prompt corpus summary.

    By default inspects ``$VBENCH2_PROMPT_DIR``; a caller can override
    with ``?dir=`` for a one-off inspection of another directory. The
    response is a safe-to-render summary (never the raw prompts) so the
    UI can show the user how much of the paper's suite they have on disk
    before kicking off a scoring run.
    """
    from filmmaker import vbench2 as _vb
    return _vb.prompt_corpus_summary(dir)


@app.put("/api/v1/films/{project_id}/artifact/{stage_key}")
async def film_edit_artifact(project_id: str, stage_key: str, req: FilmEditArtifactRequest):
    """Write a user-edited artifact and mark downstream stages stale."""
    from filmmaker import projects as _fp, orchestrator as _fo
    from filmmaker.stages import STAGE_KEYS
    if stage_key not in STAGE_KEYS:
        raise HTTPException(400, f"Unknown stage: {stage_key}")
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    if _fo.manager.is_running(project_id):
        raise HTTPException(409, "Pause the run before editing artifacts.")
    proj.write_artifact(stage_key, req.data)  # type: ignore[arg-type]
    # If the edited stage was pending/failed, promote it to done - the user
    # just supplied the artifact by hand.
    if proj.state.stage_status.get(stage_key) not in ("done", "needs_review"):
        proj.set_stage_status(stage_key, "done")  # type: ignore[arg-type]
    proj.mark_downstream_stale(stage_key)  # type: ignore[arg-type]
    return {"state": _film_state_dict(proj), "artifact": req.data}


# --- Packaging: delivery zip + portable export/import -------------------

class FilmPackageRequest(BaseModel):
    include_characters: bool = True     # append cast list to CREDITS.md


@app.post("/api/v1/films/{project_id}/package")
async def film_package_delivery(project_id: str, req: FilmPackageRequest):
    """Bundle a project's ship-ready outputs into a downloadable zip:
    the final mixed cut (or silent, if no music), CREDITS.md, and a
    manifest with the render metadata. Returns a download URL under
    ``/static/films/<pid>/`` so the client can just navigate to it."""
    from filmmaker import projects as _fp, packaging as _pkg, licensing
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")

    # Fold the character list into credits if the caller wants it.
    characters = None
    if req.include_characters:
        cast_art = proj.read_artifact("characters")  # type: ignore[arg-type]
        if cast_art and isinstance(cast_art.get("characters"), list):
            characters = cast_art["characters"]

    entitlement = licensing.check_entitlement()
    watermarked = not (
        entitlement.valid and
        (entitlement.tier in {"pro", "studio"}
         or entitlement.has("watermark_removal"))
    )

    out_dir = os.path.join(EXPORTS_DIR, project_id)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"delivery-{project_id}.zip")
    result = _pkg.build_delivery_bundle(
        proj, FILMS_DIR, out_path,
        characters=characters,
        entitlement_tier=entitlement.tier,
        watermarked=watermarked,
    )
    return {
        "download_url": f"/api/v1/films/{project_id}/package/download",
        "size_bytes": result.size_bytes,
        "included_files": result.included_files,
        "warning": result.warning,
        "watermarked": watermarked,
    }


@app.get("/api/v1/films/{project_id}/package/download")
async def film_package_download(project_id: str):
    """Serve the delivery zip through the auth-gated API path instead
    of /static/films (which is auth-exempt)."""
    from fastapi.responses import FileResponse
    out_path = os.path.join(EXPORTS_DIR, project_id, f"delivery-{project_id}.zip")
    if not os.path.exists(out_path):
        raise HTTPException(404, "Delivery bundle not built yet")
    return FileResponse(
        out_path,
        media_type="application/zip",
        filename=os.path.basename(out_path),
    )


@app.get("/api/v1/films/{project_id}/export")
async def film_export(project_id: str):
    """Zip the whole project directory (artifacts, logs, meta) into a
    portable ``.studioproj`` bundle streamed back to the caller. This
    is the file to hand to a collaborator so they can import it on
    another machine."""
    from fastapi.responses import FileResponse
    from filmmaker import projects as _fp, packaging as _pkg
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    out_dir = os.path.join(EXPORTS_DIR, project_id)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir,
                            f"{project_id}{_pkg.EXPORT_SUFFIX}")
    _pkg.build_project_export(proj, out_path)
    return FileResponse(
        out_path,
        media_type="application/zip",
        filename=os.path.basename(out_path),
    )


@app.post("/api/v1/films/import")
async def film_import(file: UploadFile = File(...),
                      title_override: Optional[str] = None):
    """Materialize a project from an uploaded ``.studioproj`` bundle.
    A fresh project id is minted so importing the same file twice
    produces two independent copies - no clobbering."""
    from filmmaker import projects as _fp, packaging as _pkg
    import tempfile

    fd, tmp = tempfile.mkstemp(suffix=_pkg.EXPORT_SUFFIX,
                               dir=os.path.join(FILMS_DIR))
    try:
        with os.fdopen(fd, "wb") as f:
            content = await file.read()
            f.write(content)
        try:
            result = _pkg.import_project(
                tmp, _fp.films_root(OUTPUT_DIR),
                title_override=title_override,
            )
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(status_code=400, detail=str(e))
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    proj = _fp.load(OUTPUT_DIR, result.project_id)
    return {
        "project": _film_meta_dict(proj),
        "state": _film_state_dict(proj),
        "source_project_id": result.source_project_id,
    }


@app.post("/api/v1/films/{project_id}/gates")
async def film_set_gates(project_id: str, req: FilmSetGatesRequest):
    from filmmaker import projects as _fp
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    state = proj.state
    state.gates.update({k: bool(v) for k, v in req.gates.items()})
    proj.save_state(state)
    return {"gates": state.gates}


@app.get("/api/v1/films/{project_id}/events")
async def film_events(project_id: str, tail: int = 200):
    """Historical events (tail of events.jsonl). Live stream uses the WS below."""
    from filmmaker import projects as _fp
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        raise HTTPException(404, "Project not found")
    return {"events": proj.read_events(tail=tail)}


@app.websocket("/api/v1/films/{project_id}/stream")
async def film_stream(websocket: WebSocket, project_id: str):
    """Push orchestrator events to the panel as they happen."""
    import asyncio
    from filmmaker import projects as _fp, orchestrator as _fo
    if not await _ws_authorized(websocket):
        return
    await websocket.accept()
    try:
        proj = _fp.load(OUTPUT_DIR, project_id)
    except FileNotFoundError:
        await websocket.close(code=4404)
        return
    # Send a snapshot so the client can render immediately without an extra fetch.
    await websocket.send_json({"type": "snapshot", "state": _film_state_dict(proj)})
    # Replay the last few events so freshly-opened tabs still see the recent history.
    for ev in proj.read_events(tail=50):
        try:
            await websocket.send_json({"type": "event", "event": ev})
        except Exception:
            return

    loop = asyncio.get_event_loop()
    queue: "asyncio.Queue[Dict]" = asyncio.Queue()

    def _listener(ev: Dict) -> None:
        # `_listener` fires from the orchestrator's own thread. Hop back into
        # the WS event loop to enqueue safely.
        try:
            loop.call_soon_threadsafe(queue.put_nowait, ev)
        except RuntimeError:
            pass  # loop shutting down

    unsub = _fo.manager.subscribe(project_id, _listener)
    try:
        while True:
            try:
                ev = await asyncio.wait_for(queue.get(), timeout=30.0)
                await websocket.send_json({"type": "event", "event": ev})
            except asyncio.TimeoutError:
                # heartbeat - also gives us a chance to notice a client disconnect
                try:
                    await websocket.send_json({"type": "ping"})
                except Exception:
                    return
    except WebSocketDisconnect:
        return
    finally:
        unsub()


# Load .env file on startup
_env_file = os.path.join(ROOT_DIR, ".env")
if os.path.exists(_env_file):
    with open(_env_file, "r", encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _val = _line.split("=", 1)
                os.environ.setdefault(_key.strip(), _val.strip())

if __name__ == "__main__":
    import uvicorn

    # Loopback by default. To expose on the LAN, set STUDIOLITE_HOST=0.0.0.0
    # (or a specific NIC address) - and understand that anyone on that
    # network can then use whatever the API can do. Auth still applies.
    host = os.environ.get("STUDIOLITE_HOST", "127.0.0.1")
    port = int(os.environ.get("STUDIOLITE_PORT", "8000"))
    if _AUTH_ENABLED:
        logger.info(
            "StudioLite API auth ON  |  bind=%s  |  token file=%s",
            host, AUTH_FILE,
        )
    else:
        logger.warning(
            "StudioLite API auth OFF (STUDIOLITE_AUTH=off) - anyone who "
            "reaches %s can call every endpoint.", host,
        )
    uvicorn.run(app, host=host, port=port)
