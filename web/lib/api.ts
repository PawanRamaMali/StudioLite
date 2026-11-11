const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

// The API token is baked in at build time (NEXT_PUBLIC_API_TOKEN), served
// at runtime by the root layout's meta tag (STUDIOLITE_API_TOKEN, set by
// the launchers), or read from browser storage. When all are absent,
// requests still go out headerless - the server will 401 if auth is
// enabled, and the UI can then surface the auth-status probe to ask the
// user for it.
const _buildToken =
  typeof process !== "undefined" && process.env
    ? process.env.NEXT_PUBLIC_API_TOKEN || ""
    : "";
const TOKEN_STORAGE_KEY = "studiolite.api_token";
export const TOKEN_META_NAME = "studiolite-api-token";

export function getApiToken(): string {
  if (_buildToken) return _buildToken;
  if (typeof window === "undefined") return "";
  const meta = document.querySelector<HTMLMetaElement>(`meta[name="${TOKEN_META_NAME}"]`);
  if (meta?.content) return meta.content;
  try {
    return window.localStorage.getItem(TOKEN_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

export function setApiToken(token: string): void {
  if (typeof window === "undefined") return;
  try {
    if (token) window.localStorage.setItem(TOKEN_STORAGE_KEY, token);
    else window.localStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // Storage failed (private mode, quota) - the caller can retry.
  }
}

// Plain fetch() plus the auth header, for panels that call the backend
// directly instead of through apiFetch. Only use it for backend URLs.
export function authFetch(input: string, init?: RequestInit): Promise<Response> {
  const token = getApiToken();
  if (!token) return fetch(input, init);
  const headers = new Headers(init?.headers);
  if (!headers.has("X-StudioLite-Token")) headers.set("X-StudioLite-Token", token);
  return fetch(input, { ...init, headers });
}

// Browsers can't set headers on a WebSocket handshake (or on <a href> /
// <audio src>), so the server also takes the token as `?token=`.
export function withApiToken(url: string): string {
  const t = getApiToken();
  if (!t) return url;
  return `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(t)}`;
}

export interface AuthStatus {
  auth_enabled: boolean;
  auth_file_hint?: string | null;
  header: string;
  ws_query: string;
}

export const getAuthStatus = () => apiFetch<AuthStatus>("/api/v1/system/auth-status");

export interface Job {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  message: string;
  result?: Record<string, unknown>;
  error?: string;
  created_at: number;
  elapsed: number;
}

export interface SystemStatus {
  status: string;
  gpu: {
    available: boolean;
    gpu_name?: string;
    total_vram_gb?: number;
    free_vram_gb?: number;
    cuda_version?: string;
    message?: string;
  };
  capabilities: {
    cuda: boolean;
    platform: "windows" | "linux" | "darwin" | string;
    features: {
      video_generation: boolean;
      qwen_edit: boolean;
      lipsync: boolean;
      local_sdxl: boolean;
      local_character_portrait: boolean;
    };
  };
  active_jobs: number;
  total_jobs: number;
  output_dir?: string;
}

async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options?.headers as Record<string, string> | undefined),
  };
  const token = getApiToken();
  if (token && !headers["X-StudioLite-Token"]) {
    headers["X-StudioLite-Token"] = token;
  }
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `API error: ${res.status}`);
  }
  return res.json();
}

// System
export const getSystemStatus = () => apiFetch<SystemStatus>("/api/v1/system/status");
export const getEngines = () => apiFetch<Record<string, unknown>>("/api/v1/system/engines");

export interface LLMBackendInfo {
  configured: boolean;
  reachable: boolean;
  host: string | null;
  default_model: string;
  env_var: string | null;
}

export const getLLMBackends = () =>
  apiFetch<{ backends: Record<string, LLMBackendInfo> }>("/api/v1/system/llm-backends");

// Models
export interface ModelInventoryItem {
  key: string;
  name: string;
  installed: boolean;
  vram_min: number;
  engine: string;
  modes: string[];
  quality: string;
  speed: string;
  built_in: boolean;
  active_job: string | null;
}
export const getModelInventory = () =>
  apiFetch<{ models: ModelInventoryItem[]; installed_count: number; total_count: number }>(
    "/api/v1/models/inventory"
  );

export const downloadModel = (modelKey: string) =>
  apiFetch<Job>(`/api/v1/models/${encodeURIComponent(modelKey)}/download`, { method: "POST" });

export const deleteModel = (modelKey: string) =>
  apiFetch<{ key: string; hf_id: string; freed_bytes: number; found: boolean }>(
    `/api/v1/models/${encodeURIComponent(modelKey)}`,
    { method: "DELETE" }
  );

// Unified cross-backend model registry (CLIP, Whisper, YuNet/SFace, SDXL,
// Wan, MusicGen, AudioLDM, Real-ESRGAN, Piper, …). Pure disk-check: no
// download is triggered by hitting /registry or /open-folder.
export type ModelRegistryKind =
  | "text" | "image" | "video" | "audio" | "face" | "other";

export interface ModelRegistryRow {
  id: string;
  name: string;
  kind: ModelRegistryKind;
  description: string;
  backend_tag: string;
  min_size_bytes: number;
  source_url: string;
  notes: string;
  expected_path: string;
  present: boolean;
  size_bytes: number;
  matched_path: string | null;
}

export interface ModelRegistrySummary {
  total: number;
  present: number;
  missing: number;
  bytes_on_disk: number;
}

export const getModelRegistry = () =>
  apiFetch<{ models: ModelRegistryRow[]; summary: ModelRegistrySummary }>(
    "/api/v1/models/registry"
  );

export const openModelFolder = (modelId: string) =>
  apiFetch<{ model_id: string; expected_path: string; folder: string; exists: boolean }>(
    `/api/v1/models/${encodeURIComponent(modelId)}/open-folder`,
    { method: "POST" }
  );

// Jobs
export interface JobListEntry {
  job_id: string;
  kind: string;
  status: Job["status"];
  progress: number;
  message: string;
  created_at: number;
  elapsed: number;
}
export interface JobList {
  jobs: JobListEntry[];
  total: number;
}
export const getJob = (id: string) => apiFetch<Job>(`/api/v1/jobs/${id}`);
export const listJobs = (limit = 50) => apiFetch<JobList>(`/api/v1/jobs?limit=${limit}`);
export const cancelJob = (id: string) =>
  apiFetch<Job>(`/api/v1/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" });
export const jobDownloadUrl = (id: string) => withApiToken(`${API_BASE}/api/v1/jobs/${encodeURIComponent(id)}/download`);

// Generation
export const generateText2Video = (params: {
  prompt: string;
  negative_prompt?: string;
  engine?: string;
  model?: string;
  num_frames?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  fps?: number;
  seed?: number | null;
}) => apiFetch<Job>("/api/v1/generate/text2video", { method: "POST", body: JSON.stringify(params) });

export const generateStory = (params: Record<string, unknown>) =>
  apiFetch<Job>("/api/v1/generate/story", { method: "POST", body: JSON.stringify(params) });

// Audio
export interface TTSParams {
  text: string;
  voice?: string;
  engine?: string;
  persona?: string;
  speed?: number;
  pitch?: number;
  volume?: number;
  output_format?: "wav" | "mp3";
}
export const generateTTS = (params: TTSParams) =>
  apiFetch<Job>("/api/v1/audio/tts", { method: "POST", body: JSON.stringify(params) });

export const generateSFX = (params: { sfx_type: string; prompt?: string; duration?: number }) =>
  apiFetch<Job>("/api/v1/audio/sfx", { method: "POST", body: JSON.stringify(params) });

export interface PersonaInfo {
  id: string;
  label: string;
  voice: string;
  speed: number;
  pitch: number;
  volume: number;
  description: string;
}
export interface VoiceInfo {
  id: string;
  model: string;
  quality: string;
  gender: string;
  accent: string;
}
export const getAudioVoices = () =>
  apiFetch<{ personas: PersonaInfo[]; voices: VoiceInfo[] }>("/api/v1/audio/voices");

// Multipart-upload helper for file-based audio endpoints
async function uploadAudio<T>(path: string, file: File, extraFormData?: Record<string, string>): Promise<T> {
  const fd = new FormData();
  fd.append("file", file);
  if (extraFormData) {
    for (const [k, v] of Object.entries(extraFormData)) fd.append(k, v);
  }
  const res = await fetch(`${API_BASE}${path}`, { method: "POST", body: fd });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Upload error: ${res.status}`);
  }
  return res.json();
}
export const isolateVoice = (file: File) => uploadAudio<Job>("/api/v1/audio/isolate", file);
export const normalizeAudio = (file: File, target_db: number) =>
  uploadAudio<Job>(`/api/v1/audio/normalize?target_db=${target_db}`, file);

export type DenoiseMethod = "afftdn" | "anlmdn";
export interface DenoiseParams {
  method?: DenoiseMethod;
  noise_reduction_db?: number;  // -1 .. -97 (afftdn), typically -20..-30
  noise_floor_db?: number;      // -20 .. -80 (afftdn)
  smoothing?: number;           // 0.0001 .. 0.05 (anlmdn)
  output_format?: "wav" | "mp3";
}
export const denoiseAudio = (file: File, params: DenoiseParams = {}) => {
  const q = new URLSearchParams();
  if (params.method) q.set("method", params.method);
  if (params.noise_reduction_db != null) q.set("noise_reduction_db", String(params.noise_reduction_db));
  if (params.noise_floor_db != null) q.set("noise_floor_db", String(params.noise_floor_db));
  if (params.smoothing != null) q.set("smoothing", String(params.smoothing));
  if (params.output_format) q.set("output_format", params.output_format);
  return uploadAudio<Job>(`/api/v1/audio/denoise?${q.toString()}`, file);
};

export type EqPreset =
  | "flat" | "bass_boost" | "bass_cut" | "vocal_boost"
  | "treble_boost" | "treble_cut" | "rock" | "pop" | "podcast" | "radio";
export interface EqualizerParams {
  preset?: EqPreset;
  gains_db?: number[];  // length 10, per band, -18..+18
  output_format?: "wav" | "mp3";
}
export const EQ_BANDS_HZ = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000] as const;
export const equalizerAudio = (file: File, params: EqualizerParams = {}) => {
  const q = new URLSearchParams();
  if (params.preset) q.set("preset", params.preset);
  if (params.gains_db && params.gains_db.length) q.set("gains_csv", params.gains_db.join(","));
  if (params.output_format) q.set("output_format", params.output_format);
  return uploadAudio<Job>(`/api/v1/audio/equalizer?${q.toString()}`, file);
};

export interface BackgroundMusicParams {
  music_volume?: number;
  voice_volume?: number;
  duck?: boolean;
  duck_threshold?: number;
  duck_ratio?: number;
  fade_in?: number;
  fade_out?: number;
  loop_music?: boolean;
  output_format?: "wav" | "mp3";
}
export const mixBackgroundMusic = async (
  voice: File,
  music: File,
  params: BackgroundMusicParams = {},
): Promise<Job> => {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined) continue;
    q.set(k, String(v));
  }
  const fd = new FormData();
  fd.append("voice", voice);
  fd.append("music", music);
  const res = await fetch(`${API_BASE}/api/v1/audio/background-music?${q.toString()}`, {
    method: "POST", body: fd,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Upload error: ${res.status}`);
  }
  return res.json();
};

export type CollageLayout =
  | "hstack_2" | "vstack_2" | "hstack_3" | "vstack_3"
  | "grid_2x2" | "grid_3x3" | "pip";
export interface CollageParams {
  video_paths: string[];
  layout?: CollageLayout;
  cell_width?: number;
  cell_height?: number;
  fps?: number;
  background?: string;
  pip_position?: "top-left" | "top-right" | "bottom-left" | "bottom-right";
  pip_scale?: number;
  audio?: "first" | "mix" | "drop";
  crf?: number;
}
export const buildCollage = (params: CollageParams) =>
  apiFetch<Job>("/api/v1/edit/collage", {
    method: "POST",
    body: JSON.stringify(params),
  });

export interface SceneDetectParams {
  video_path: string;
  threshold?: number;
  min_scene_length?: number;
  extract_thumbnails?: boolean;
  thumb_width?: number;
}
export interface Scene {
  index: number;
  start: number;
  end: number;
  duration: number;
  score: number;
  thumbnail_url: string | null;
}
export const detectScenes = (params: SceneDetectParams) =>
  apiFetch<Job>("/api/v1/edit/scene-detect", {
    method: "POST",
    body: JSON.stringify(params),
  });

export interface PromptPreset {
  id: string;
  name: string;
  category: string;
  description?: string;
  positive_prompt?: string;
  negative_prompt?: string;
  recommended_settings?: Record<string, unknown>;
  tags?: string[];
  builtin?: boolean;
}
export interface PresetLibrary {
  builtin: PromptPreset[];
  user: PromptPreset[];
  categories: string[];
}
export const listPresets = () => apiFetch<PresetLibrary>("/api/v1/presets");

export const savePreset = (preset: Partial<PromptPreset> & { name: string }) =>
  apiFetch<PromptPreset>("/api/v1/presets", {
    method: "POST",
    body: JSON.stringify(preset),
  });

export const deletePreset = (id: string) =>
  apiFetch<{ deleted: boolean; id: string }>(`/api/v1/presets/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });

export interface StreamInfo {
  index: number;
  codec_type?: "video" | "audio" | string;
  codec_name?: string;
  codec_long_name?: string;
  width?: number;
  height?: number;
  pix_fmt?: string;
  fps?: number | null;
  has_bframes?: number;
  aspect_ratio?: string;
  sample_rate?: number;
  channels?: number;
  channel_layout?: string;
  bit_rate?: number | null;
}
export interface VideoInfoResult {
  ok: boolean;
  error?: string;
  install_hint?: string;
  info?: {
    path: string;
    format_name: string;
    duration: number | null;
    size_bytes: number | null;
    bitrate: number | null;
    streams: StreamInfo[];
    video: StreamInfo | null;
    audio: StreamInfo | null;
  };
}
export const inspectVideo = (video_path: string) =>
  apiFetch<VideoInfoResult>("/api/v1/edit/info", {
    method: "POST",
    body: JSON.stringify({ video_path }),
  });

// Video edit utilities
export interface EditUploadResponse {
  video_path: string;
  filename: string;
  size_bytes: number;
}

export interface EditAudioUploadResponse {
  audio_path: string;
  filename: string;
  size_bytes: number;
}

// Uploads go through a bespoke helper because `apiFetch` sets a JSON
// content-type header that clobbers the multipart boundary the browser
// picks. Still inject the auth token if we have one.
async function _uploadFile<T>(path: string, file: File): Promise<T> {
  const fd = new FormData();
  fd.append("file", file);
  const headers: Record<string, string> = {};
  const token = getApiToken();
  if (token) headers["X-StudioLite-Token"] = token;
  const res = await fetch(`${API_BASE}${path}`, { method: "POST", headers, body: fd });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Upload failed: ${res.status}`);
  }
  return res.json();
}

export const uploadEditVideo = (file: File) =>
  _uploadFile<EditUploadResponse>("/api/v1/edit/upload", file);

export const uploadEditAudio = (file: File) =>
  _uploadFile<EditAudioUploadResponse>("/api/v1/edit/upload-audio", file);

export const upscaleVideo = (params: {
  video_path: string;
  scale: 1 | 2 | 3 | 4;
  preset: string;
  backend?: "auto" | "lanczos" | "realesrgan" | "seedvr2";
}) =>
  apiFetch<Job>("/api/v1/edit/upscale", { method: "POST", body: JSON.stringify(params) });

export const captionVideo = (params: {
  video_path: string;
  srt_path?: string | null;
  language?: string | null;
  font_name?: string;
  font_size?: number;
  font_color?: string;
  outline_color?: string;
  outline_width?: number;
  bold?: boolean;
  italic?: boolean;
  position?: "top" | "middle" | "bottom";
  margin_v?: number;
}) =>
  apiFetch<Job>("/api/v1/edit/caption", { method: "POST", body: JSON.stringify(params) });

// Keyframe animation ------------------------------------------------------

export interface ImageUploadResponse {
  image_path: string;
  url: string;
  size_bytes: number;
}

export const uploadImage = (file: File) =>
  _uploadFile<ImageUploadResponse>("/api/v1/images/upload", file);

export const animateKeyframes = (params: {
  start_image_path: string;
  end_image_path: string;
  frames: number;
  fps: number;
  easing: string;
  method: string;
}) => apiFetch<Job>("/api/v1/edit/keyframe-animate", {
  method: "POST", body: JSON.stringify(params),
});

// Timeline / NLE ---------------------------------------------------------

export interface TimelineClipInput {
  video_path: string;
  in_point: number;
  out_point: number;
}

export interface TimelineRenderParams {
  clips: TimelineClipInput[];
  fps: number;
  width: number;
  height: number;
  codec: "h264" | "h265" | "prores";
  quality: "high" | "medium" | "low";
  apply_watermark: boolean;
}

export const renderTimeline = (params: TimelineRenderParams) =>
  apiFetch<Job>("/api/v1/edit/timeline-render", {
    method: "POST", body: JSON.stringify(params),
  });

// Licensing --------------------------------------------------------------

export interface LicenseStatus {
  valid: boolean;
  tier: "free" | "pro" | "studio" | string;
  features: string[];
  licensee: string;
  expires_at: number;
  reason: string;
  warning: string;
  device_fingerprint: string;
}

export const getLicenseStatus = () =>
  apiFetch<LicenseStatus>("/api/v1/system/license");

export const extractVideoAudio = (params: { video_path: string; format: "wav" | "mp3" }) =>
  apiFetch<Job>("/api/v1/edit/extract-audio", { method: "POST", body: JSON.stringify(params) });

export const removeVideoAudio = (params: { video_path: string }) =>
  apiFetch<Job>("/api/v1/edit/remove-audio", { method: "POST", body: JSON.stringify(params) });

export const compressVideo = (params: { video_path: string; preset: "high" | "medium" | "low" }) =>
  apiFetch<Job>("/api/v1/edit/compress", { method: "POST", body: JSON.stringify(params) });

export const rotateFlipVideo = (params: {
  video_path: string;
  rotate: 0 | 90 | 180 | 270;
  flip: "none" | "horizontal" | "vertical";
}) => apiFetch<Job>("/api/v1/edit/rotate-flip", { method: "POST", body: JSON.stringify(params) });

export const reverseVideo = (params: { video_path: string; include_audio: boolean }) =>
  apiFetch<Job>("/api/v1/edit/reverse", { method: "POST", body: JSON.stringify(params) });

export const loopVideo = (params: { video_path: string; count: number }) =>
  apiFetch<Job>("/api/v1/edit/loop", { method: "POST", body: JSON.stringify(params) });

export const stabilizeVideo = (params: { video_path: string; shakiness: number; accuracy: number }) =>
  apiFetch<Job>("/api/v1/edit/stabilize", { method: "POST", body: JSON.stringify(params) });

export const colorCorrectVideo = (params: {
  video_path: string;
  brightness: number;
  contrast: number;
  saturation: number;
  hue: number;
}) => apiFetch<Job>("/api/v1/edit/color-correction", { method: "POST", body: JSON.stringify(params) });

export const regionEffectVideo = (params: {
  video_path: string;
  x: number;
  y: number;
  width: number;
  height: number;
  mode: "blur" | "pixelate";
  strength: number;
}) => apiFetch<Job>("/api/v1/edit/region-effect", { method: "POST", body: JSON.stringify(params) });

export const pictureInPictureVideo = (params: {
  video_path: string;
  overlay_path: string;
  position: "top_left" | "top_right" | "bottom_left" | "bottom_right" | "center";
  size_percent: number;
  margin: number;
}) => apiFetch<Job>("/api/v1/edit/picture-in-picture", { method: "POST", body: JSON.stringify(params) });

export const backgroundMusicVideo = (params: {
  video_path: string;
  audio_path: string;
  music_volume: number;
  video_volume: number;
}) => apiFetch<Job>("/api/v1/edit/background-music", { method: "POST", body: JSON.stringify(params) });

export const speedVideo = (params: { video_path: string; speed: number; keep_audio: boolean }) =>
  apiFetch<Job>("/api/v1/edit/speed", { method: "POST", body: JSON.stringify(params) });

export const gifVideo = (params: {
  video_path: string;
  start_time: number;
  duration: number;
  fps: number;
  width: number;
}) => apiFetch<Job>("/api/v1/edit/gif", { method: "POST", body: JSON.stringify(params) });

export type ChromaKeyMode = "transparent" | "color" | "image" | "video";

export const chromaKeyRemove = (params: {
  video_path: string;
  mode?: ChromaKeyMode;
  key_color?: string;
  similarity?: number;
  blend?: number;
  out_width?: number;
  out_height?: number;
  fps?: number;
  audio?: "copy" | "drop";
  background_color?: string;
  background_path?: string;
}) =>
  apiFetch<Job>("/api/v1/edit/chroma-key", { method: "POST", body: JSON.stringify(params) });

export type SlideshowTransition =
  | "none" | "fade" | "wipeleft" | "wiperight" | "slideleft" | "slideright"
  | "dissolve" | "pixelize" | "circleopen" | "radial" | "smoothleft";
export type SlideshowKenBurns =
  | "none" | "zoom-in" | "zoom-out" | "pan-left" | "pan-right";

export const buildSlideshow = (params: {
  images: string[];
  per_image_duration?: number;
  durations?: number[];
  width?: number;
  height?: number;
  fps?: number;
  transition?: SlideshowTransition;
  transition_duration?: number;
  kenburns?: SlideshowKenBurns;
  audio_path?: string;
  audio_volume?: number;
}) =>
  apiFetch<Job>("/api/v1/edit/slideshow", { method: "POST", body: JSON.stringify(params) });

// The endpoint accepts three modes; EditPanel still calls the single-mode
// shape (video_path + timestamp) and that keeps working because every
// other field is server-side-defaulted.
export type ThumbnailMode = "single" | "multiple" | "grid";
export type ThumbnailOverlayPosition =
  | "top-left" | "top-right" | "bottom-left" | "bottom-right" | "center";

export const thumbnailVideo = (params: {
  video_path: string;
  mode?: ThumbnailMode;
  timestamp?: number;
  timestamps?: number[];
  cols?: number;
  rows?: number;
  width?: number;
  overlay_path?: string;
  overlay_position?: ThumbnailOverlayPosition;
  overlay_opacity?: number;
}) =>
  apiFetch<Job>("/api/v1/edit/thumbnail", { method: "POST", body: JSON.stringify(params) });

// Characters
export const generateCharacterPortrait = (params: {
  name: string;
  description: string;
  visual_prompt?: string;
  views?: string[];
  style?: string;
  register_ip_adapter?: boolean;
}) => apiFetch<Job>("/api/v1/characters/generate-portrait", { method: "POST", body: JSON.stringify(params) });

export const getCharacterPortraits = (charName: string) =>
  apiFetch<{ character: string; portraits: { filename: string; url: string; view: string }[] }>(
    `/api/v1/characters/portraits/${encodeURIComponent(charName)}`
  );

// Download
export const getDownloadUrl = (jobId: string) => withApiToken(`${API_BASE}/api/v1/jobs/${jobId}/download`);

// Trigger a real file download in the browser, preserving panel state.
// The native `download` attribute on <a> is ignored cross-origin unless the
// server sends Content-Disposition: attachment, so we fetch as blob and
// click a synthetic anchor with an object URL - works for any URL the
// browser can fetch (CORS permitting).
export async function downloadBlob(url: string, suggestedName?: string): Promise<void> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Fetch failed: ${res.status} ${res.statusText}`);
  const blob = await res.blob();
  const objectUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = objectUrl;
  a.download = suggestedName || url.split(/[\\/?#]/).pop() || "download";
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

// Static assets
export const getPortraitUrl = (relativePath: string) => `${API_BASE}${relativePath}`;
export const getImageUrl = (relativePath: string) => `${API_BASE}${relativePath}`;

// Images Studio
export const getImagesCatalog = () => apiFetch<{
  providers: { id: string; name: string; description: string }[];
  models: { id: string; name: string; path: string | null }[];
  sizes: { id: string; name: string; width: number; height: number }[];
  styles: string[];
  fooocus_styles: string[];
  edit_techniques: { id: string; name: string; description: string }[];
  qwen_edit_available: boolean;
  default_negatives: Record<string, string>;
  rembg_available: boolean;
  realesrgan_available: boolean;
}>("/api/v1/images/catalog");

export const enhancePrompt = (params: {
  prompt: string;
  style?: string | null;
  mode?: string;
  image_path?: string | null;
  negative_prompt?: string | null;
}) =>
  apiFetch<{ original: string; enhanced: string; negative: string; image_caption: string; mode: string }>(
    "/api/v1/images/enhance-prompt",
    { method: "POST", body: JSON.stringify(params) },
  );

export const generateImage = (params: Record<string, unknown>) =>
  apiFetch<Job>("/api/v1/images/generate", { method: "POST", body: JSON.stringify(params) });

export const editImage = (params: Record<string, unknown>) =>
  apiFetch<Job>("/api/v1/images/edit", { method: "POST", body: JSON.stringify(params) });

export const inpaintImage = (params: Record<string, unknown>) =>
  apiFetch<Job>("/api/v1/images/inpaint", { method: "POST", body: JSON.stringify(params) });

export const variationImage = (params: Record<string, unknown>) =>
  apiFetch<Job>("/api/v1/images/variation", { method: "POST", body: JSON.stringify(params) });

export const upscaleImage = (params: Record<string, unknown>) =>
  apiFetch<Job>("/api/v1/images/upscale", { method: "POST", body: JSON.stringify(params) });

export const removeBgImage = (params: { image_path: string }) =>
  apiFetch<Job>("/api/v1/images/remove-bg", { method: "POST", body: JSON.stringify(params) });

export const getImagesHistory = (limit = 50) =>
  apiFetch<{ images: { filename: string; path: string; url: string; size_bytes: number; mtime: number }[] }>(
    `/api/v1/images/history?limit=${limit}`,
  );

// uploadImage lives up in the edit section - same helper handles both.

// ---------------------------------------------------------------------------
// Film Studio
// ---------------------------------------------------------------------------

export type FilmStageKey =
  | "producer" | "screenwriter" | "story_editor" | "breakdown"
  | "storyboard" | "cinematographer"
  | "voice_cast" | "character_portraits" | "voice_actor"
  | "shots" | "motion_shots" | "transitions" | "editor"
  | "ambient" | "composer" | "sound_design" | "mixer"
  | "colorist" | "titles" | "upscale" | "lipsync" | "continuity"
  // Any newer stage added server-side falls through as a plain string.
  | (string & {});

export type FilmStageStatus =
  | "pending" | "running" | "paused" | "done"
  | "failed" | "stale" | "needs_review";

export interface FilmStageSpec {
  key: FilmStageKey;
  label: string;
  description: string;
  gated_by_default: boolean;
}

export interface FilmConfig {
  llm_backend: string;
  llm_model: string;
  llm_host: string | null;
  style: "stylized" | "photoreal";
  target_minutes: number;
  quality: "draft" | "standard" | "high" | "ultra";
  // Backend picks - every one is optional; the server keeps its own defaults.
  sdxl_variant?: "turbo" | "base" | "z-image-turbo" | "flux-schnell" | "omnigen2" | string;
  motion_backend?: "auto" | "svd" | "animatediff" | "wan" | "wan22" | "wan21_flf2v" | "framepack" | "ltx" | "kenburns" | string;
  voice_backend?: "piper" | "xtts" | "indextts2" | "qwen3tts" | "chatterbox" | string;
  music_backend?: "musicgen" | "acestep" | string;
  upscale_backend?: "none" | "realesrgan" | string;
  lipsync_backend?: "none" | "musetalk" | "latentsync" | "echomimicv3" | string;
  transitions_backend?: "none" | "wan21_flf2v" | string;
  per_stage: Record<string, Record<string, unknown>>;
}

export interface FilmMeta {
  id: string;
  title: string;
  brief: string;
  created_at: number;
  updated_at: number;
  config: FilmConfig;
}

export interface FilmState {
  stage_status: Record<FilmStageKey, FilmStageStatus>;
  current_stage: FilmStageKey | null;
  is_paused: boolean;
  pause_requested: boolean;
  last_error: string | null;
  gates: Partial<Record<FilmStageKey, boolean>>;
  started_at: number | null;
  finished_at: number | null;
}

export interface FilmDetail {
  project: FilmMeta;
  state: FilmState;
  artifacts: Partial<Record<FilmStageKey, Record<string, unknown>>>;
  final_url: string | null;         // silent slideshow (editor stage output)
  final_mixed_url: string | null;   // mixed cut with dialogue + score (mixer stage output)
}

export interface FilmListItem {
  id: string;
  title: string;
  brief: string;
  created_at: number;
  updated_at: number;
}

export const filmListStages = () =>
  apiFetch<{ stages: FilmStageSpec[] }>("/api/v1/films/stages");

export const filmList = () =>
  apiFetch<{ projects: FilmListItem[] }>("/api/v1/films");

// Starter templates for the "new film" screen. Static catalog from the
// backend — hitting /templates is cheap and the result rarely changes.
export interface FilmTemplate {
  id: string;
  name: string;
  description: string;
  category: "narrative" | "explainer" | "promo" | "experimental" | (string & {});
  target_minutes: number;
  style: string;
  quality: string;
  sdxl_variant: string;
  motion_backend: string;
  voice_backend: string;
  music_backend: string;
  sample_brief: string;
  brief_placeholder: string;
  tags: string[];
}

export const filmListTemplates = () =>
  apiFetch<{ templates: FilmTemplate[] }>("/api/v1/films/templates");

export const filmCreateFromTemplate = (params: {
  template_id: string;
  title?: string;
  brief_override?: string;
  config_override?: Partial<FilmConfig>;
}) =>
  apiFetch<{ project: FilmMeta; state: FilmState; template: FilmTemplate }>(
    "/api/v1/films/from-template",
    { method: "POST", body: JSON.stringify(params) }
  );

export const filmCreate = (params: { brief: string; title?: string; config?: Partial<FilmConfig> }) =>
  apiFetch<{ project: FilmMeta; state: FilmState }>("/api/v1/films", {
    method: "POST",
    body: JSON.stringify(params),
  });

export const filmGet = (id: string) =>
  apiFetch<FilmDetail>(`/api/v1/films/${encodeURIComponent(id)}`);

export const filmDelete = (id: string) =>
  apiFetch<{ deleted: string }>(`/api/v1/films/${encodeURIComponent(id)}`, { method: "DELETE" });

export const filmRun = (id: string) =>
  apiFetch<{ started: boolean; state: FilmState }>(
    `/api/v1/films/${encodeURIComponent(id)}/run`, { method: "POST" }
  );

export const filmPause = (id: string) =>
  apiFetch<{ pause_requested: boolean; state: FilmState }>(
    `/api/v1/films/${encodeURIComponent(id)}/pause`, { method: "POST" }
  );

export const filmRewind = (id: string, stage: FilmStageKey) =>
  apiFetch<{ rewound_to: FilmStageKey; state: FilmState }>(
    `/api/v1/films/${encodeURIComponent(id)}/rewind/${encodeURIComponent(stage)}`, { method: "POST" }
  );

export const filmEditArtifact = (id: string, stage: FilmStageKey, data: unknown) =>
  apiFetch<{ state: FilmState; artifact: unknown }>(
    `/api/v1/films/${encodeURIComponent(id)}/artifact/${encodeURIComponent(stage)}`,
    { method: "PUT", body: JSON.stringify({ data }) }
  );

export const filmPatchConfig = (id: string, patch: Partial<FilmConfig>) =>
  apiFetch<{ project: FilmMeta; state: FilmState; affected_stages: FilmStageKey[] }>(
    `/api/v1/films/${encodeURIComponent(id)}/config`,
    { method: "PATCH", body: JSON.stringify({ patch }) }
  );

export const filmSetGates = (id: string, gates: Partial<Record<FilmStageKey, boolean>>) =>
  apiFetch<{ gates: Record<string, boolean> }>(
    `/api/v1/films/${encodeURIComponent(id)}/gates`,
    { method: "POST", body: JSON.stringify({ gates }) }
  );

export function filmStreamUrl(id: string): string {
  const wsBase = API_BASE.replace(/^http/, "ws");
  return withApiToken(`${wsBase}/api/v1/films/${encodeURIComponent(id)}/stream`);
}

export const FILM_API_BASE = API_BASE;

// ---------------------------------------------------------------------------
// Backend registry (per-stage swappable models)
// ---------------------------------------------------------------------------

export interface BackendQuantVariant {
  format: string;
  vram_gb: number;
  source_url?: string;
  notes?: string;
}

export interface BackendSpec {
  stage: string;
  name: string;
  license: string;
  available: "shipping" | "roadmap" | (string & {});
  min_vram_gb_fp16: number | null;
  cloud_burst: boolean;
  base_model: string;
  quant_variants: BackendQuantVariant[];
  source_url: string;
  notes: string;
}

export interface BackendsResponse {
  backends: BackendSpec[];
  cloud_providers: Record<string, boolean>;
}

export const listBackends = (stage?: string) =>
  apiFetch<BackendsResponse>(
    `/api/v1/backends${stage ? `?stage=${encodeURIComponent(stage)}` : ""}`,
  );

// ---------------------------------------------------------------------------
// VBench 2.0 scorecard
// ---------------------------------------------------------------------------

export interface VBenchCapability {
  dimension: string;
  capability: string;
  score: number | null;
  scorer_names: string[];
  details: Record<string, unknown>;
}

export interface VBenchDimension {
  dimension: string;
  score: number | null;
  capabilities: VBenchCapability[];
}

export interface VBenchClip {
  clip_path: string;
  dimensions: VBenchDimension[];
  overall: number | null;
}

export interface VBenchScorecard {
  clip_count: number;
  per_clip: VBenchClip[];
  aggregate: VBenchDimension[];
  overall: number | null;
}

export const filmVbench = (id: string, refresh = false) =>
  apiFetch<VBenchScorecard>(
    `/api/v1/films/${encodeURIComponent(id)}/vbench${refresh ? "?refresh=true" : ""}`,
  );

export interface VBenchCorpusCapability {
  capability: string;
  dimension: string | null;
  prompt_count: number;
  known: boolean;
}

export interface VBenchCorpusSummary {
  corpus_dir: string | null;
  exists: boolean;
  total_prompts: number;
  capabilities: VBenchCorpusCapability[];
  missing_capabilities: string[];
}

export const vbenchCorpus = (dir?: string) =>
  apiFetch<VBenchCorpusSummary>(
    `/api/v1/vbench/corpus${dir ? `?dir=${encodeURIComponent(dir)}` : ""}`,
  );

// ---------------------------------------------------------------------------
// Local lipsync-eval matrix
// ---------------------------------------------------------------------------

export interface LipsyncClipMetric {
  metric: string;
  value: number | null;
  higher_is_better: boolean;
}

export interface LipsyncClipResult {
  reference_video: string;
  candidate_video: string;
  audio: string | null;
  metrics: LipsyncClipMetric[];
}

export interface LipsyncBackendRow {
  backend: string;
  clip_count: number;
  rendered_count: number;
  metrics: Record<string, number | null>;
  per_clip: LipsyncClipResult[];
}

export interface LipsyncMatrixScorecard {
  corpus_count: number;
  backends: LipsyncBackendRow[];
  ranking: Record<string, string[]>;
}

export interface LipsyncEvalRequest {
  project_id: string;
  corpus: { reference?: string | null; audio?: string | null }[];
  backends?: string[];
}

export const lipsyncEval = (req: LipsyncEvalRequest) =>
  apiFetch<LipsyncMatrixScorecard>("/api/v1/lipsync/eval", {
    method: "POST",
    body: JSON.stringify(req),
  });

// ---------------------------------------------------------------------------
// Library
// ---------------------------------------------------------------------------

export interface LibraryStats {
  videos: number;
  roots: number;
  total_bytes: number;
  hashed: number;
  phashed: number;
  transcribed?: number;
  video_count?: number;
  image_count?: number;
}

export interface LibraryRoot {
  id: number;
  path: string;
  include_glob: string;
  exclude_glob: string;
  added_at: number;
  video_count: number;
}

export interface LibraryVideo {
  id: number;
  root_id: number | null;
  abs_path: string;
  rel_path: string;
  size_bytes: number;
  mtime: number;
  sha256: string | null;
  phash_hex: string | null;
  duration_sec: number | null;
  width: number | null;
  height: number | null;
  codec: string | null;
  fps: number | null;
  added_at: number;
  scanned_at: number | null;
  missing: boolean;
  // T2 content-index fields; absent on rows that haven't been embedded.
  tags?: { tag: string; score: number }[];
  cluster_id?: number | null;
  embedded?: boolean;
  // "video" or "image"; legacy rows without the column read back as "video".
  kind?: "video" | "image";
  // Speech-to-text index - true when a whisper transcript is stored.
  transcribed?: boolean;
  transcript_language?: string | null;
}

export type LibraryMediaKind = "video" | "image";

export interface LibraryCluster {
  kind: "exact" | "near";
  key: string;
  members: LibraryVideo[];
}

export interface LibraryDuplicates {
  exact_clusters: LibraryCluster[];
  near_clusters: LibraryCluster[];
  near_threshold: number;
  exact_saveable_bytes: number;
  near_saveable_bytes: number;
}

export interface LibraryScanResp {
  job_id: string;
  root_ids: number[];
}

export const libraryStats = () => apiFetch<LibraryStats>("/api/v1/library/stats");
export const libraryListRoots = () => apiFetch<{ roots: LibraryRoot[] }>("/api/v1/library/roots");
export const libraryAddRoot = (path: string, opts?: { include_glob?: string; exclude_glob?: string }) =>
  apiFetch<{ root_id: number; roots: LibraryRoot[] }>(
    "/api/v1/library/roots",
    { method: "POST", body: JSON.stringify({ path, ...opts }) },
  );
export const libraryAddRootsBatch = (paths: string[], opts?: { include_glob?: string; exclude_glob?: string }) =>
  apiFetch<{ added: { path: string; root_id: number }[]; skipped: { path: string; reason: string }[]; roots: LibraryRoot[] }>(
    "/api/v1/library/roots/batch",
    { method: "POST", body: JSON.stringify({ paths, ...opts }) },
  );
export const libraryDeleteRoot = (root_id: number) =>
  apiFetch<{ deleted: number; roots: LibraryRoot[] }>(
    `/api/v1/library/roots/${root_id}`, { method: "DELETE" },
  );

export const libraryListVideos = (params?: {
  limit?: number; offset?: number; root_id?: number; q?: string; include_missing?: boolean;
  kind?: LibraryMediaKind;
}) => {
  const qs = new URLSearchParams();
  if (params?.limit != null) qs.set("limit", String(params.limit));
  if (params?.offset != null) qs.set("offset", String(params.offset));
  if (params?.root_id != null) qs.set("root_id", String(params.root_id));
  if (params?.q) qs.set("q", params.q);
  if (params?.include_missing) qs.set("include_missing", "true");
  if (params?.kind) qs.set("kind", params.kind);
  const suffix = qs.toString() ? `?${qs}` : "";
  return apiFetch<{ total: number; videos: LibraryVideo[] }>(`/api/v1/library/videos${suffix}`);
};

export interface LibraryCleanupResult {
  removed: string[];
  remaining_empty: string[];
  count_removed: number;
  dry_run: boolean;
}

export const libraryCleanupEmptyFolders = (opts?: { root_ids?: number[]; dry_run?: boolean }) =>
  apiFetch<LibraryCleanupResult>("/api/v1/library/cleanup/empty-folders", {
    method: "POST",
    body: JSON.stringify({
      root_ids: opts?.root_ids ?? null,
      dry_run: opts?.dry_run ?? false,
    }),
  });

export const libraryDeleteVideo = (video_id: number, delete_file = false) =>
  apiFetch<{ deleted_index: boolean; file_deleted: boolean; file_error: string | null }>(
    `/api/v1/library/videos/${video_id}?delete_file=${delete_file}`, { method: "DELETE" },
  );

export const libraryDuplicates = (near_threshold = 8) =>
  apiFetch<LibraryDuplicates>(`/api/v1/library/duplicates?near_threshold=${near_threshold}`);

export type KeeperStrategy = "largest" | "smallest" | "oldest" | "newest" | "shortest_path";

export interface LibraryDeletionPlan {
  strategy: KeeperStrategy;
  near_threshold: number;
  clusters: Array<{
    kind: "exact" | "near";
    key: string;
    keeper: LibraryVideo;
    delete: LibraryVideo[];
    delete_bytes: number;
  }>;
  total_delete_files: number;
  total_delete_bytes: number;
  delete_ids: number[];
}

export const libraryDeletionPlan = (opts: {
  include_exact?: boolean;
  include_near?: boolean;
  near_threshold?: number;
  keeper_strategy?: KeeperStrategy;
  cluster_keeper_overrides?: Record<string, number>;
}) =>
  apiFetch<LibraryDeletionPlan>("/api/v1/library/duplicates/plan", {
    method: "POST",
    body: JSON.stringify({
      include_exact: opts.include_exact ?? true,
      include_near:  opts.include_near  ?? true,
      near_threshold: opts.near_threshold ?? 8,
      keeper_strategy: opts.keeper_strategy ?? "largest",
      cluster_keeper_overrides: opts.cluster_keeper_overrides ?? null,
    }),
  });

export interface LibraryBatchDeleteResult {
  results: Array<{
    id: number;
    abs_path?: string;
    status: "ok" | "failed" | "skipped";
    reason?: string;
    removed_index?: boolean;
    file_deleted?: boolean;
    file_error?: string | null;
  }>;
  files_deleted: number;
  bytes_freed: number;
  folders_removed?: string[];
}

export const libraryBatchDelete = (video_ids: number[], delete_file: boolean,
                                   remove_empty_folders = true) =>
  apiFetch<LibraryBatchDeleteResult>("/api/v1/library/videos/batch-delete", {
    method: "POST",
    body: JSON.stringify({ video_ids, delete_file, remove_empty_folders }),
  });

export const libraryStartScan = (root_ids?: number[]) =>
  apiFetch<LibraryScanResp>("/api/v1/library/scan", {
    method: "POST",
    body: JSON.stringify(root_ids && root_ids.length ? { root_ids } : {}),
  });

export function libraryThumbUrl(video_id: number): string {
  // Auth is enforced by middleware for /api routes. Token query param works
  // both for GETs and for the img src (browsers can't set custom headers there).
  const t = getApiToken();
  return `${API_BASE}/api/v1/library/videos/${video_id}/thumb${t ? `?token=${encodeURIComponent(t)}` : ""}`;
}

export function libraryStreamUrl(video_id: number): string {
  const t = getApiToken();
  return `${API_BASE}/api/v1/library/videos/${video_id}/stream${t ? `?token=${encodeURIComponent(t)}` : ""}`;
}

// ---- T2: content index (CLIP embeddings + search + clusters) ------------

export interface LibraryIndexStats extends LibraryStats {
  embedded: number;
  embed_model: string;
  embed_dim: number;
  error?: string;
}

export interface LibrarySearchHit {
  video: LibraryVideo;
  score: number;
}

export interface LibraryClusterSummary {
  id: number;
  label: string;
  size: number;
  preview: LibraryVideo | null;
  member_ids: number[];
}

export const libraryIndexStats = () => apiFetch<LibraryIndexStats>("/api/v1/library/index-stats");

export const libraryStartEmbed = (with_tags = true) =>
  apiFetch<{ job_id: string }>("/api/v1/library/embed", {
    method: "POST",
    body: JSON.stringify({ with_tags }),
  });

export const librarySearch = (query: string, opts?: { top_k?: number; min_score?: number }) =>
  apiFetch<{ query: string; hits: LibrarySearchHit[] }>("/api/v1/library/search", {
    method: "POST",
    body: JSON.stringify({ query, top_k: opts?.top_k ?? 24, min_score: opts?.min_score ?? 0.15 }),
  });

export const libraryBuildClusters = (k?: number) =>
  apiFetch<{ clusters: LibraryClusterSummary[] }>("/api/v1/library/cluster", {
    method: "POST",
    body: JSON.stringify({ k: k ?? null }),
  });

export const libraryClusterMembers = (cluster_id: number, limit = 60) =>
  apiFetch<{ cluster_id: number; videos: LibraryVideo[] }>(
    `/api/v1/library/cluster/${cluster_id}?limit=${limit}`,
  );

// ---- T3: enhance ---------------------------------------------------------

export type LibraryEnhancePreset = "fast_2x" | "quality_2x" | "ultra_4x" | "anime_4x";

export interface LibraryEnhanceRecommendation {
  preset: LibraryEnhancePreset;
  reason: string;
  priority: number;
  face_restore: boolean;
}

export interface LibraryEnhanceRecommendResponse {
  video_id: number;
  recommendations: LibraryEnhanceRecommendation[];
  face_restore_available: boolean;
  presets: LibraryEnhancePreset[];
}

export const libraryEnhanceRecommend = (video_id: number) =>
  apiFetch<LibraryEnhanceRecommendResponse>(
    `/api/v1/library/videos/${video_id}/enhance-recommend`,
  );

export const libraryStartEnhance = (video_id: number, preset: LibraryEnhancePreset,
                                    face_restore = false) =>
  apiFetch<{ job_id: string }>(
    `/api/v1/library/videos/${video_id}/enhance`,
    { method: "POST", body: JSON.stringify({ preset, face_restore }) },
  );

// ---- Speech-to-text index ------------------------------------------------

export interface LibraryTranscriptSegment {
  start: number;
  end: number;
  text: string;
}

export interface LibraryTranscript {
  language?: string;
  text: string;
  segments: LibraryTranscriptSegment[];
  empty?: boolean;
  _model?: string;
  _at?: number;
}

export interface LibraryTranscriptHit {
  video: LibraryVideo;
  snippet: string;   // FTS5 snippet with match wrapped in ⟪…⟫
  rank: number;
}

export const libraryStartTranscribe = (opts?: { model_size?: string; language?: string | null }) =>
  apiFetch<{ job_id: string }>("/api/v1/library/transcribe", {
    method: "POST",
    body: JSON.stringify({
      model_size: opts?.model_size ?? "tiny",
      language: opts?.language ?? null,
    }),
  });

export const libraryGetTranscript = (video_id: number) =>
  apiFetch<{ video_id: number; transcript: LibraryTranscript }>(
    `/api/v1/library/videos/${video_id}/transcript`,
  );

export const libraryDeleteTranscript = (video_id: number) =>
  apiFetch<{ cleared: number }>(
    `/api/v1/library/videos/${video_id}/transcript`, { method: "DELETE" },
  );

export const librarySearchTranscripts = (query: string, limit = 24) =>
  apiFetch<{ query: string; hits: LibraryTranscriptHit[] }>(
    "/api/v1/library/search-transcripts",
    { method: "POST", body: JSON.stringify({ query, limit }) },
  );

// ---- Faces: detect + cluster into persons --------------------------------

export interface LibraryFacesSettings {
  enabled: boolean;
  models_present: boolean;
  model: string;
  dim: number;
}

export interface LibraryPerson {
  id: number;
  name: string | null;
  face_count: number;
  cover_face_id: number | null;
  cover_thumb: string | null;
  created_at: number;
  updated_at: number;
}

export interface LibraryPersonFace {
  id: number;
  video_id: number;
  t_sec: number;
  x: number;
  y: number;
  w: number;
  h: number;
  det_score: number;
  thumb_path: string | null;
  abs_path: string;
  duration_sec: number | null;
}

export interface LibraryPersonDetail {
  id: number;
  name: string | null;
  face_count: number;
  cover_face_id: number | null;
  created_at: number;
  updated_at: number;
  faces: LibraryPersonFace[];
}

export const libraryFacesSettings = () =>
  apiFetch<LibraryFacesSettings>("/api/v1/library/faces/settings");

export const libraryFacesSettingsUpdate = (enabled: boolean) =>
  apiFetch<{ enabled: boolean }>(
    "/api/v1/library/faces/settings",
    { method: "PUT", body: JSON.stringify({ enabled }) },
  );

export const libraryFacesIndex = () =>
  apiFetch<{ job_id: string }>(
    "/api/v1/library/faces/index", { method: "POST" },
  );

export const libraryFacesRecluster = () =>
  apiFetch<{ persons_before: number; persons_after: number; faces: number; kept_names: number }>(
    "/api/v1/library/faces/recluster", { method: "POST" },
  );

export const libraryListPersons = () =>
  apiFetch<{ persons: LibraryPerson[] }>("/api/v1/library/persons");

export const libraryGetPerson = (id: number, limit = 60) =>
  apiFetch<LibraryPersonDetail>(
    `/api/v1/library/persons/${id}?limit_faces=${limit}`,
  );

export const libraryRenamePerson = (id: number, name: string | null) =>
  apiFetch<{ renamed: number; name: string | null }>(
    `/api/v1/library/persons/${id}/name`,
    { method: "PATCH", body: JSON.stringify({ name }) },
  );

export const libraryForgetPerson = (id: number, remember_as_forgotten = false) =>
  apiFetch<{ faces_removed: number; thumbs_removed: number }>(
    `/api/v1/library/persons/${id}/forget?remember_as_forgotten=${remember_as_forgotten}`,
    { method: "DELETE" },
  );

export const libraryFacesWipeAll = () =>
  apiFetch<{ faces_removed: number; thumbs_removed: number; persons_removed: number }>(
    "/api/v1/library/faces", { method: "DELETE" },
  );

// The face thumbnails are stored under /static/library/face_thumbs by filename.
export function libraryFaceThumbUrl(thumb_path: string | null): string {
  if (!thumb_path) return "";
  const base = thumb_path.split(/[\\/]/).pop() || "";
  const t = getApiToken();
  return `${API_BASE}/static/library/face_thumbs/${encodeURIComponent(base)}${t ? `?token=${encodeURIComponent(t)}` : ""}`;
}

// ---- Batch re-encode of legacy formats ------------------------------------

export type LibraryReencodeTarget = "h264" | "h265";

export interface LibraryLegacyVideosResponse {
  target_codecs: LibraryReencodeTarget[];
  legacy_codecs: string[];
  videos: LibraryVideo[];
  total: number;
  total_bytes: number;
}

export interface LibraryReencodeOptions {
  video_ids?: number[] | null;
  target_codec?: LibraryReencodeTarget;
  crf?: number;
  replace_original?: boolean;
}

export const libraryLegacyVideos = (limit = 1000) =>
  apiFetch<LibraryLegacyVideosResponse>(
    `/api/v1/library/legacy-videos?limit=${limit}`,
  );

export const libraryStartReencode = (opts: LibraryReencodeOptions = {}) =>
  apiFetch<{ job_id: string; count: number }>(
    "/api/v1/library/reencode",
    {
      method: "POST",
      body: JSON.stringify({
        video_ids: opts.video_ids ?? null,
        target_codec: opts.target_codec ?? "h264",
        crf: opts.crf ?? 20,
        replace_original: opts.replace_original ?? false,
      }),
    },
  );

export const LIBRARY_API_BASE = API_BASE;

// ---------------------------------------------------------------------------
// Video format presets (Reels / Shorts / TikTok / Square / Feed / Landscape)
// ---------------------------------------------------------------------------
export interface VideoFormatPreset {
  id: string;
  label: string;
  aspect: string;
  width: number;
  height: number;
  gen_width: number;
  gen_height: number;
  max_duration_s: number;
  target_fps: number;
  max_bitrate_mbps: number;
  audio_lufs: number;
  safe_zone_px: { top: number; right: number; bottom: number; left: number };
  notes: string;
}

export const listFormats = () =>
  apiFetch<{ formats: VideoFormatPreset[] }>("/api/v1/formats");

// Social export
export type SocialFitMode = "pad_blur" | "pad_black" | "crop" | "stretch";

export interface SocialExportParams {
  video_path: string;
  format_id: string;
  fit_mode?: SocialFitMode;
  subtitle_path?: string;
  normalize_loudness?: boolean;
  max_duration_s?: number | null;
  caption_font_size_pct?: number;
  upscale?: boolean;
  upscale_factor?: 2 | 3 | 4;
  upscale_backend?: "lanczos" | "realesrgan";
}

export const exportSocial = (params: SocialExportParams) =>
  apiFetch<Job>("/api/v1/export/social", {
    method: "POST",
    body: JSON.stringify(params),
  });

// Beat templates
export interface BeatTemplate {
  id: string;
  label: string;
  description: string;
  beat_count: number;
  min_duration_s: number;
  max_duration_s: number;
}

export interface BeatStub {
  role: string;
  title: string;
  directive: string;
  duration: number;
}

export const listBeatTemplates = () =>
  apiFetch<{ templates: BeatTemplate[] }>("/api/v1/beats");

export const previewBeatTemplate = (template_id: string, total_duration_s = 30) =>
  apiFetch<{ template_id: string; stubs: BeatStub[]; pacing_hint: string }>(
    `/api/v1/beats/${encodeURIComponent(template_id)}/preview?total_duration_s=${total_duration_s}`,
    { method: "POST" },
  );

// Beat detection on audio tracks
export interface AudioBeats {
  bpm: number;
  beats_s: number[];
  downbeats_s: number[];
  confidence: number;
  source: "librosa" | "fallback";
}

export const detectAudioBeats = (audio_path: string) =>
  apiFetch<AudioBeats>("/api/v1/audio/beats", {
    method: "POST",
    body: JSON.stringify({ audio_path }),
  });

export const snapTimesToBeats = (times_s: number[], beats_s: number[], tolerance_s = 0.15) =>
  apiFetch<{ snapped: number[] }>("/api/v1/audio/snap-to-beats", {
    method: "POST",
    body: JSON.stringify({ times_s, beats_s, tolerance_s }),
  });

// Karaoke / word-highlight captions
export interface KaraokeWord { word: string; start: number; end: number }

export interface KaraokeCaptionsParams {
  segments?: Record<string, unknown>[];
  words?: KaraokeWord[];
  font_name?: string;
  font_size?: number;
  primary_color?: string;
  highlight_color?: string;
  outline_color?: string;
  outline_width?: number;
  bold?: boolean;
  max_words_per_line?: number;
  video_width?: number;
  video_height?: number;
  margin_v?: number;
}

export const buildKaraokeCaptions = (params: KaraokeCaptionsParams) =>
  apiFetch<{ ass_path: string; word_count: number }>("/api/v1/captions/karaoke", {
    method: "POST",
    body: JSON.stringify(params),
  });

// Low-res preview (proxy render for iteration)
export interface PreviewParams {
  prompt: string;
  engine?: string;
  aspect?: string;
  target_duration_s?: number;
  seed?: number | null;
}

export const previewGenerate = (params: PreviewParams) =>
  apiFetch<Job>("/api/v1/preview/generate", {
    method: "POST",
    body: JSON.stringify(params),
  });

export const previewDefaults = (engine: string) =>
  apiFetch<Record<string, unknown>>(`/api/v1/preview/defaults?engine=${encodeURIComponent(engine)}`);

// Motion brush: arrow strokes -> prompt suffix
export interface MotionStrokeInput {
  x0: number; y0: number; x1: number; y1: number; label?: string;
}

export interface MotionBrushParams {
  strokes: MotionStrokeInput[];
  base_prompt?: string;
  min_length?: number;
}

export const applyMotionBrush = (params: MotionBrushParams) =>
  apiFetch<{ suffix: string; final_prompt: string; stroke_count: number }>(
    "/api/v1/motion-brush/apply",
    { method: "POST", body: JSON.stringify(params) },
  );

// AudioLDM2 / Stable Audio Open ambient-audio generation
export interface AmbientStatus {
  backends: string[];
  available: boolean;
  install_hint: string;
}

export interface AmbientAudioParams {
  prompt: string;
  duration_s?: number;
  negative_prompt?: string;
  num_inference_steps?: number;
  guidance_scale?: number;
  sample_rate?: number;
  backend?: "auto" | "audioldm2" | "stable_audio";
  seed?: number | null;
}

export const ambientStatus = () =>
  apiFetch<AmbientStatus>("/api/v1/audio/ambient/status");

export const generateAmbient = (params: AmbientAudioParams) =>
  apiFetch<Job>("/api/v1/audio/ambient", {
    method: "POST",
    body: JSON.stringify(params),
  });

// PuLID identity-anchored scene image
export interface IdentityStatus {
  pulid_available: boolean;
  fallback: string;
  install_hint: string;
}

export interface IdentityGenerateParams {
  reference_image: string;
  prompt: string;
  negative_prompt?: string;
  width?: number;
  height?: number;
  num_inference_steps?: number;
  guidance_scale?: number;
  id_scale?: number;
  seed?: number | null;
}

export const identityStatus = () =>
  apiFetch<IdentityStatus>("/api/v1/identity/status");

export const generateWithIdentity = (params: IdentityGenerateParams) =>
  apiFetch<Job>("/api/v1/generate/identity", {
    method: "POST",
    body: JSON.stringify(params),
  });

// Audio-driven talking-head generation
export interface TalkingHeadStatus {
  backends: string[];
  available: boolean;
  install_hint: string;
}

export interface TalkingHeadParams {
  image_path: string;
  audio_path: string;
  backend?: "auto" | "sadtalker" | "hallo3";
  expression_scale?: number;
  guidance_scale?: number;
  inference_steps?: number;
}

export const talkingHeadStatus = () =>
  apiFetch<TalkingHeadStatus>("/api/v1/talking-head/status");

export const generateTalkingHead = (params: TalkingHeadParams) =>
  apiFetch<Job>("/api/v1/generate/talking-head", {
    method: "POST",
    body: JSON.stringify(params),
  });

// Character library
export interface StoredCharacter {
  id: string;
  name: string;
  appearance: string;
  description: string;
  style: string;
  portrait_url: string;
  ip_adapter_id: string;
  updated_at: number;
}

export const listCharacters = () =>
  apiFetch<{ characters: StoredCharacter[] }>("/api/v1/characters");

export const deleteCharacter = (name: string) =>
  apiFetch<{ status: string; name: string }>(
    `/api/v1/characters/${encodeURIComponent(name)}`,
    { method: "DELETE" },
  );

// -----------------------------------------------------------------------------
// Scene Builder (Neural 3D Render)
// -----------------------------------------------------------------------------

export interface SceneTemplate {
  id: string;
  description: string;
}

export interface CameraKeyframe {
  t: number;
  loc: [number, number, number];
  target: [number, number, number];
  fov: number;
  focus_distance?: number;
}

export interface ObjectKeyframe {
  t: number;
  loc: [number, number, number];
  rot_euler: [number, number, number];
  scale: [number, number, number];
}

export interface SceneObjectSpec {
  name: string;
  template: string;
  material: string;
  keyframes: ObjectKeyframe[];
  asset_path?: string | null;
}

export interface LightSpec {
  kind: string;
  loc: [number, number, number];
  rot_euler: [number, number, number];
  energy: number;
  color: [number, number, number];
  size: number;
}

export interface SceneSpec {
  duration: number;
  fps: number;
  resolution: [number, number];
  camera_track: CameraKeyframe[];
  objects: SceneObjectSpec[];
  lights: LightSpec[];
  hdri: string | null;
  world_color: [number, number, number];
  cycles_samples: number;
  engine: string;
  denoiser: string;
}

export interface SceneRenderRequest {
  scene_spec?: SceneSpec | null;
  template?: string | null;
  template_overrides?: Record<string, unknown>;
  prompt: string;
  negative_prompt?: string;
  style_ref_path?: string | null;
  refine_strength?: number;
  seed?: number | null;
  steps?: number;
  guidance_scale?: number;
  cn_depth_scale?: number;
  cn_canny_scale?: number;
  temporal_mode?: "per_frame" | "animatediff";
  chunk_size?: number;
  chunk_overlap?: number;
}

export const listSceneTemplates = () =>
  apiFetch<{ templates: SceneTemplate[] }>("/api/v1/scene/templates");

export const previewScene = (req: SceneRenderRequest) =>
  apiFetch<{ scene_spec: SceneSpec; num_frames: number }>(
    "/api/v1/scene/preview",
    { method: "POST", body: JSON.stringify(req) },
  );

export const renderScene = (req: SceneRenderRequest) =>
  apiFetch<{ job_id: string }>(
    "/api/v1/scene/render",
    { method: "POST", body: JSON.stringify(req) },
  );

export interface StoryboardScene {
  template: string;
  template_overrides?: Record<string, unknown>;
  prompt: string;
  negative_prompt?: string | null;
}

export interface StoryboardRequest {
  scenes: StoryboardScene[];
  refine_strength?: number;
  seed?: number | null;
  steps?: number;
  guidance_scale?: number;
  cn_depth_scale?: number;
  cn_canny_scale?: number;
  temporal_mode?: "per_frame" | "animatediff";
  chunk_size?: number;
  chunk_overlap?: number;
  shared_negative_prompt?: string;
}

export const renderStoryboard = (req: StoryboardRequest) =>
  apiFetch<{ job_id: string }>(
    "/api/v1/scene/storyboard",
    { method: "POST", body: JSON.stringify(req) },
  );
