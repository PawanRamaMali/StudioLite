"use client";

import { useEffect, useMemo, useState } from "react";
import dynamic from "next/dynamic";
import {
  Play, RefreshCw, Box, Camera, Sparkles, Loader2, Plus, Trash2,
  Film, ArrowUp, ArrowDown, Zap,
} from "lucide-react";

import PanelLayout from "@/components/PanelLayout";
import { Button } from "@/components/ui/Button";
import { Card } from "@/components/ui/Card";
import {
  listSceneTemplates,
  previewScene,
  renderScene,
  renderStoryboard,
  jobDownloadUrl,
  type SceneTemplate,
  type SceneSpec,
  type SceneRenderRequest,
  type StoryboardScene,
  type StoryboardRequest,
} from "@/lib/api";
import { useJobPoll } from "@/lib/hooks/useJobPoll";

const SceneViewport = dynamic(
  () => import("@/components/scene-builder/SceneViewport"),
  { ssr: false, loading: () => <ViewportSkeleton /> },
);

const DEFAULT_PROMPTS: Record<string, string> = {
  // The hero paper plane is locked by the Blender IDMask + raw-pixel paste
  // in neural_render._composite_hero_mask, so the SDXL prompt does NOT
  // need to describe it — and MUST not, because any "paper plane" tokens
  // in the positive make SDXL paint extra planes on nearby canny edges
  // (building parapets, awnings). Describe the scene only.
  paper_plane_city:
    "A rainy neon city at dusk, viewed down an avenue of brick and glass highrises. Cinematic film look, shallow depth of field, soft falling rain streaks, warm orange sodium streetlamps, cool cyan neon signs, reflections on wet asphalt, volumetric atmospheric haze, 35mm film grain.",
  forest_walk:
    "Walk through a sunlit pine forest. Shafts of golden volumetric light through tall trees, soft moss and pine-needle ground, slow dolly push, cinematic haze, 35mm film grain.",
  product_shot:
    "Studio product shot on a seamless white background. Soft rim light, shallow depth of field, premium advertising look, subtle film grain.",
  room_interior:
    "Cozy room interior at golden hour, warm practical lamps, a single hero object rotating slowly, cinematic grade, soft volumetric light from a window.",
};

// Negative prompt locked across all templates. Hero objects (paper plane,
// leaf) are already pixel-faithfully composited from the raw Blender render
// via the IDMask pipeline, so we aggressively ban SDXL from inventing any
// aircraft/origami-shaped hallucinations on background canny edges.
const DEFAULT_NEGATIVE_PROMPT =
  "low quality, blurry, watermark, text, distorted, " +
  "paper plane, paper airplane, origami, origami bird, origami crane, " +
  "airplane, aircraft, toy plane, cartoon plane, folded paper, " +
  "flying object, bird, drone, kite";

const PRESETS: { id: string; label: string; strength: number; steps: number }[] = [
  // Strength bumped across the board after a test render showed strength=0.5
  // barely moved the pixels (avg RGB shift ~0.3 %) — the refine was closer to
  // an atmospheric overlay than a real resurfacing pass.
  { id: "faithful", label: "Faithful", strength: 0.45, steps: 28 },
  { id: "balanced", label: "Balanced", strength: 0.65, steps: 32 },
  { id: "painterly", label: "Painterly", strength: 0.8, steps: 38 },
];

/** Pre-built story templates. Each produces a full reel of a target length. */
const STORY_PRESETS: { id: string; label: string; total: number; scenes: Omit<StoryboardScene, "negative_prompt">[] }[] = [
  {
    id: "neon_paper_30",
    label: "Neon Paper · 30s",
    total: 30,
    scenes: [
      { template: "city_establish", template_overrides: { duration: 6 },
        prompt: "A paper plane launched into a rainy neon city at dusk. Wide establishing shot, warm orange sodium lights reflecting on wet pavement, cyan neon signs, cinematic haze." },
      { template: "city_track", template_overrides: { duration: 6 },
        prompt: "Low-angle tracking shot of the paper plane weaving between skyscrapers. Motion blur on building lights, shallow depth of field, moody blue hour grade." },
      { template: "forest_walk", template_overrides: { duration: 6 },
        prompt: "The plane drifts into a misty forest clearing. Shafts of golden evening light through tall pines, soft moss ground, dust particles in the air." },
      { template: "city_overhead", template_overrides: { duration: 6 },
        prompt: "Plane rises back above the city. Hero overhead shot, neon reflections stretched across wet streets, warm practical window lights." },
      { template: "product_shot", template_overrides: { duration: 6 },
        prompt: "Final hero beauty shot of the paper plane on a seamless dark background. Soft rim light, premium ad look, slow push-in, shallow depth of field." },
    ],
  },
  {
    id: "forest_calm_45",
    label: "Forest Calm · 45s",
    total: 45,
    scenes: [
      { template: "forest_walk", template_overrides: { duration: 8 },
        prompt: "Slow dolly through a sunlit pine forest at golden hour. Soft volumetric shafts of light, moss-covered ground, gentle particles in the air." },
      { template: "forest_walk", template_overrides: { duration: 8 },
        prompt: "Low angle through tall ferns, dappled light, backlit leaves glowing. Shallow depth of field, cinematic." },
      { template: "room_interior", template_overrides: { duration: 8 },
        prompt: "A cozy cabin interior at golden hour, warm practical lamps, wooden beams, slow rotation around a hero object on the table." },
      { template: "forest_walk", template_overrides: { duration: 8 },
        prompt: "Camera lifts above the tree canopy at dusk, orange and teal sky, mist in the valleys. Drone pullback." },
      { template: "product_shot", template_overrides: { duration: 8 },
        prompt: "Beauty close-up of a single pine cone on dark velvet. Rim light, shallow depth of field, premium advertising look." },
      { template: "room_interior", template_overrides: { duration: 5 },
        prompt: "Final shot: the lit cabin window seen from outside, snow or mist drifting past, warm light spilling out." },
    ],
  },
  {
    id: "product_60",
    label: "Product Reveal · 60s",
    total: 60,
    scenes: [
      { template: "product_shot", template_overrides: { duration: 10 },
        prompt: "Dark studio, single key light. A hero object is slowly rotating on a black acrylic surface. Dramatic rim, premium ad grade." },
      { template: "product_shot", template_overrides: { duration: 10 },
        prompt: "Macro close-up detail pass across the object's surface. Soft bounce fill, visible micro-textures, shallow depth of field." },
      { template: "paper_plane_city", template_overrides: { duration: 10 },
        prompt: "Cutaway: the product's paper origami cousin flies through a neon city. Playful visual rhyme with the hero shot." },
      { template: "room_interior", template_overrides: { duration: 10 },
        prompt: "Lifestyle scene: the object sits on a wooden desk by a window at golden hour, warm practical lamp, cozy interior." },
      { template: "product_shot", template_overrides: { duration: 10 },
        prompt: "Return to the studio hero shot, now with soft mist and a tighter spotlight. Camera slowly pushes in." },
      { template: "product_shot", template_overrides: { duration: 10 },
        prompt: "Final beauty logo frame: the object centered, deep black background, soft rim, pristine advertising finish." },
    ],
  },
];

function ViewportSkeleton() {
  return (
    <div className="h-full grid place-items-center text-sm text-zinc-500">
      <div className="flex items-center gap-2">
        <Loader2 className="w-4 h-4 animate-spin" />
        Loading viewport...
      </div>
    </div>
  );
}

type Mode = "single" | "script";

interface ScriptScene extends StoryboardScene {
  key: string;        // react key, not sent to server
  duration: number;   // mirrors template_overrides.duration for easy editing
}

function newScriptScene(templateId: string, duration = 6): ScriptScene {
  return {
    key: Math.random().toString(36).slice(2, 10),
    template: templateId,
    template_overrides: { duration },
    duration,
    prompt: DEFAULT_PROMPTS[templateId] || "",
  };
}

export default function SceneBuilderPanel() {
  const [mode, setMode] = useState<Mode>("single");
  const [templates, setTemplates] = useState<SceneTemplate[]>([]);
  const [templateId, setTemplateId] = useState<string>("paper_plane_city");
  const [prompt, setPrompt] = useState<string>(DEFAULT_PROMPTS.paper_plane_city);
  const [negativePrompt, setNegativePrompt] = useState<string>(
    DEFAULT_NEGATIVE_PROMPT
  );
  const [strength, setStrength] = useState(0.65);
  const [steps, setSteps] = useState(32);
  const [seed, setSeed] = useState(42);
  const [temporalMode, setTemporalMode] = useState<"per_frame" | "animatediff">("per_frame");
  const [duration, setDuration] = useState(3);

  // Script-mode state
  const [script, setScript] = useState<ScriptScene[]>([]);
  const [activeScriptIdx, setActiveScriptIdx] = useState(0);

  const [spec, setSpec] = useState<SceneSpec | null>(null);
  const [tNorm, setTNorm] = useState(0.5);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const job = useJobPoll(jobId);

  useEffect(() => {
    listSceneTemplates()
      .then((r) => setTemplates(r.templates))
      .catch((e) => setError(String(e)));
  }, []);

  // In script mode, the viewport shows the currently-selected script scene.
  const previewTemplate = mode === "script" && script[activeScriptIdx]
    ? script[activeScriptIdx].template
    : templateId;
  const previewDuration = mode === "script" && script[activeScriptIdx]
    ? script[activeScriptIdx].duration
    : duration;

  useEffect(() => {
    let cancelled = false;
    previewScene({
      template: previewTemplate,
      template_overrides: { duration: previewDuration },
      prompt: "preview",
    })
      .then((r) => { if (!cancelled) setSpec(r.scene_spec); })
      .catch((e) => { if (!cancelled) setError(String(e)); });
    return () => { cancelled = true; };
  }, [previewTemplate, previewDuration]);

  const applyPreset = (preset: (typeof PRESETS)[number]) => {
    setStrength(preset.strength);
    setSteps(preset.steps);
  };

  const applyStoryPreset = (preset: (typeof STORY_PRESETS)[number]) => {
    setMode("script");
    setScript(preset.scenes.map((s) => ({
      key: Math.random().toString(36).slice(2, 10),
      template: s.template,
      template_overrides: s.template_overrides,
      duration: Number((s.template_overrides as { duration?: number } | undefined)?.duration ?? 6),
      prompt: s.prompt,
    })));
    setActiveScriptIdx(0);
  };

  const addScene = () => {
    setScript((xs) => {
      const next = [...xs, newScriptScene(templateId, 6)];
      setActiveScriptIdx(next.length - 1);
      return next;
    });
  };

  const removeScene = (idx: number) => {
    setScript((xs) => xs.filter((_, i) => i !== idx));
    setActiveScriptIdx((i) => Math.max(0, Math.min(i, script.length - 2)));
  };

  const moveScene = (idx: number, dir: -1 | 1) => {
    setScript((xs) => {
      const j = idx + dir;
      if (j < 0 || j >= xs.length) return xs;
      const copy = xs.slice();
      [copy[idx], copy[j]] = [copy[j], copy[idx]];
      return copy;
    });
    setActiveScriptIdx((i) => {
      if (i === idx) return idx + dir;
      if (i === idx + dir) return idx;
      return i;
    });
  };

  const patchScene = (idx: number, patch: Partial<ScriptScene>) => {
    setScript((xs) => xs.map((s, i) => {
      if (i !== idx) return s;
      const merged = { ...s, ...patch };
      if (patch.duration !== undefined) {
        merged.template_overrides = { ...s.template_overrides, duration: patch.duration };
      }
      if (patch.template !== undefined && !patch.prompt) {
        merged.prompt = s.prompt || DEFAULT_PROMPTS[patch.template] || "";
      }
      return merged;
    }));
  };

  const totalScriptDuration = useMemo(
    () => script.reduce((a, s) => a + (s.duration || 0), 0),
    [script]
  );

  const onPickTemplate = (id: string) => {
    if (mode === "script" && script[activeScriptIdx]) {
      patchScene(activeScriptIdx, { template: id });
    } else {
      setTemplateId(id);
      if (DEFAULT_PROMPTS[id]) setPrompt(DEFAULT_PROMPTS[id]);
    }
  };

  const onRenderSingle = async () => {
    setSubmitting(true); setError(null);
    try {
      const req: SceneRenderRequest = {
        template: templateId,
        template_overrides: { duration },
        prompt,
        negative_prompt: negativePrompt,
        refine_strength: strength,
        steps, seed, temporal_mode: temporalMode,
      };
      const res = await renderScene(req);
      setJobId(res.job_id);
    } catch (e) { setError(String(e)); }
    finally { setSubmitting(false); }
  };

  const onRenderScript = async () => {
    if (!script.length) { setError("Add at least one scene first."); return; }
    setSubmitting(true); setError(null);
    try {
      const req: StoryboardRequest = {
        scenes: script.map(({ template, template_overrides, prompt }) => ({
          template, template_overrides, prompt,
        })),
        refine_strength: strength,
        steps, seed, temporal_mode: temporalMode,
        shared_negative_prompt: negativePrompt,
      };
      const res = await renderStoryboard(req);
      setJobId(res.job_id);
    } catch (e) { setError(String(e)); }
    finally { setSubmitting(false); }
  };

  const videoUrl = useMemo(() => {
    if (!jobId || !job || job.status !== "completed") return null;
    return jobDownloadUrl(jobId);
  }, [job, jobId]);

  // Anything not listed here is treated as "the render is still progressing"
  // and keeps the Render button disabled. `interrupted` is terminal because
  // the backend only emits it when the server process restarted mid-job; no
  // further progress will ever come.
  const TERMINAL = new Set(["completed", "failed", "cancelled", "interrupted"]);
  const running = job && !TERMINAL.has(job.status);
  const dismissJob = () => { setJobId(null); setError(null); };
  const canRender = !!templates.length && !submitting && !running
    && (mode === "single" || script.length > 0);
  const onRender = mode === "single" ? onRenderSingle : onRenderScript;

  const headerActions = (
    <div className="flex items-center gap-2">
      <div className="flex rounded-md border border-zinc-800 overflow-hidden text-xs">
        <button
          onClick={() => setMode("single")}
          className={
            "px-3 py-1.5 transition-colors " +
            (mode === "single"
              ? "bg-indigo-600/20 text-indigo-300"
              : "text-zinc-400 hover:text-zinc-200")
          }
        >
          Single shot
        </button>
        <button
          onClick={() => setMode("script")}
          className={
            "px-3 py-1.5 transition-colors flex items-center gap-1.5 " +
            (mode === "script"
              ? "bg-indigo-600/20 text-indigo-300"
              : "text-zinc-400 hover:text-zinc-200")
          }
        >
          <Film className="w-3.5 h-3.5" /> Script
          {script.length > 0 && (
            <span className="text-[10px] px-1 rounded bg-zinc-800 text-zinc-400">
              {script.length} · {totalScriptDuration.toFixed(0)}s
            </span>
          )}
        </button>
      </div>
      <Button onClick={onRender} disabled={!canRender} size="lg" className="gap-2">
        {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
        {running ? "Rendering..." : mode === "script" ? `Render reel · ${totalScriptDuration.toFixed(0)}s` : "Render"}
      </Button>
    </div>
  );

  return (
    <PanelLayout
      title="Scene Builder"
      subtitle="Compose 3D scenes with Blender, refine every frame with SDXL + ControlNet. Deterministic motion, photoreal surfaces."
      noScroll
      actions={headerActions}
    >
      <div className="grid gap-4 h-full min-h-0 grid-cols-[18rem_minmax(0,1fr)_22rem]">
        {/* LEFT — templates + script list */}
        <div className="flex flex-col gap-3 min-h-0 overflow-y-auto pr-1">
          <Card className="p-3">
            <div className="flex items-center gap-2 mb-2 text-xs font-semibold text-zinc-400 uppercase tracking-wider">
              <Box className="w-3 h-3" /> Templates
            </div>
            <div className="flex flex-col gap-1">
              {templates.map((t) => {
                const isActive = (mode === "script" && script[activeScriptIdx])
                  ? script[activeScriptIdx].template === t.id
                  : t.id === templateId;
                return (
                  <button
                    key={t.id}
                    onClick={() => onPickTemplate(t.id)}
                    className={
                      "text-left rounded-md px-2 py-1.5 text-sm transition-colors " +
                      (isActive
                        ? "bg-indigo-600/15 text-indigo-300 border border-indigo-500/20"
                        : "text-zinc-300 hover:bg-zinc-800/50 border border-transparent")
                    }
                  >
                    <div className="font-medium capitalize">
                      {t.id.replace(/_/g, " ")}
                    </div>
                    <div className="text-[11px] text-zinc-500 mt-0.5 line-clamp-2">
                      {t.description}
                    </div>
                  </button>
                );
              })}
            </div>
          </Card>

          {mode === "script" && (
            <Card className="p-3">
              <div className="flex items-center justify-between mb-2">
                <div className="flex items-center gap-2 text-xs font-semibold text-zinc-400 uppercase tracking-wider">
                  <Film className="w-3 h-3" /> Script ({script.length})
                </div>
                <Button size="sm" variant="secondary" onClick={addScene} title="Add scene">
                  <Plus className="w-3.5 h-3.5" />
                </Button>
              </div>
              {script.length === 0 ? (
                <p className="text-xs text-zinc-500 py-2">
                  Empty. Add a scene, or load a quick-start preset below.
                </p>
              ) : (
                <ul className="flex flex-col gap-1">
                  {script.map((s, i) => (
                    <li
                      key={s.key}
                      className={
                        "rounded-md border px-2 py-1.5 cursor-pointer transition-colors " +
                        (i === activeScriptIdx
                          ? "border-indigo-500/40 bg-indigo-600/10"
                          : "border-zinc-800 hover:border-zinc-700")
                      }
                      onClick={() => setActiveScriptIdx(i)}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <div className="min-w-0 flex-1">
                          <div className="text-xs text-zinc-200 truncate">
                            {i + 1}. <span className="capitalize">{s.template.replace(/_/g, " ")}</span>
                          </div>
                          <div className="text-[10px] text-zinc-500">{s.duration}s</div>
                        </div>
                        <div className="flex gap-0.5 shrink-0">
                          <button
                            onClick={(e) => { e.stopPropagation(); moveScene(i, -1); }}
                            disabled={i === 0}
                            className="p-0.5 text-zinc-500 hover:text-zinc-200 disabled:opacity-30"
                            title="Move up"
                          ><ArrowUp className="w-3 h-3" /></button>
                          <button
                            onClick={(e) => { e.stopPropagation(); moveScene(i, 1); }}
                            disabled={i === script.length - 1}
                            className="p-0.5 text-zinc-500 hover:text-zinc-200 disabled:opacity-30"
                            title="Move down"
                          ><ArrowDown className="w-3 h-3" /></button>
                          <button
                            onClick={(e) => { e.stopPropagation(); removeScene(i); }}
                            className="p-0.5 text-zinc-500 hover:text-rose-400"
                            title="Remove"
                          ><Trash2 className="w-3 h-3" /></button>
                        </div>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
              <div className="mt-2 pt-2 border-t border-zinc-800 text-[11px] text-zinc-500">
                Total: <span className="text-zinc-300 tabular-nums">{totalScriptDuration.toFixed(1)}s</span>
              </div>
            </Card>
          )}

          <Card className="p-3">
            <div className="flex items-center gap-2 mb-2 text-xs font-semibold text-zinc-400 uppercase tracking-wider">
              <Zap className="w-3 h-3" /> Quick start
            </div>
            <div className="flex flex-col gap-1">
              {STORY_PRESETS.map((p) => (
                <button
                  key={p.id}
                  onClick={() => applyStoryPreset(p)}
                  className="text-left rounded-md px-2 py-1.5 text-sm text-zinc-300 hover:bg-zinc-800/50 border border-transparent hover:border-zinc-700 transition-colors"
                >
                  <div className="font-medium">{p.label}</div>
                  <div className="text-[10px] text-zinc-500">
                    {p.scenes.length} shots · {p.total}s
                  </div>
                </button>
              ))}
            </div>
          </Card>
        </div>

        {/* CENTER — viewport + timeline + status */}
        <div className="flex flex-col gap-3 min-h-0">
          <Card className="flex-1 min-h-0 p-0 overflow-hidden relative bg-zinc-950">
            <SceneViewport spec={spec} tNorm={tNorm} />
            <div className="absolute top-2 left-2 text-[11px] uppercase tracking-wider text-zinc-500 bg-zinc-950/70 backdrop-blur px-2 py-1 rounded-md pointer-events-none">
              Proxy preview · drag to orbit
            </div>
            {mode === "script" && script.length > 0 && (
              <div className="absolute top-2 right-2 text-[11px] text-indigo-300 bg-indigo-600/15 border border-indigo-500/30 backdrop-blur px-2 py-1 rounded-md pointer-events-none">
                Shot {activeScriptIdx + 1} of {script.length}
              </div>
            )}
          </Card>

          <Card className="p-3">
            <div className="flex items-center gap-2 text-xs text-zinc-400 mb-2">
              <Camera className="w-3 h-3" />
              <span>Scrub</span>
              <span className="ml-auto text-zinc-500 tabular-nums">
                {spec ? `${(tNorm * spec.duration).toFixed(2)} / ${spec.duration}s` : "—"}
              </span>
            </div>
            <input
              type="range" min={0} max={1} step={0.01} value={tNorm}
              onChange={(e) => setTNorm(Number(e.target.value))}
              className="w-full accent-indigo-500"
            />
          </Card>

          {(job || error) && (
            <Card className="p-3">
              {error && <p className="text-sm text-rose-400">Error: {error}</p>}
              {job && (
                <>
                  <div className="flex items-center justify-between text-xs mb-2">
                    <span className="text-zinc-400">
                      Status:{" "}
                      <span className={
                        job.status === "completed" ? "text-emerald-400" :
                        job.status === "failed" ? "text-rose-400" :
                        job.status === "cancelled" ? "text-zinc-400" :
                        job.status === "interrupted" ? "text-amber-400" :
                        "text-indigo-300"
                      }>{job.status}</span>
                    </span>
                    <div className="flex items-center gap-2">
                      <span className="text-zinc-500 tabular-nums">
                        {Math.min(100, Math.max(0, Math.round(job.progress || 0)))}%
                      </span>
                      {TERMINAL.has(job.status) && (
                        <button
                          onClick={dismissJob}
                          className="text-[10px] px-1.5 py-0.5 rounded border border-zinc-700 text-zinc-400 hover:text-zinc-100 hover:border-zinc-500"
                          title="Clear this result"
                        >
                          dismiss
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="h-1.5 rounded bg-zinc-800 overflow-hidden mb-2">
                    <div
                      className={
                        "h-full transition-all duration-300 " +
                        (job.status === "completed" ? "bg-emerald-500" :
                         job.status === "failed" ? "bg-rose-500" :
                         job.status === "interrupted" ? "bg-amber-500" :
                         "bg-indigo-500")
                      }
                      style={{ width: `${Math.min(100, Math.max(0, job.progress || 0))}%` }}
                    />
                  </div>
                  <p className="text-[11px] text-zinc-500 line-clamp-2">
                    {job.message || "—"}
                  </p>
                  {job.status === "interrupted" && (
                    <p className="text-[11px] text-amber-400/80 mt-1">
                      The backend restarted before this render finished. Press
                      Render again to start fresh.
                    </p>
                  )}
                  {job.status === "failed" && job.error && (
                    <p className="text-[11px] text-rose-400/80 mt-1 line-clamp-3">
                      {job.error}
                    </p>
                  )}
                  {videoUrl && (
                    <div className="mt-3">
                      <video
                        src={videoUrl} controls
                        className="w-full rounded-md border border-zinc-800 max-h-96 bg-black"
                      />
                    </div>
                  )}
                </>
              )}
            </Card>
          )}
        </div>

        {/* RIGHT — prompt + render settings */}
        <div className="flex flex-col gap-3 min-h-0 overflow-y-auto pr-1">
          {mode === "script" && script[activeScriptIdx] ? (
            <Card className="p-3">
              <div className="text-xs font-semibold text-zinc-400 uppercase tracking-wider mb-2 flex items-center gap-2">
                <Sparkles className="w-3 h-3" /> Shot {activeScriptIdx + 1} prompt
              </div>
              <textarea
                value={script[activeScriptIdx].prompt}
                onChange={(e) => patchScene(activeScriptIdx, { prompt: e.target.value })}
                rows={5}
                className="w-full rounded-md bg-zinc-950 border border-zinc-800 p-2 text-sm text-zinc-200 focus:border-indigo-500 focus:outline-none"
                placeholder="Describe this shot..."
              />
              <div className="mt-3">
                <div className="text-[11px] text-zinc-500 mb-1 flex justify-between">
                  <span>Duration</span>
                  <span className="tabular-nums">{script[activeScriptIdx].duration}s</span>
                </div>
                <input
                  type="range" min={2} max={12} step={0.5}
                  value={script[activeScriptIdx].duration}
                  onChange={(e) => patchScene(activeScriptIdx, { duration: Number(e.target.value) })}
                  className="w-full accent-indigo-500"
                />
              </div>
            </Card>
          ) : (
            <Card className="p-3">
              <div className="text-xs font-semibold text-zinc-400 uppercase tracking-wider mb-2 flex items-center gap-2">
                <Sparkles className="w-3 h-3" /> Prompt
              </div>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                rows={5}
                className="w-full rounded-md bg-zinc-950 border border-zinc-800 p-2 text-sm text-zinc-200 focus:border-indigo-500 focus:outline-none"
                placeholder="Describe the look..."
              />
              <div className="mt-3">
                <div className="text-[11px] text-zinc-500 mb-1 flex justify-between">
                  <span>Duration</span>
                  <span className="tabular-nums">{duration}s</span>
                </div>
                <input
                  type="range" min={1} max={30} step={0.5} value={duration}
                  onChange={(e) => setDuration(Number(e.target.value))}
                  className="w-full accent-indigo-500"
                />
              </div>
            </Card>
          )}

          <Card className="p-3">
            <div className="text-xs font-semibold text-zinc-400 uppercase tracking-wider mb-2">
              Negative prompt (shared)
            </div>
            <textarea
              value={negativePrompt}
              onChange={(e) => setNegativePrompt(e.target.value)}
              rows={2}
              className="w-full rounded-md bg-zinc-950 border border-zinc-800 p-2 text-xs text-zinc-300 focus:border-indigo-500 focus:outline-none"
            />
          </Card>

          <Card className="p-3">
            <div className="text-xs font-semibold text-zinc-400 uppercase tracking-wider mb-2">
              Refine quality
            </div>
            <div className="flex flex-wrap gap-1 mb-3">
              {PRESETS.map((p) => (
                <button
                  key={p.id}
                  onClick={() => applyPreset(p)}
                  className="px-2 py-1 text-[11px] rounded-md border border-zinc-800 text-zinc-400 hover:border-indigo-500/40 hover:text-indigo-300 transition-colors"
                >
                  {p.label}
                </button>
              ))}
            </div>

            <Slider
              label="Strength" hint="How much SDXL re-paints the Blender frame"
              value={strength} min={0} max={1} step={0.05} onChange={setStrength}
            />
            <Slider
              label="Steps" value={steps} min={10} max={60} step={1}
              onChange={(v) => setSteps(Math.round(v))}
            />

            <div className="mt-3">
              <div className="text-[11px] text-zinc-500 mb-1">Temporal mode</div>
              <div className="flex gap-1">
                {(["per_frame", "animatediff"] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => setTemporalMode(m)}
                    className={
                      "flex-1 text-[11px] py-1.5 rounded-md border transition-colors " +
                      (temporalMode === m
                        ? "border-indigo-500/60 bg-indigo-600/15 text-indigo-300"
                        : "border-zinc-800 text-zinc-400 hover:border-zinc-700")
                    }
                  >{m.replace("_", " ")}</button>
                ))}
              </div>
              <p className="text-[10px] text-zinc-500 mt-1 leading-relaxed">
                Per-frame uses fixed seed + depth/canny ControlNet for stability.
                AnimateDiff uses a motion adapter (requires weights, more VRAM).
              </p>
            </div>

            <div className="mt-3">
              <div className="text-[11px] text-zinc-500 mb-1">Seed</div>
              <div className="flex gap-1">
                <input
                  type="number" value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                  className="flex-1 rounded-md bg-zinc-950 border border-zinc-800 px-2 py-1 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
                />
                <Button
                  size="sm" variant="secondary"
                  onClick={() => setSeed(Math.floor(Math.random() * 1_000_000))}
                  title="Randomize seed"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                </Button>
              </div>
            </div>
          </Card>
        </div>
      </div>
    </PanelLayout>
  );
}

function Slider({ label, hint, value, min, max, step, onChange }: {
  label: string; hint?: string;
  value: number; min: number; max: number; step: number;
  onChange: (v: number) => void;
}) {
  return (
    <div className="mb-2">
      <div className="flex items-center justify-between text-[11px] mb-0.5">
        <span className="text-zinc-400">{label}</span>
        <span className="text-zinc-500 tabular-nums">{value.toFixed(step < 1 ? 2 : 0)}</span>
      </div>
      <input
        type="range" value={value} min={min} max={max} step={step}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-indigo-500"
      />
      {hint && <div className="text-[10px] text-zinc-500 mt-0.5">{hint}</div>}
    </div>
  );
}
