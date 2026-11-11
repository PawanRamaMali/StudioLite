"use client";

import { useEffect, useState } from "react";
import {
  Home, Video, Wand2, BookOpen, Scissors, Music, ArrowUpCircle,
  Users, KeyRound, Briefcase, Settings, ChevronLeft, ChevronRight,
  Sparkles, Image as ImageIcon, Radio, ScanText, FileVideo, Cpu,
  Film, LayoutList, Library, Server, Gauge, Mic, Captions, ImagePlus,
  Images, Clapperboard, VolumeX, SlidersHorizontal, Music2, Grid3x3, Search,
  Camera, Monitor, Layers, Palette, Info, Smartphone,
  UserCircle2, Waves, MousePointer2, Boxes,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { getSystemStatus, type SystemStatus } from "@/lib/api";

interface SidebarProps {
  activeTab: string;
  onTabChange: (tab: string) => void;
  isOpen: boolean;
  onToggle: () => void;
}

// gpuRequired: tab won't work without a CUDA GPU today. Still clickable so
// users see the feature; the panel itself renders an explanatory state.
const NAV_ITEMS: { id: string; label: string; icon: typeof Video; group: string; gpuRequired?: boolean }[] = [
  { id: "home", label: "Home", icon: Home, group: "Start" },
  { id: "film-studio", label: "Film Studio", icon: Film, group: "Create" },
  { id: "scene-builder", label: "Scene Builder (3D)", icon: Boxes, group: "Create", gpuRequired: true },
  { id: "latest-reel", label: "Latest Reel", icon: Film, group: "Create" },
  { id: "generate", label: "Video Generator", icon: Video, group: "Create", gpuRequired: true },
  { id: "story", label: "Story Mode", icon: BookOpen, group: "Create", gpuRequired: true },
  { id: "images", label: "Images Studio", icon: ImageIcon, group: "Create" },
  { id: "edit", label: "Video Editor", icon: Scissors, group: "Tools" },
  { id: "timeline", label: "Timeline", icon: LayoutList, group: "Tools" },
  { id: "audio", label: "Audio Studio", icon: Music, group: "Tools" },
  { id: "live-transcribe", label: "Live Transcribe", icon: Radio, group: "Tools" },
  { id: "screen-transcribe", label: "Screen Transcribe", icon: ScanText, group: "Tools" },
  { id: "video-transcribe", label: "Video Transcribe", icon: FileVideo, group: "Tools" },
  { id: "upscale", label: "Upscale Video", icon: ArrowUpCircle, group: "Tools" },
  { id: "captions", label: "Auto Captions", icon: Captions, group: "Tools" },
  { id: "thumbnails", label: "Thumbnails", icon: ImagePlus, group: "Tools" },
  { id: "gif", label: "GIF Creator", icon: Clapperboard, group: "Tools" },
  { id: "chroma-key", label: "Chroma Key", icon: Wand2, group: "Tools" },
  { id: "denoise", label: "Noise Reduction", icon: VolumeX, group: "Tools" },
  { id: "equalizer", label: "Equalizer", icon: SlidersHorizontal, group: "Tools" },
  { id: "bgmusic", label: "Background Music", icon: Music2, group: "Tools" },
  { id: "collage", label: "Video Collage", icon: Grid3x3, group: "Tools" },
  { id: "scene-detect", label: "Scene Detection", icon: Search, group: "Tools" },
  { id: "webcam", label: "Webcam Recorder", icon: Camera, group: "Create" },
  { id: "screen-record", label: "Screen Recorder", icon: Monitor, group: "Create" },
  { id: "batch", label: "Batch Processing", icon: Layers, group: "Tools" },
  { id: "inspector", label: "Video Inspector", icon: Info, group: "Tools" },
  { id: "social-export", label: "Social Export", icon: Smartphone, group: "Tools" },
  { id: "talking-head", label: "Talking Head", icon: Mic, group: "Create", gpuRequired: true },
  { id: "identity", label: "Identity Portrait", icon: UserCircle2, group: "Create", gpuRequired: true },
  { id: "ambient-audio", label: "Ambient Audio", icon: Waves, group: "Tools", gpuRequired: true },
  { id: "motion-brush", label: "Motion Brush", icon: MousePointer2, group: "Tools" },
  { id: "presets", label: "Prompt Templates", icon: Palette, group: "Assets" },
  { id: "slideshow", label: "Slideshow", icon: Images, group: "Create" },
  { id: "characters", label: "Characters", icon: Users, group: "Assets" },
  { id: "keyframes", label: "Keyframes", icon: KeyRound, group: "Assets" },
  { id: "library", label: "Library", icon: Library, group: "Assets" },
  { id: "backends", label: "Backends", icon: Server, group: "System" },
  { id: "quality", label: "Quality (VBench)", icon: Gauge, group: "System" },
  { id: "lipsync-compare", label: "Lip sync Compare", icon: Mic, group: "System" },
  { id: "jobs", label: "Jobs", icon: Briefcase, group: "System" },
  { id: "settings", label: "Settings", icon: Settings, group: "System" },
];

export default function Sidebar({ activeTab, onTabChange, isOpen, onToggle }: SidebarProps) {
  const groups = [...new Set(NAV_ITEMS.map((i) => i.group))];
  const [status, setStatus] = useState<SystemStatus | null>(null);

  useEffect(() => {
    getSystemStatus().then(setStatus).catch(() => setStatus(null));
  }, []);

  const hasGpu = status?.capabilities?.cuda ?? true;  // optimistic until status resolves

  return (
    <aside
      className={cn(
        "fixed top-0 left-0 h-screen z-40 flex flex-col border-r border-zinc-800 bg-zinc-950 transition-all duration-300",
        isOpen ? "w-64" : "w-16"
      )}
    >
      {/* Logo */}
      <div className="flex items-center gap-3 px-4 py-5 border-b border-zinc-800">
        <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center flex-shrink-0">
          <Sparkles className="w-4 h-4 text-white" />
        </div>
        {isOpen && (
          <div className="overflow-hidden">
            <h1 className="font-bold text-lg gradient-text">StudioLite</h1>
            <p className="text-[10px] text-zinc-500 -mt-0.5">AI Video Studio</p>
          </div>
        )}
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto py-3 px-2">
        {groups.map((group) => (
          <div key={group} className="mb-4">
            {isOpen && (
              <p className="text-[10px] font-semibold text-zinc-500 uppercase tracking-wider px-3 mb-1.5">
                {group}
              </p>
            )}
            {NAV_ITEMS.filter((i) => i.group === group).map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              const dimmed = !hasGpu && item.gpuRequired === true;
              const titleText = dimmed
                ? `${item.label} - requires NVIDIA GPU`
                : item.label;
              return (
                <button
                  key={item.id}
                  onClick={() => onTabChange(item.id)}
                  className={cn(
                    "w-full flex items-center gap-3 px-3 py-2 rounded-lg text-sm font-medium transition-all",
                    active
                      ? "bg-indigo-600/15 text-indigo-400 border border-indigo-500/20"
                      : "text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/50 border border-transparent",
                    dimmed && !active && "opacity-50"
                  )}
                  title={titleText}
                >
                  <Icon className={cn("w-4 h-4 flex-shrink-0", active && "text-indigo-400")} />
                  {isOpen && <span className="truncate flex-1 text-left">{item.label}</span>}
                  {isOpen && dimmed && (
                    <Cpu className="w-3 h-3 text-zinc-600 flex-shrink-0" aria-label="Requires GPU" />
                  )}
                </button>
              );
            })}
          </div>
        ))}
      </nav>

      {/* Collapse toggle */}
      <button
        onClick={onToggle}
        className="flex items-center justify-center py-3 border-t border-zinc-800 text-zinc-500 hover:text-zinc-300 transition-colors"
      >
        {isOpen ? <ChevronLeft className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
      </button>
    </aside>
  );
}
