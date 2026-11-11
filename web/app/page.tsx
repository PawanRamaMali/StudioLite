"use client";

import { useEffect, useState } from "react";
import Sidebar from "@/components/Sidebar";
import HomePanel from "@/components/panels/HomePanel";
import FilmStudioPanel from "@/components/panels/FilmStudioPanel";
import SceneBuilderPanel from "@/components/panels/SceneBuilderPanel";
import LatestReelPanel from "@/components/panels/LatestReelPanel";
import LibraryPanel from "@/components/panels/LibraryPanel";
import GeneratePanel from "@/components/panels/GeneratePanel";
import StoryPanel from "@/components/panels/StoryPanel";
import ImagesPanel from "@/components/panels/ImagesPanel";
import EditPanel from "@/components/panels/EditPanel";
import TimelinePanel from "@/components/panels/TimelinePanel";
import AudioPanel from "@/components/panels/AudioPanel";
import LiveTranscribePanel from "@/components/panels/LiveTranscribePanel";
import ScreenTranscribePanel from "@/components/panels/ScreenTranscribePanel";
import VideoTranscribePanel from "@/components/panels/VideoTranscribePanel";
import UpscalePanel from "@/components/panels/UpscalePanel";
import CaptionsPanel from "@/components/panels/CaptionsPanel";
import ThumbnailsPanel from "@/components/panels/ThumbnailsPanel";
import GifPanel from "@/components/panels/GifPanel";
import SlideshowPanel from "@/components/panels/SlideshowPanel";
import ChromaKeyPanel from "@/components/panels/ChromaKeyPanel";
import NoiseReductionPanel from "@/components/panels/NoiseReductionPanel";
import EqualizerPanel from "@/components/panels/EqualizerPanel";
import BackgroundMusicPanel from "@/components/panels/BackgroundMusicPanel";
import CollagePanel from "@/components/panels/CollagePanel";
import SceneDetectPanel from "@/components/panels/SceneDetectPanel";
import WebcamRecorderPanel from "@/components/panels/WebcamRecorderPanel";
import ScreenRecorderPanel from "@/components/panels/ScreenRecorderPanel";
import BatchPanel from "@/components/panels/BatchPanel";
import PresetsPanel from "@/components/panels/PresetsPanel";
import InspectorPanel from "@/components/panels/InspectorPanel";
import SocialExportPanel from "@/components/panels/SocialExportPanel";
import TalkingHeadPanel from "@/components/panels/TalkingHeadPanel";
import IdentityPanel from "@/components/panels/IdentityPanel";
import AmbientAudioPanel from "@/components/panels/AmbientAudioPanel";
import MotionBrushPanel from "@/components/panels/MotionBrushPanel";
import CharactersPanel from "@/components/panels/CharactersPanel";
import KeyframesPanel from "@/components/panels/KeyframesPanel";
import JobsPanel from "@/components/panels/JobsPanel";
import SettingsPanel from "@/components/panels/SettingsPanel";
import BackendsPanel from "@/components/panels/BackendsPanel";
import QualityPanel from "@/components/panels/QualityPanel";
import LipsyncComparePanel from "@/components/panels/LipsyncComparePanel";
import Topbar from "@/components/Topbar";

const FIRST_VISIT_KEY = "studiolite:seen-home";

// Tabs that render as full-bleed workspaces (own padding, own scroll, often
// a canvas or multi-pane layout). Legacy panels stay inside the clamped
// p-6 / max-w-7xl frame.
const FULL_BLEED_TABS = new Set<string>(["scene-builder"]);

export default function Home() {
  // Default to "home" on first visit ever; otherwise last-picked tab or generate.
  const [activeTab, setActiveTab] = useState<string>("generate");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [ready, setReady] = useState(false);

  // Post-mount one-shot init: read localStorage (client-only), decide the
  // initial tab, then unblock render. This is exactly the case the strict
  // react-hooks/set-state-in-effect rule doesn't handle: reading a browser-only
  // API to seed initial UI state. Both setStates are safe here - they run once
  // and drive no dependent effect.
  useEffect(() => {
    let initialTab: string | null = null;
    // `?tab=film-studio` (or any panel key) wins - lets external tools deep-link
    // straight into a panel without a manual sidebar click.
    try {
      const params = new URLSearchParams(window.location.search);
      const tabParam = params.get("tab");
      if (tabParam) initialTab = tabParam;
    } catch {
      // URL parsing failed - ignore
    }
    if (!initialTab) {
      try {
        const seen = window.localStorage.getItem(FIRST_VISIT_KEY);
        if (!seen) {
          initialTab = "home";
          window.localStorage.setItem(FIRST_VISIT_KEY, "1");
        }
      } catch {
        // localStorage disabled - stay on generate
      }
    }
    // eslint-disable-next-line react-hooks/set-state-in-effect
    if (initialTab) setActiveTab(initialTab);
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setReady(true);
  }, []);

  const activePanel = (() => {
    switch (activeTab) {
      case "home":              return <HomePanel onNavigate={setActiveTab} />;
      case "film-studio":       return <FilmStudioPanel />;
      case "scene-builder":     return <SceneBuilderPanel />;
      case "latest-reel":       return <LatestReelPanel />;
      case "generate":          return <GeneratePanel />;
      case "story":             return <StoryPanel />;
      case "images":            return <ImagesPanel />;
      case "edit":              return <EditPanel />;
      case "timeline":          return <TimelinePanel />;
      case "audio":             return <AudioPanel />;
      case "live-transcribe":   return <LiveTranscribePanel />;
      case "screen-transcribe": return <ScreenTranscribePanel />;
      case "video-transcribe":  return <VideoTranscribePanel />;
      case "upscale":           return <UpscalePanel />;
      case "captions":          return <CaptionsPanel />;
      case "thumbnails":        return <ThumbnailsPanel />;
      case "gif":               return <GifPanel />;
      case "slideshow":         return <SlideshowPanel />;
      case "chroma-key":        return <ChromaKeyPanel />;
      case "denoise":           return <NoiseReductionPanel />;
      case "equalizer":         return <EqualizerPanel />;
      case "bgmusic":           return <BackgroundMusicPanel />;
      case "collage":           return <CollagePanel />;
      case "scene-detect":      return <SceneDetectPanel />;
      case "webcam":            return <WebcamRecorderPanel />;
      case "screen-record":     return <ScreenRecorderPanel />;
      case "batch":             return <BatchPanel />;
      case "presets":           return <PresetsPanel onNavigate={setActiveTab} />;
      case "inspector":         return <InspectorPanel />;
      case "social-export":     return <SocialExportPanel />;
      case "talking-head":      return <TalkingHeadPanel />;
      case "identity":          return <IdentityPanel />;
      case "ambient-audio":     return <AmbientAudioPanel />;
      case "motion-brush":      return <MotionBrushPanel />;
      case "characters":        return <CharactersPanel />;
      case "keyframes":         return <KeyframesPanel />;
      case "library":           return <LibraryPanel />;
      case "backends":          return <BackendsPanel />;
      case "quality":           return <QualityPanel />;
      case "lipsync-compare":   return <LipsyncComparePanel />;
      case "jobs":              return <JobsPanel />;
      case "settings":          return <SettingsPanel />;
      default:                  return <GeneratePanel />;
    }
  })();

  return (
    <div className="flex h-screen overflow-hidden">
      <Sidebar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        isOpen={sidebarOpen}
        onToggle={() => setSidebarOpen(!sidebarOpen)}
      />
      <main className={`flex-1 overflow-hidden transition-all duration-300 ${sidebarOpen ? "ml-64" : "ml-16"} flex flex-col`}>
        <Topbar activeTab={activeTab} onTabChange={setActiveTab} />
        {/* Workspace panels (scene-builder, timeline, film-studio) get the
            full main area; legacy panels still render inside the clamped
            p-6 / max-w-7xl frame they were designed for. */}
        {FULL_BLEED_TABS.has(activeTab) ? (
          <div className="flex-1 min-h-0 overflow-hidden">
            {ready && activePanel}
          </div>
        ) : (
          <div className="flex-1 overflow-y-auto">
            <div className="p-6 max-w-7xl mx-auto">
              {ready && activePanel}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
