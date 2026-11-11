"use client";

import { Activity, Briefcase } from "lucide-react";
import { useActiveJobCount } from "@/lib/hooks/useJobPoll";
import { cn } from "@/lib/utils";

interface TopbarProps {
  activeTab: string;
  onTabChange: (tab: string) => void;
}

/**
 * Slim top strip that spans the workspace. Shows:
 * - Breadcrumb-ish label of the current panel (lets the panel drop its
 *   own h1 later).
 * - Live active-job count — clicking opens the Jobs panel. Powered by
 *   `useActiveJobCount` which reads the shared store populated by
 *   `useJobPoll`, so there's no extra poller.
 *
 * Mounts outside the clamped `max-w-7xl` wrapper so it stays visible for
 * both legacy and full-bleed panels.
 */
export default function Topbar({ activeTab, onTabChange }: TopbarProps) {
  const active = useActiveJobCount();
  return (
    <div className="h-10 px-4 flex items-center justify-between border-b border-zinc-800/80 bg-zinc-950/70 backdrop-blur-sm text-xs">
      <div className="text-zinc-500">
        <span className="opacity-60">Workspace</span>
        <span className="mx-2 text-zinc-700">›</span>
        <span className="text-zinc-300 capitalize">
          {activeTab.replace(/-/g, " ")}
        </span>
      </div>
      <div className="flex items-center gap-2">
        <button
          onClick={() => onTabChange("jobs")}
          className={cn(
            "flex items-center gap-1.5 rounded-md border px-2 py-1 text-zinc-400 hover:text-zinc-100 hover:border-zinc-700 transition-colors",
            active > 0
              ? "border-indigo-500/40 bg-indigo-600/10 text-indigo-300"
              : "border-zinc-800",
          )}
          title="Active jobs"
        >
          {active > 0 ? (
            <Activity className="w-3 h-3 animate-pulse" />
          ) : (
            <Briefcase className="w-3 h-3" />
          )}
          <span className="tabular-nums">{active} running</span>
        </button>
      </div>
    </div>
  );
}
