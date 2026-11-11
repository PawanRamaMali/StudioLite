"use client";

import { ReactNode } from "react";
import { cn } from "@/lib/utils";

interface PanelLayoutProps {
  title: string;
  subtitle?: string;
  actions?: ReactNode;
  /**
   * `narrow` clamps content to the legacy max-w-7xl frame — use this for
   * form-heavy panels. Workspace panels (Scene Builder, Timeline, Film
   * Studio) should omit it so they get the full width.
   */
  narrow?: boolean;
  /**
   * Hides the built-in scrolling behavior so the panel can manage its own
   * layout (needed for canvas/viewport panels like Scene Builder where
   * the body is a three-pane grid, not a vertical scroll).
   */
  noScroll?: boolean;
  children: ReactNode;
}

/**
 * Shared chrome for a workspace panel. Panels previously duplicated the
 * same `<h1 className="gradient-text">` + ad-hoc padding pattern across 40
 * files; this hoists it so new panels drop in with consistent spacing and
 * so the topbar height can be adjusted in one place.
 */
export default function PanelLayout({
  title,
  subtitle,
  actions,
  narrow = false,
  noScroll = false,
  children,
}: PanelLayoutProps) {
  return (
    <div className={cn("flex flex-col h-full min-h-0", noScroll && "overflow-hidden")}>
      <header className="flex items-start justify-between gap-6 px-6 pt-6 pb-4 border-b border-zinc-800/60">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight gradient-text">
            {title}
          </h1>
          {subtitle && (
            <p className="mt-1 text-sm text-zinc-400 max-w-2xl">{subtitle}</p>
          )}
        </div>
        {actions && <div className="flex items-center gap-2">{actions}</div>}
      </header>
      <div
        className={cn(
          "flex-1 min-h-0",
          noScroll ? "overflow-hidden" : "overflow-y-auto",
          narrow ? "px-6 py-6" : "p-6",
        )}
      >
        <div className={cn("h-full", narrow && "max-w-7xl mx-auto")}>
          {children}
        </div>
      </div>
    </div>
  );
}
