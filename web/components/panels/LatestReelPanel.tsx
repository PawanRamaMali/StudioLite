"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { RefreshCw, Film, Copy, ExternalLink } from "lucide-react";
import {
  libraryListVideos,
  libraryStreamUrl,
  type LibraryVideo,
} from "@/lib/api";

// Panel that surfaces the most recent "paper_plane" reel (or any search
// term) straight from the Library so the user can play the finished render
// without navigating through the Library grid.
export default function LatestReelPanel() {
  const [query, setQuery] = useState("paper_plane");
  const [videos, setVideos] = useState<LibraryVideo[]>([]);
  const [selected, setSelected] = useState<LibraryVideo | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await libraryListVideos({ q: query || undefined, limit: 20 });
      // Sort by added_at (newest first) so the most recent render is the default pick.
      const sorted = [...res.videos].sort(
        (a, b) => (b.added_at ?? 0) - (a.added_at ?? 0),
      );
      setVideos(sorted);
      setSelected(sorted[0] ?? null);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "failed to load");
    } finally {
      setLoading(false);
    }
  }, [query]);

  useEffect(() => { void load(); }, [load]);

  const streamUrl = useMemo(
    () => (selected ? libraryStreamUrl(selected.id) : null),
    [selected],
  );

  const copyStream = () => {
    if (streamUrl) navigator.clipboard.writeText(streamUrl).catch(() => {});
  };

  const fmtBytes = (n: number) => {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / 1024 / 1024).toFixed(1)} MB`;
  };
  const fmtTime = (s: number) => {
    const m = Math.floor(s / 60), ss = Math.round(s % 60);
    return `${m}:${ss.toString().padStart(2, "0")}`;
  };

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-5">
      <header className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-lg bg-indigo-600/20 flex items-center justify-center">
            <Film className="w-5 h-5 text-indigo-400" />
          </div>
          <div>
            <h1 className="text-2xl font-semibold text-zinc-100">Latest Reel</h1>
            <p className="text-sm text-zinc-500">
              Plays the newest matching render from your Library in-app.
            </p>
          </div>
        </div>
        <button
          onClick={() => void load()}
          disabled={loading}
          className="flex items-center gap-2 px-3 py-2 rounded-md bg-zinc-800 hover:bg-zinc-700 text-sm text-zinc-200 disabled:opacity-50"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </header>

      <div className="flex items-center gap-3">
        <label className="text-sm text-zinc-400">Match:</label>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") void load(); }}
          placeholder="paper_plane"
          className="flex-1 px-3 py-2 rounded-md bg-zinc-900 border border-zinc-800 text-sm text-zinc-100 focus:outline-none focus:border-indigo-500"
        />
      </div>

      {error && (
        <div className="p-4 rounded-md bg-red-950/40 border border-red-900 text-sm text-red-300">
          {error}
        </div>
      )}

      {!loading && !error && videos.length === 0 && (
        <div className="p-8 rounded-md bg-zinc-900/60 border border-zinc-800 text-center text-sm text-zinc-400">
          No matching reels in the Library yet. Try a different search term or render one first.
        </div>
      )}

      {selected && streamUrl && (
        <div className="space-y-4">
          <div className="rounded-lg overflow-hidden bg-black border border-zinc-800">
            <video
              key={streamUrl}
              src={streamUrl}
              controls
              autoPlay
              loop
              className="w-full max-h-[70vh] object-contain bg-black"
            />
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
            <Stat label="Resolution" value={`${selected.width}×${selected.height}`} />
            <Stat label="Duration" value={fmtTime(selected.duration_sec ?? 0)} />
            <Stat label="FPS" value={String(selected.fps ?? "—")} />
            <Stat label="Size" value={fmtBytes(selected.size_bytes ?? 0)} />
          </div>

          <div className="p-3 rounded-md bg-zinc-900 border border-zinc-800 flex items-start gap-3">
            <div className="flex-1 min-w-0">
              <div className="text-xs text-zinc-500 mb-1">File</div>
              <div className="text-xs text-zinc-300 font-mono truncate" title={selected.abs_path}>
                {selected.abs_path}
              </div>
            </div>
            <div className="flex items-start gap-2">
              <button
                onClick={copyStream}
                title="Copy stream URL"
                className="p-2 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-300"
              >
                <Copy className="w-4 h-4" />
              </button>
              <a
                href={streamUrl}
                target="_blank"
                rel="noreferrer"
                title="Open stream in new tab"
                className="p-2 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-300"
              >
                <ExternalLink className="w-4 h-4" />
              </a>
            </div>
          </div>

          {videos.length > 1 && (
            <div>
              <div className="text-xs uppercase tracking-wide text-zinc-500 mb-2">
                Other matches ({videos.length - 1})
              </div>
              <div className="flex gap-2 overflow-x-auto pb-2">
                {videos.map((v) => (
                  <button
                    key={v.id}
                    onClick={() => setSelected(v)}
                    className={`shrink-0 px-3 py-2 rounded-md border text-left text-xs ${
                      v.id === selected.id
                        ? "bg-indigo-600/20 border-indigo-500 text-indigo-200"
                        : "bg-zinc-900 border-zinc-800 text-zinc-300 hover:border-zinc-700"
                    }`}
                  >
                    <div className="font-medium truncate max-w-[180px]">
                      {v.rel_path.split("/").pop()}
                    </div>
                    <div className="text-zinc-500">
                      #{v.id} · {v.width}×{v.height} · {fmtTime(v.duration_sec ?? 0)}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="p-3 rounded-md bg-zinc-900 border border-zinc-800">
      <div className="text-xs text-zinc-500">{label}</div>
      <div className="text-zinc-100 font-medium">{value}</div>
    </div>
  );
}
