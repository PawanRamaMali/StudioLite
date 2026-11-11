"use client";

/**
 * Shared job-progress hook. Replaces the 23 duplicate 2000ms setInterval
 * pollers scattered across the panels.
 *
 * Panels call `const job = useJobPoll(jobId)` and get the latest status,
 * progress and result. A single global poller walks every tracked job on
 * an adaptive 1-5 s cadence (fast while running, slow while completed).
 * When the last panel unsubscribes, the job is evicted after a short
 * grace window.
 */
import { useEffect } from "react";
import { getJob } from "@/lib/api";
import { useAppStore, type JobState } from "@/lib/store";

const POLL_INTERVAL_RUNNING_MS = 1500;
const POLL_INTERVAL_IDLE_MS = 5000;
const EVICT_GRACE_MS = 30_000;

let timer: ReturnType<typeof setInterval> | null = null;
const evictTimers: Record<string, ReturnType<typeof setTimeout>> = {};

/** A job in any of these states will not produce further progress updates.
 * The poller stops polling, the active-job chip decrements, and panels that
 * gate their render button on "is the job still running" can re-enable.
 *
 * `interrupted` is the state the backend marks any job that was running
 * when the server process exited (set by PersistentJobStore.recover_interrupted_jobs).
 */
function isTerminal(status: string | undefined) {
  return (
    status === "completed" ||
    status === "failed" ||
    status === "cancelled" ||
    status === "interrupted"
  );
}

function tick() {
  const state = useAppStore.getState();
  const ids = Object.keys(state.jobs);
  if (ids.length === 0) {
    stopPoller();
    return;
  }
  for (const id of ids) {
    const row = state.jobs[id];
    if (!row || row.refCount === 0) continue;
    if (isTerminal(row.status) && Date.now() - row.updatedAt > POLL_INTERVAL_IDLE_MS) {
      continue;   // don't re-poll completed jobs forever
    }
    getJob(id)
      .then((j) => {
        useAppStore.getState().patchJob(id, {
          status: j.status,
          progress: Number(j.progress ?? 0),
          message: String(j.message ?? ""),
          result: j.result,
          error: j.error,
        });
      })
      .catch(() => {
        // Network blip; next tick will retry.
      });
  }
}

function startPoller() {
  if (timer) return;
  timer = setInterval(tick, POLL_INTERVAL_RUNNING_MS);
}

function stopPoller() {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
}

/**
 * Subscribe to job progress. `null` or `undefined` id means "no job yet";
 * the hook is a no-op until an id is provided.
 */
export function useJobPoll(jobId: string | null | undefined): JobState | null {
  const track = useAppStore((s) => s.trackJob);
  const untrack = useAppStore((s) => s.untrackJob);
  const evict = useAppStore((s) => s.evictJob);
  const job = useAppStore((s) => (jobId ? s.jobs[jobId] : null)) ?? null;

  useEffect(() => {
    if (!jobId) return;
    track(jobId);
    startPoller();
    // Fire once right away so the panel doesn't wait a full poll cycle.
    tick();
    if (evictTimers[jobId]) {
      clearTimeout(evictTimers[jobId]);
      delete evictTimers[jobId];
    }
    return () => {
      untrack(jobId);
      // Delay eviction so a quick panel re-mount keeps the row.
      evictTimers[jobId] = setTimeout(() => {
        const row = useAppStore.getState().jobs[jobId];
        if (row && row.refCount === 0) {
          evict(jobId);
        }
        delete evictTimers[jobId];
      }, EVICT_GRACE_MS);
    };
  }, [jobId, track, untrack, evict]);

  return job;
}

/** Count of jobs that are not yet in a terminal state. For the global
 * status chip in the topbar. */
export function useActiveJobCount(): number {
  return useAppStore((s) =>
    Object.values(s.jobs).filter((j) => !isTerminal(j.status)).length
  );
}
