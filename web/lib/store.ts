import { create } from "zustand";

/** All job statuses the backend may emit. `interrupted` is set by
 * PersistentJobStore.recover_interrupted_jobs when the server process
 * restarts while a job is mid-flight — treat it as terminal (no further
 * updates will come). */
export type JobStatus =
  | "queued"
  | "running"
  | "cancelling"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted"
  | string;

export interface JobState {
  id: string;
  status: JobStatus;
  progress: number;      // 0-100
  message: string;
  result?: unknown;
  error?: string;
  updatedAt: number;
  // How many panels are currently subscribed. When it hits 0 the poller
  // keeps the row for a short grace window, then evicts.
  refCount: number;
}

interface AppState {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  sidebarOpen: boolean;
  toggleSidebar: () => void;

  // Shared job tracking.
  jobs: Record<string, JobState>;
  trackJob: (id: string) => void;              // bump refcount, start polling if new
  untrackJob: (id: string) => void;            // dec refcount
  patchJob: (id: string, patch: Partial<JobState>) => void;
  evictJob: (id: string) => void;
}

export const useAppStore = create<AppState>((set) => ({
  activeTab: "home",
  setActiveTab: (tab) => set({ activeTab: tab }),
  sidebarOpen: true,
  toggleSidebar: () => set((s) => ({ sidebarOpen: !s.sidebarOpen })),

  jobs: {},
  trackJob: (id) =>
    set((s) => {
      const prev = s.jobs[id];
      if (prev) {
        return { jobs: { ...s.jobs, [id]: { ...prev, refCount: prev.refCount + 1 } } };
      }
      return {
        jobs: {
          ...s.jobs,
          [id]: {
            id,
            status: "queued",
            progress: 0,
            message: "",
            updatedAt: Date.now(),
            refCount: 1,
          },
        },
      };
    }),
  untrackJob: (id) =>
    set((s) => {
      const prev = s.jobs[id];
      if (!prev) return s;
      const refCount = Math.max(0, prev.refCount - 1);
      return { jobs: { ...s.jobs, [id]: { ...prev, refCount } } };
    }),
  patchJob: (id, patch) =>
    set((s) => {
      const prev = s.jobs[id];
      if (!prev) return s;
      return {
        jobs: {
          ...s.jobs,
          [id]: { ...prev, ...patch, updatedAt: Date.now() },
        },
      };
    }),
  evictJob: (id) =>
    set((s) => {
      if (!(id in s.jobs)) return s;
      const next = { ...s.jobs };
      delete next[id];
      return { jobs: next };
    }),
}));
