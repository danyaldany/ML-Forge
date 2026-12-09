// Browser-local state for activity notes only, persisted in localStorage.
// Projects, datasets, experiments and models come from the backend API —
// the dashboard and list pages fetch them directly, so counts always match
// the server. No fake/demo numbers anywhere.
'use client';
import { useEffect, useState } from 'react';
import { AppState, emptyState } from '@/types';

const KEY = 'mlforge-state-v1';

export function loadState(): AppState {
  if (typeof window === 'undefined') return emptyState;
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return emptyState;
    return { ...emptyState, ...JSON.parse(raw) };
  } catch {
    return emptyState;
  }
}

export function useAppState() {
  const [state, setState] = useState<AppState>(emptyState);
  useEffect(() => { setState(loadState()); }, []);
  const update = (fn: (s: AppState) => AppState) => {
    setState((prev) => {
      const next = fn(prev);
      try { localStorage.setItem(KEY, JSON.stringify(next)); } catch {}
      return next;
    });
  };
  return { state, update };
}

export function apiBase(): string {
  return process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
}
