// Version display — the backend /health endpoint is the single source of
// truth, so the frontend and backend can never disagree. Returns the
// version string (e.g. "1.1.0") or null when the backend is unreachable.
export async function fetchBackendVersion(base: string): Promise<string | null> {
  try {
    const r = await fetch(`${base}/health`);
    if (!r.ok) return null;
    const d = await r.json();
    return typeof d.version === 'string' && d.version ? d.version : null;
  } catch {
    return null;
  }
}
