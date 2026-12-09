'use client';
import Link from 'next/link';
import { useCallback, useEffect, useState } from 'react';
import { Archive, ArrowRight, Database, Folder, FolderOpen, Plus, Sparkles, TestTube, Upload } from 'lucide-react';
import { apiBase, useAppState } from '@/lib/store';
import { DeleteButton, EmptyState, MotionCard, Page, PageHeader, Skeleton, StatCard } from '@/components/ui';

type Project = { id: string; name: string; description: string; created_at: string };
type Dataset = { id: string; project_id: string; name: string; rows: number; columns_count: number; status: string };
type Experiment = { id: string; name: string; status: string; models: string[] };
type Model = { id: string; name: string; version: string; stage: string };

async function fetchList<T>(base: string, path: string): Promise<T[] | null> {
  try {
    const r = await fetch(`${base}${path}`);
    if (!r.ok) return null;
    return (await r.json()) as T[];
  } catch {
    return null;
  }
}

export default function Overview() {
  const { state, update } = useAppState();
  const [name, setName] = useState('');
  const [note, setNote] = useState('');
  const [projects, setProjects] = useState<Project[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [models, setModels] = useState<Model[]>([]);
  const [loading, setLoading] = useState(true);
  const [backendDown, setBackendDown] = useState(false);
  const [msg, setMsg] = useState('');
  const [creating, setCreating] = useState(false);
  const base = apiBase();

  const load = useCallback(async () => {
    const [p, d, e, m] = await Promise.all([
      fetchList<Project>(base, '/api/v1/projects'),
      fetchList<Dataset>(base, '/api/v1/datasets'),
      fetchList<Experiment>(base, '/api/v1/experiments'),
      fetchList<Model>(base, '/api/v1/registry/models'),
    ]);
    if (p === null && d === null && e === null && m === null) {
      setBackendDown(true);
    } else {
      setBackendDown(false);
      if (p) setProjects(p);
      if (d) setDatasets(d);
      if (e) setExperiments(e);
      if (m) setModels(m);
    }
    setLoading(false);
  }, [base]);
  useEffect(() => { load(); }, [load]);

  const createProject = async () => {
    const n = name.trim();
    if (!n || creating) return;
    setCreating(true);
    setMsg('');
    try {
      const r = await fetch(`${base}/api/v1/projects`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: n }),
      });
      if (!r.ok) { setMsg(`Could not create project: ${await r.text()}`); return; }
      const created = (await r.json()) as Project;
      setProjects((ps) => [created, ...ps]);
      update((s) => ({ ...s, activities: [{ id: crypto.randomUUID(), text: `Created project: ${n}`, at: new Date().toISOString() }, ...s.activities] }));
      setName('');
      setMsg(`Project "${n}" created.`);
    } catch {
      setMsg('Could not reach the backend — start it first: cd backend && uvicorn app.main:app --port 8000');
    } finally { setCreating(false); }
  };

  const deleteProject = async (id: string) => {
    const r = await fetch(`${base}/api/v1/projects/${id}`, { method: 'DELETE' });
    if (!r.ok) { setMsg(`Could not delete project: ${await r.text()}`); return; }
    await load();
    setMsg('Project deleted — its datasets, experiments and models were deleted with it.');
  };

  const addNote = () => {
    const t = note.trim();
    if (!t) return;
    update((s) => ({ ...s, activities: [{ id: crypto.randomUUID(), text: t, at: new Date().toISOString() }, ...s.activities] }));
    setNote('');
  };

  const deleteNote = (id: string) => {
    update((s) => ({ ...s, activities: s.activities.filter((a) => a.id !== id) }));
  };

  // One tone per stat — blue projects, sky datasets, amber experiments,
  // emerald models — so the four cards are instantly distinguishable.
  const stats = [
    { label: 'Total projects', value: projects.length, href: '/datasets', tone: 'blue' as const, icon: <Folder className="h-5 w-5" aria-hidden /> },
    { label: 'Uploaded datasets', value: datasets.length, href: '/datasets', tone: 'sky' as const, icon: <Database className="h-5 w-5" aria-hidden /> },
    { label: 'Training experiments', value: experiments.length, href: '/experiments', tone: 'amber' as const, icon: <TestTube className="h-5 w-5" aria-hidden /> },
    { label: 'Registered models', value: models.length, href: '/model-registry', tone: 'emerald' as const, icon: <Archive className="h-5 w-5" aria-hidden /> },
  ];
  const running = experiments.filter((e) => e.status === 'running').length;

  return (
    <Page>
      <PageHeader
        title="Overview"
        subtitle="Live counts from the backend — projects, datasets, experiments and models you actually created. Counts are 0 until you create something."
      />

      {backendDown && (
        <div className="alert alert-amber" role="status">
          <p className="alert-title">Backend is not reachable</p>
          <div className="mt-0.5">Start it first: <code>cd backend &amp;&amp; uvicorn app.main:app --port 8000</code> — then reload this page.</div>
        </div>
      )}

      {loading ? (
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} className="card"><Skeleton lines={2} /></div>
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          {stats.map((s) => (
            <StatCard key={s.label} tone={s.tone} icon={s.icon} value={s.value} label={s.label} href={s.href} />
          ))}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <MotionCard>
          <h2 className="font-semibold">Quick actions</h2>
          <div className="mt-3 flex gap-2">
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="Project name, e.g. Churn Analysis"
              className="input"
              aria-label="New project name"
              onKeyDown={(e) => e.key === 'Enter' && createProject()}
            />
            <button onClick={createProject} className="btn" disabled={creating || !name.trim()}>
              {creating && <span className="spinner" aria-hidden />}
              <Plus className="h-4 w-4" aria-hidden /> Create project
            </button>
          </div>
          <p className="helper">Creates a real project on the server. Datasets, experiments and models are organised under a project.</p>
          <div className="mt-3 flex flex-wrap gap-2">
            <Link href="/datasets" className="btn-ghost"><span className="tone-text tone-sky"><Upload className="h-4 w-4" aria-hidden /></span> Upload dataset <ArrowRight className="h-4 w-4" aria-hidden /></Link>
            <Link href="/ai-workspace" className="btn-ghost"><span className="tone-text tone-violet"><Sparkles className="h-4 w-4" aria-hidden /></span> AI Workspace <ArrowRight className="h-4 w-4" aria-hidden /></Link>
            <Link href="/automl-lab" className="btn-ghost"><span className="tone-text tone-teal"><TestTube className="h-4 w-4" aria-hidden /></span> AutoML Lab <ArrowRight className="h-4 w-4" aria-hidden /></Link>
          </div>
          <p className={`mt-3 text-xs ${running > 0 ? 'font-medium text-amber-300' : 'text-zinc-500'}`}>Running experiments: {running}. Training runs on CPU, so large jobs take a while.</p>
          {msg && <p className="mt-2 text-sm text-amber-300">{msg}</p>}
        </MotionCard>

        <MotionCard>
          <h2 className="font-semibold">Recent projects</h2>
          {loading ? (
            <div className="mt-3"><Skeleton lines={3} /></div>
          ) : projects.length === 0 ? (
            <div className="mt-3">
              <EmptyState icon={<FolderOpen className="h-6 w-6" aria-hidden />} tone="blue" title="No projects yet" hint="Create your first project above — type a name and click Create project." />
            </div>
          ) : (
            <ul className="mt-3 space-y-2 text-sm">
              {projects.slice(0, 5).map((p) => (
                <li key={p.id} className="flex items-center justify-between gap-2 border-b border-zinc-800 pb-2">
                  <span className="chip chip-sm tone-blue" aria-hidden><Folder className="h-4 w-4" /></span>
                  <Link href={`/datasets?project=${p.id}`} className="min-w-0 flex-1 truncate font-medium text-blue-400 transition-colors hover:text-blue-300" title="Open this project's datasets">
                    {p.name}
                  </Link>
                  <span className="shrink-0 text-zinc-500">{new Date(p.created_at).toLocaleDateString()}</span>
                  <DeleteButton itemName={`project ${p.name}`} confirmText="Delete project" onDelete={() => deleteProject(p.id)} />
                </li>
              ))}
            </ul>
          )}
          <p className="helper">Click a project to open its datasets. Deleting a project also deletes its datasets, experiments and models.</p>
          <h3 className="mt-5 font-semibold">Recent activity</h3>
          {state.activities.length === 0 ? (
            <p className="mt-2 text-sm text-zinc-400">No activity yet.</p>
          ) : (
            <ul className="mt-2 space-y-1 text-sm text-zinc-400">
              {state.activities.slice(0, 5).map((a) => (
                <li key={a.id} className="flex items-center justify-between gap-2">
                  <span className="min-w-0 flex-1 truncate">• {a.text}</span>
                  <DeleteButton itemName="activity note" confirmText="Delete note" onDelete={() => deleteNote(a.id)} />
                </li>
              ))}
            </ul>
          )}
          <div className="mt-4 flex gap-2">
            <input
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Add a note, e.g. Uploaded Telco churn data"
              className="input"
              aria-label="Activity note"
              onKeyDown={(e) => e.key === 'Enter' && addNote()}
            />
            <button className="btn-ghost" onClick={addNote} disabled={!note.trim()}>Add note</button>
          </div>
          <p className="helper">Adds a personal note to Recent activity on this browser. Notes are saved in this browser only.</p>
        </MotionCard>
      </div>

      <MotionCard>
        <h2 className="font-semibold">Model performance overview</h2>
        <p className="mt-2 text-sm text-zinc-400">No trained model yet, so no chart is shown here — charts are only drawn from real metrics. Train your first model in AutoML Lab and its real metrics will appear here.</p>
      </MotionCard>
    </Page>
  );
}
