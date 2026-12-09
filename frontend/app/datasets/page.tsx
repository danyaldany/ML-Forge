'use client';
import { Suspense, useCallback, useEffect, useState } from 'react';
import Link from 'next/link';
import { useSearchParams } from 'next/navigation';
import { AlertTriangle, Database, FolderOpen, Upload, Wrench } from 'lucide-react';
import { apiBase } from '@/lib/store';
import { Badge, DeleteButton, EmptyState, Metric, MotionCard, Page, PageHeader, SectionTitle, Skeleton } from '@/components/ui';
import { ProfileColumnsTable } from '@/components/profile';

type Dataset = { id: string; project_id: string; name: string; rows: number; columns_count: number; status: string };
type Project = { id: string; name: string };

const STATUS_TONE: Record<string, 'success' | 'warning' | 'error' | 'info' | 'neutral'> = {
  profiled: 'success',
  ready: 'success',
  uploading: 'info',
  failed: 'error',
};

function DatasetsInner() {
  const searchParams = useSearchParams();
  const projectFilter = searchParams.get('project') ?? '';
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [projects, setProjects] = useState<Project[]>([]);
  const [profile, setProfile] = useState<any>(null);
  const [profileId, setProfileId] = useState<string | null>(null);
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  /* One-click dataset fix (smart features, Nov 2026): analyse first, show
     the preview, apply only after confirmation — into a NEW dataset. */
  const [fixTarget, setFixTarget] = useState('');
  const [fixPreview, setFixPreview] = useState<any>(null);
  const [fixChecked, setFixChecked] = useState<Record<string, boolean>>({});
  const [fixBalance, setFixBalance] = useState('none');
  const [fixBusy, setFixBusy] = useState(false);
  const [fixMsg, setFixMsg] = useState('');
  const base = apiBase();

  const runFixPreview = async () => {
    if (!profileId || !fixTarget) return;
    setFixBusy(true); setFixMsg('Analysing the dataset…'); setFixPreview(null);
    try {
      const r = await fetch(`${base}/api/v1/datasets/${profileId}/fix/preview`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ target_column: fixTarget, task: 'classification' }) });
      if (!r.ok) { setFixMsg(`Fix analysis failed: ${await r.text()}`); return; }
      const preview = await r.json();
      setFixPreview(preview);
      setFixChecked(Object.fromEntries(preview.fixes.map((f: any) => [f.id, f.selected])));
      setFixBalance('none');
      setFixMsg('');
    } catch { setFixMsg('Could not reach the backend.'); } finally { setFixBusy(false); }
  };

  const applyFixes = async () => {
    if (!profileId || !fixPreview) return;
    setFixBusy(true); setFixMsg('Applying fixes…');
    try {
      const fixIds = fixPreview.fixes.filter((f: any) => fixChecked[f.id]).map((f: any) => f.id);
      const r = await fetch(`${base}/api/v1/datasets/${profileId}/fix/apply`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ target_column: fixTarget, task: 'classification', fix_ids: fixIds, balance: fixBalance }) });
      if (!r.ok) { setFixMsg(`Apply failed: ${await r.text()}`); return; }
      const body = await r.json();
      setFixMsg(`Fixed dataset created: ${body.dataset.name} — ${body.dataset.rows} rows, ${body.dataset.columns_count} columns. The original is untouched.`);
      setFixPreview(null);
      await load();
    } catch { setFixMsg('Could not reach the backend.'); } finally { setFixBusy(false); }
  };

  const load = useCallback(async () => {
    try {
      const r = await fetch(`${base}/api/v1/datasets`);
      if (r.ok) setDatasets(await r.json());
      const pr = await fetch(`${base}/api/v1/projects`);
      if (pr.ok) setProjects(await pr.json());
    } catch { /* backend not running yet — empty state below explains it */ } finally { setLoading(false); }
  }, [base]);
  useEffect(() => { load(); }, [load]);
  /* When a profile loads, default the fix target to its last column
     (the usual target position) and clear any previous fix preview. */
  useEffect(() => {
    if (profile?.columns?.length) {
      setFixTarget(profile.columns[profile.columns.length - 1].name);
      setFixPreview(null);
      setFixMsg('');
    }
  }, [profile]);

  const visible = projectFilter ? datasets.filter((d) => d.project_id === projectFilter) : datasets;
  const filterProject = projects.find((p) => p.id === projectFilter);

  const upload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true); setMsg('Uploading…');
    try {
      // Use the filtered project when one is selected, else the first project; create one if none exists.
      let r = await fetch(`${base}/api/v1/projects`);
      let plist = r.ok ? await r.json() : [];
      let pid = projectFilter || plist[0]?.id;
      if (!pid) {
        r = await fetch(`${base}/api/v1/projects`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: 'Default Project' }) });
        pid = (await r.json()).id;
      }
      const fd = new FormData();
      fd.append('project_id', pid);
      fd.append('file', file);
      r = await fetch(`${base}/api/v1/datasets/upload`, { method: 'POST', body: fd });
      if (!r.ok) { setMsg(`Upload failed: ${await r.text()}`); return; }
      const ds = await r.json();
      setMsg(`Uploaded: ${ds.name} — ${ds.rows} rows, ${ds.columns_count} columns.`);
      await load();
      const pr = await fetch(`${base}/api/v1/datasets/${ds.id}/profile`);
      if (pr.ok) { setProfile(await pr.json()); setProfileId(ds.id); }
    } catch (err) {
      setMsg('Could not reach the backend — start it first: cd backend && uvicorn app.main:app --port 8000');
    } finally { setBusy(false); }
  };

  const deleteDataset = async (id: string) => {
    const r = await fetch(`${base}/api/v1/datasets/${id}`, { method: 'DELETE' });
    if (!r.ok) { setMsg(`Could not delete dataset: ${await r.text()}`); return; }
    if (profileId === id) { setProfile(null); setProfileId(null); }
    setMsg('Dataset deleted — its preprocessing files were deleted with it.');
    await load();
  };

  return (
    <Page>
      <PageHeader
        title="Datasets"
        subtitle="Upload a CSV, Excel or JSON file — then view its profile in EDA Studio. Max 100 MB."
      />
      <MotionCard>
        <label className={`btn cursor-pointer ${busy ? 'opacity-70' : ''}`}>
          {busy && <span className="spinner" aria-hidden />}
          <Upload className="h-4 w-4" aria-hidden /> CSV / Excel / JSON upload
          <input type="file" accept=".csv,.xlsx,.xls,.json" className="hidden" onChange={upload} disabled={busy} />
        </label>
        <p className="mt-3 text-sm text-zinc-400">Max 100 MB. Only .csv / .xlsx / .json. {msg}</p>
        {projectFilter && (
          <p className="mt-3 text-sm text-zinc-300">
            Showing datasets for project <b>{filterProject?.name ?? projectFilter}</b>.{' '}
            <Link href="/datasets" className="font-medium text-blue-400 hover:text-blue-300">Show all datasets</Link>
          </p>
        )}
        <div className="mt-4 flex flex-wrap gap-3">
          <Metric label="Uploaded datasets" value={String(visible.length)} tone="sky" />
        </div>
        {loading ? (
          <div className="mt-4"><Skeleton lines={3} /></div>
        ) : visible.length === 0 ? (
          <div className="mt-4">
            <EmptyState icon={<FolderOpen className="h-6 w-6" aria-hidden />} tone="sky" title="No datasets yet" hint="Upload your first CSV above — then view its profile in EDA Studio." />
          </div>
        ) : (
          <ul className="mt-4 space-y-1 text-sm">
            {visible.map((d) => (
              <li key={d.id} className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-zinc-800 px-3 py-2.5 transition-colors hover:border-sky-500/50 hover:bg-white/[0.02]">
                <span className="chip chip-sm tone-sky" aria-hidden><Database className="h-4 w-4" /></span>
                <span className="font-medium">{d.name}</span>
                <span className="text-zinc-400">{d.rows.toLocaleString()} rows · {d.columns_count} cols</span>
                <Badge tone={STATUS_TONE[d.status] ?? 'neutral'}>{d.status}</Badge>
                <button className="font-medium text-blue-400 transition-colors hover:text-blue-300" onClick={async () => { const pr = await fetch(`${base}/api/v1/datasets/${d.id}/profile`); if (pr.ok) { setProfile(await pr.json()); setProfileId(d.id); } }}>View profile</button>
                <DeleteButton itemName={`dataset ${d.name}`} confirmText="Delete dataset" onDelete={() => deleteDataset(d.id)} />
              </li>
            ))}
          </ul>
        )}
      </MotionCard>
      {profile && (
        <MotionCard>
          <SectionTitle>Profile — {profile.shape.rows.toLocaleString()} rows × {profile.shape.columns} columns</SectionTitle>
          <ProfileColumnsTable columns={profile.columns} rows={profile.shape.rows} />
          <p className="mt-3 text-sm text-zinc-400">Duplicates: {profile.duplicate_rows} · Quality: {profile.quality_checks.join(' ')}</p>

          {/* One-click dataset fix (smart features, Nov 2026) */}
          <div className="mt-5 rounded-2xl border border-zinc-800 bg-zinc-950/40 p-4 md:p-5">
            <h3 className="flex items-center gap-2 text-base font-semibold tracking-tight">
              <Wrench className="h-4 w-4 text-sky-400" aria-hidden /> Fix dataset
            </h3>
            <p className="mt-1 text-sm text-zinc-400">Analyse the dataset first — the preview lists every proposed fix and why. Nothing changes until you apply it, and applying creates a NEW cleaned dataset; the original stays untouched.</p>
            <div className="mt-3 flex flex-wrap items-center gap-3">
              <div className="field min-w-48">
                <label className="label" htmlFor="fix-target">Target column</label>
                <select id="fix-target" value={fixTarget} onChange={(e) => setFixTarget(e.target.value)} className="input">
                  {profile.columns.map((c: any) => <option key={c.name} value={c.name}>{c.name}</option>)}
                </select>
              </div>
              <button className="btn mt-5" onClick={runFixPreview} disabled={fixBusy}>
                {fixBusy && <span className="spinner" aria-hidden />}
                {fixPreview ? 'Re-analyse fixes' : 'Analyse fixes'}
              </button>
              {fixMsg && <span className="mt-5 text-sm text-zinc-400">{fixMsg}</span>}
            </div>
            {fixPreview && (
              <div className="mt-4 space-y-3 text-sm">
                <p className="text-zinc-300">
                  Rows: <b>{fixPreview.rows_before.toLocaleString()}</b> → <b>{fixPreview.rows_after_estimate.toLocaleString()}</b> (estimate) · Columns: <b>{fixPreview.columns_before}</b> → <b>{fixPreview.columns_after_estimate}</b>
                </p>
                {fixPreview.fixes.length === 0 ? (
                  <p className="text-emerald-300">No fixes needed — the dataset looks clean.</p>
                ) : (
                  <div className="space-y-2">
                    {fixPreview.fixes.map((f: any) => (
                      <label key={f.id} className={`flex cursor-pointer items-start gap-3 rounded-xl border px-3 py-2.5 ${f.warning ? 'border-amber-500/50 bg-amber-500/5' : 'border-zinc-800 hover:border-sky-500/50'}`}>
                        <input type="checkbox" checked={fixChecked[f.id] ?? f.selected} onChange={(e) => setFixChecked((s) => ({ ...s, [f.id]: e.target.checked }))} className="mt-0.5 h-4 w-4 accent-sky-500" aria-label={f.title} />
                        <span className="min-w-0 flex-1">
                          <span className="flex flex-wrap items-center gap-2 font-medium">
                            {f.title}
                            {f.warning && <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/15 px-2 py-0.5 text-xs font-medium text-amber-300"><AlertTriangle className="h-3 w-3" aria-hidden /> Warning — uncheck to keep it</span>}
                          </span>
                          <span className="mt-0.5 block text-zinc-400">{f.detail}</span>
                          <span className="mt-0.5 block text-xs text-zinc-500">{f.reason}</span>
                        </span>
                      </label>
                    ))}
                  </div>
                )}
                {fixPreview.balance?.counts && Object.keys(fixPreview.balance.counts).length > 1 && (
                  <div className="rounded-xl border border-zinc-800 p-3">
                    <p className="font-medium">Class balance (optional — default off)</p>
                    <p className="mt-0.5 text-zinc-400">Current classes: {Object.entries(fixPreview.balance.counts).map(([k, v]: any) => `${k}: ${Number(v).toLocaleString()}`).join(' · ')}</p>
                    <div className="mt-2 flex flex-wrap gap-4">
                      {fixPreview.balance.options.map((o: string) => (
                        <label key={o} className="flex cursor-pointer items-center gap-1.5">
                          <input type="radio" name="fix-balance" value={o} checked={fixBalance === o} onChange={() => setFixBalance(o)} className="h-4 w-4 accent-sky-500" />
                          {o === 'none' ? 'None (as is)' : o === 'undersample' ? `Undersample → ${fixPreview.balance.undersample_rows?.toLocaleString()} rows` : `Oversample → ${fixPreview.balance.oversample_rows?.toLocaleString()} rows`}
                        </label>
                      ))}
                    </div>
                    <p className="mt-1 text-xs text-zinc-500">Balancing applies to the cleaned dataset; the train/test split still balances train only.</p>
                  </div>
                )}
                <button className="btn" onClick={applyFixes} disabled={fixBusy}>
                  {fixBusy && <span className="spinner" aria-hidden />}
                  Apply selected fixes
                </button>
              </div>
            )}
          </div>
        </MotionCard>
      )}
    </Page>
  );
}

export default function Datasets() {
  return (
    <Suspense fallback={<Page><PageHeader title="Datasets" subtitle="Upload a CSV, Excel or JSON file — then view its profile in EDA Studio. Max 100 MB." /><Skeleton lines={3} /></Page>}>
      <DatasetsInner />
    </Suspense>
  );
}
