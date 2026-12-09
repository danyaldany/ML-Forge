'use client';
import { useCallback, useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Archive, Download, Upload } from 'lucide-react';
import { apiBase } from '@/lib/store';
import { Badge, DeleteButton, EmptyState, MotionCard, Page, PageHeader, SectionTitle, Skeleton, fadeUp } from '@/components/ui';

const STAGE_TONE: Record<string, 'success' | 'warning' | 'info' | 'neutral'> = {
  production: 'success',
  staging: 'warning',
  archived: 'neutral',
};

export default function ModelRegistry() {
  const [models, setModels] = useState<any[]>([]);
  const [mlflow, setMlflow] = useState<any>(null);
  const [msg, setMsg] = useState('');
  const [loading, setLoading] = useState(true);
  const [stagingId, setStagingId] = useState<string | null>(null);
  /* Batch prediction (smart features, Nov 2026): one CSV in, one CSV out. */
  const [batchBusyId, setBatchBusyId] = useState<string | null>(null);
  const [batchMsg, setBatchMsg] = useState('');
  const [batchMsgId, setBatchMsgId] = useState<string | null>(null);
  const base = apiBase();

  const load = useCallback(() => {
    fetch(`${base}/api/v1/registry/models`).then((r) => r.ok ? r.json() : []).then(setModels).catch(() => {});
    fetch(`${base}/api/v1/registry/mlflow-status`).then((r) => r.ok ? r.json() : null).then(setMlflow).catch(() => {}).finally(() => setLoading(false));
  }, [base]);
  useEffect(load, [load]);

  const setStage = async (id: string, stage: string) => {
    setStagingId(id);
    const r = await fetch(`${base}/api/v1/registry/models/${id}/stage`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ stage }) });
    if (r.ok) { setMsg(`Stage set to ${stage}.`); load(); } else setMsg(`Failed: ${await r.text()}`);
    setStagingId(null);
  };

  const deleteModel = async (id: string, name: string) => {
    const r = await fetch(`${base}/api/v1/registry/models/${id}`, { method: 'DELETE' });
    if (!r.ok) { setMsg(`Could not delete model: ${await r.text()}`); return; }
    setMsg(`Model ${name} deleted — its stored .joblib file was deleted with it.`);
    load();
  };

  const batchPredict = async (model: any, file: File | undefined) => {
    if (!file) return;
    setBatchBusyId(model.id);
    setBatchMsgId(model.id);
    setBatchMsg('Predicting…');
    try {
      const fd = new FormData();
      fd.append('file', file);
      const r = await fetch(`${base}/api/v1/registry/models/${model.id}/predict-batch`, { method: 'POST', body: fd });
      if (!r.ok) { setBatchMsg(`Batch prediction failed: ${await r.text()}`); return; }
      const text = await r.text();
      const rows = Math.max(0, text.trim().split('\n').length - 1);
      const blob = new Blob([text], { type: 'text/csv' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${model.name}-predictions.csv`;
      a.click();
      URL.revokeObjectURL(url);
      setBatchMsg(`Done — ${rows.toLocaleString()} rows predicted. The CSV (same columns + prediction, probability_* columns) has been downloaded.`);
    } catch { setBatchMsg('Could not reach the backend.'); } finally { setBatchBusyId(null); }
  };

  return (
    <Page>
      <PageHeader
        title="Model Registry"
        subtitle="Every trained model is registered here with its version — metrics, dataset reference, experiment and stage."
      />
      <MotionCard>
        <SectionTitle>MLflow tracking</SectionTitle>
        <p className="mt-2 text-sm text-zinc-400">
          {mlflow ? (mlflow.available ? `Available — ${mlflow.tracking_uri}` : `Unavailable: ${mlflow.reason}`) : 'Loading…'}
        </p>
        {msg && <p className="mt-2 text-sm text-amber-300">{msg}</p>}
      </MotionCard>
      {loading ? (
        <MotionCard><Skeleton lines={3} /></MotionCard>
      ) : models.length === 0 ? (
        <MotionCard>
          <EmptyState icon={<Archive className="h-6 w-6" aria-hidden />} tone="violet" title="No registered models yet" hint="Train models in AutoML Lab — every trained model is registered here with a version." />
        </MotionCard>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {models.map((m) => (
            <motion.div key={m.id} variants={fadeUp} className="card card-hover">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-2">
                  <span className="chip chip-sm tone-violet" aria-hidden><Archive className="h-4 w-4" /></span>
                  <b>{m.name} <span className="font-normal text-zinc-400">{m.version}</span></b>
                </span>
                <span className="flex items-center gap-2">
                  <Badge tone={STAGE_TONE[m.stage] ?? 'info'}>{m.stage}</Badge>
                  <DeleteButton itemName={`model ${m.name} ${m.version}`} confirmText="Delete model" onDelete={() => deleteModel(m.id, m.name)} />
                </span>
              </div>
              <p className="mt-2 text-sm text-zinc-300">F1 {m.metrics.f1?.toFixed(3) ?? '—'} · Accuracy {m.metrics.accuracy?.toFixed(3) ?? '—'} · R² {m.metrics.r2?.toFixed(3) ?? '—'}</p>
              <p className="mt-1 text-sm text-zinc-400">Dataset: {m.dataset ?? '—'} · Experiment: {m.experiment_name} · {new Date(m.created_at).toLocaleString()}</p>
              <div className="mt-3 flex flex-wrap gap-2">
                <a className="btn-ghost text-xs" href={`${base}/api/v1/registry/models/${m.id}/download`}><Download className="h-3.5 w-3.5" aria-hidden /> Download .joblib</a>
                <label className={`btn-ghost cursor-pointer text-xs ${batchBusyId === m.id ? 'opacity-70' : ''}`}>
                  {batchBusyId === m.id && <span className="spinner spinner-dark" aria-hidden />}
                  <Upload className="h-3.5 w-3.5" aria-hidden /> Batch predict (CSV)
                  <input type="file" accept=".csv" className="hidden" disabled={batchBusyId === m.id} onChange={(e) => { batchPredict(m, e.target.files?.[0]); e.target.value = ''; }} />
                </label>
                {(['staging', 'production', 'archived'] as const).map((s) => (
                  <button key={s} onClick={() => setStage(m.id, s)} className="btn-ghost text-xs" disabled={stagingId === m.id}>
                    {stagingId === m.id && <span className="spinner spinner-dark" aria-hidden />}
                    Move to {s}
                  </button>
                ))}
              </div>
              <p className="mt-2 text-xs text-zinc-500">Batch predict: upload a CSV of new rows (no target column needed — max 10,000 rows). You get back the same columns plus prediction and probability_* columns as a downloaded CSV. Extra columns are ignored.</p>
              {batchMsgId === m.id && batchMsg && <p className="mt-1 text-sm text-zinc-400">{batchMsg}</p>}
            </motion.div>
          ))}
        </div>
      )}
    </Page>
  );
}
