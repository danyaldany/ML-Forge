'use client';
import { useCallback, useEffect, useState } from 'react';
import { TestTube } from 'lucide-react';
import { apiBase } from '@/lib/store';
import { Alert, Badge, DeleteButton, EmptyState, MotionCard, Page, PageHeader, ProgressBar, SectionTitle, Skeleton } from '@/components/ui';
import { ConfusionMatrixHeatmap, MetricBars, PerClassBars, RocCurveChart, toneForModel, type CurveSeries, type MetricBarGroup } from '@/components/charts';

export default function Experiments() {
  const [exps, setExps] = useState<any[]>([]);
  const [expId, setExpId] = useState('');
  const [evalData, setEvalData] = useState<any>(null);
  const [explain, setExplain] = useState<any>(null);
  const [msg, setMsg] = useState('');
  const [loading, setLoading] = useState(true);
  const [evaluating, setEvaluating] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  /* Per-prediction explanation (smart features, Nov 2026): one test row,
     explained with SHAP when available. */
  const [predRow, setPredRow] = useState(0);
  const [predExplain, setPredExplain] = useState<any>(null);
  const [predBusy, setPredBusy] = useState(false);
  const [predMsg, setPredMsg] = useState('');
  const base = apiBase();

  /* History compare (18 Nov 2026 model-charts feature): best run per
     experiment, from the stored test metrics the list endpoint returns.
     Classification compares by F1, regression by R². */
  const bestRun = (exp: any) => {
    const runs = exp.runs ?? [];
    if (runs.length === 0) return null;
    const key = exp.task === 'regression' ? 'r2' : 'f1';
    let best = runs[0];
    for (const r of runs) {
      const bv = best.metrics?.[key];
      const cv = r.metrics?.[key];
      if (cv !== undefined && cv !== null && (bv === undefined || bv === null || cv > bv)) best = r;
    }
    return best;
  };
  const toggleCompare = (id: string) =>
    setCompareIds((ids) => (ids.includes(id) ? ids.filter((x) => x !== id) : ids.length >= 5 ? ids : [...ids, id]));
  const compared = exps.filter((e) => compareIds.includes(e.id));

  const load = useCallback(async () => {
    try {
      const r = await fetch(`${base}/api/v1/experiments`);
      const d = r.ok ? await r.json() : [];
      setExps(d);
      if (d[0]) setExpId(d[0].id);
    } catch { /* backend not running yet */ } finally { setLoading(false); }
  }, [base]);
  useEffect(() => { load(); }, [load]);

  const loadEval = async () => {
    if (!expId) return;
    setEvaluating(true);
    setMsg('Loading evaluation…');
    try {
      const r = await fetch(`${base}/api/v1/experiments/${expId}/evaluation?metric=f1`);
      if (!r.ok) { setMsg(`Failed: ${await r.text()}`); return; }
      const data = await r.json();
      setEvalData(data);
      setMsg('');
      const best = data.best_model;
      const er = await fetch(`${base}/api/v1/experiments/${expId}/explain?model=${best}`);
      if (er.ok) setExplain(await er.json());
    } finally { setEvaluating(false); }
  };

  const loadPredExplain = async () => {
    if (!expId || !explain?.model) return;
    setPredBusy(true); setPredMsg('Explaining this row…'); setPredExplain(null);
    try {
      const r = await fetch(`${base}/api/v1/experiments/${expId}/explain/prediction?model=${explain.model}&row_index=${predRow}`);
      if (!r.ok) { setPredMsg(`Failed: ${await r.text()}`); return; }
      setPredExplain(await r.json());
      setPredMsg('');
    } catch { setPredMsg('Could not reach the backend.'); } finally { setPredBusy(false); }
  };

  const deleteExperiment = async () => {
    if (!expId) return;
    const r = await fetch(`${base}/api/v1/experiments/${expId}`, { method: 'DELETE' });
    if (!r.ok) { setMsg(`Could not delete experiment: ${await r.text()}`); return; }
    setEvalData(null);
    setExplain(null);
    setExpId('');
    setMsg('Experiment deleted — its training runs, metrics and model files were deleted with it.');
    await load();
  };

  const selected = exps.find((e) => e.id === expId);

  return (
    <Page>
      <PageHeader
        title="Experiments"
        subtitle="Train models in AutoML Lab, then select an experiment here to see its evaluation and explainability."
      />
      <MotionCard>
        {loading ? (
          <Skeleton lines={2} />
        ) : exps.length === 0 ? (
          <EmptyState icon={<TestTube className="h-6 w-6" aria-hidden />} tone="amber" title="No experiments yet" hint="Train models in AutoML Lab first — then see their evaluation and explainability here." />
        ) : (
          <div className="flex flex-wrap items-center gap-3">
            <div className="field min-w-64 flex-1">
              <label className="label" htmlFor="exp-select">Experiment</label>
              <select id="exp-select" value={expId} onChange={(e) => setExpId(e.target.value)} className="input">
                {exps.map((e) => <option key={e.id} value={e.id}>{e.name} — {e.models.join(', ')}</option>)}
              </select>
            </div>
            <button onClick={loadEval} className="btn mt-5" disabled={evaluating}>
              {evaluating && <span className="spinner" aria-hidden />}
              Evaluate
            </button>
            {selected && (
              <span className="mt-5">
                <DeleteButton itemName={`experiment ${selected.name}`} confirmText="Delete experiment" onDelete={deleteExperiment} />
              </span>
            )}
            <span className="mt-5 text-sm text-zinc-400">{!evaluating && msg}</span>
          </div>
        )}
        {evaluating && (
          <div className="mt-4">
            <ProgressBar label="Loading evaluation…" />
          </div>
        )}
      </MotionCard>
      {evalData && (
        <MotionCard>
          <div className="flex flex-wrap items-center gap-2">
            <SectionTitle>Best by {evalData.metric_used}: {evalData.best_model}</SectionTitle>
            <Badge tone="info">{evalData.metric_used}</Badge>
          </div>
          <p className="mt-2 text-sm text-zinc-400">{evalData.recommendation}</p>
          {evalData.task === 'classification' && (() => {
            const series: CurveSeries[] = evalData.evaluations
              .map((ev: any, i: number) => ({ model: ev.model, tone: toneForModel(i), roc: ev.roc_curve ?? null, pr: ev.pr_curve ?? null }))
              .filter((s: CurveSeries) => s.roc);
            if (series.length === 0) return null;
            return (
              <div className="mt-4">
                <RocCurveChart series={series} title="ROC / Precision–Recall curves — test set" />
              </div>
            );
          })()}
          <div className="mt-3 space-y-3">
            {evalData.evaluations.map((ev: any) => (
              <div key={ev.model} className="rounded-xl border border-zinc-800 p-4 transition-colors hover:border-amber-500/40">
                <div className="flex flex-wrap items-center gap-2">
                  <b>{ev.model}</b>
                  {ev.model === evalData.best_model && <Badge tone="success">Best</Badge>}
                </div>
                <p className="mt-1 text-sm text-zinc-300">Accuracy {ev.test_metrics.accuracy?.toFixed(3)} · F1 {ev.test_metrics.f1?.toFixed(3)} · ROC-AUC {ev.test_metrics.roc_auc?.toFixed(3) ?? '—'} · Train acc {ev.train_metrics.accuracy?.toFixed(3)}</p>
                <p className="mt-1 text-sm text-amber-300">{ev.overfitting.note}</p>
                {ev.confusion_matrix && (
                  <div className="mt-3">
                    <p className="text-sm font-semibold">Confusion matrix</p>
                    <ConfusionMatrixHeatmap matrix={ev.confusion_matrix.matrix} labels={ev.confusion_matrix.labels} />
                  </div>
                )}
                {ev.classification_report && <PerClassBars report={ev.classification_report} />}
              </div>
            ))}
          </div>
        </MotionCard>
      )}
      {exps.length > 0 && (
        <MotionCard>
          <SectionTitle>Compare experiments</SectionTitle>
          <p className="mt-1 text-sm text-zinc-400">Pick 2–5 past runs to compare their best models side by side. Metrics are the stored test metrics from each run — no re-training.</p>
          <div className="mt-3 space-y-2">
            {exps.map((e) => {
              const best = bestRun(e);
              const checked = compareIds.includes(e.id);
              return (
                <label key={e.id} className="flex cursor-pointer flex-wrap items-center gap-3 rounded-xl border border-zinc-800 px-3 py-2 hover:border-amber-500/40">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleCompare(e.id)}
                    className="h-4 w-4 accent-amber-500"
                    aria-label={`Compare experiment ${e.name}`}
                  />
                  <span className="min-w-0 flex-1">
                    <span className="font-medium">{e.name}</span>
                    <span className="ml-2 text-xs text-zinc-400">{e.task} · {e.target_column} · {new Date(e.created_at).toLocaleDateString()}</span>
                  </span>
                  {best && (
                    <span className="text-sm text-zinc-300">
                      Best: <b>{best.model_name}</b> · {e.task === 'regression' ? `R² ${best.metrics?.r2?.toFixed(3) ?? '—'}` : `F1 ${best.metrics?.f1?.toFixed(3) ?? '—'}`}
                    </span>
                  )}
                </label>
              );
            })}
          </div>
          {compared.length >= 2 ? (
            <div className="mt-4">
              <div className="overflow-x-auto rounded-xl border border-zinc-800">
                <table className="table">
                  <thead><tr><th>Experiment</th><th>Best model</th><th>F1</th><th>Accuracy</th><th>ROC-AUC</th><th>R²</th><th>RMSE</th></tr></thead>
                  <tbody>
                    {compared.map((e) => {
                      const best = bestRun(e);
                      const m = best?.metrics ?? {};
                      return (
                        <tr key={e.id}>
                          <td className="font-medium">{e.name}</td>
                          <td>{best?.model_name ?? '—'}</td>
                          <td className="tabular-nums">{m.f1?.toFixed(3) ?? '—'}</td>
                          <td className="tabular-nums">{m.accuracy?.toFixed(3) ?? '—'}</td>
                          <td className="tabular-nums">{m.roc_auc?.toFixed(3) ?? '—'}</td>
                          <td className="tabular-nums">{m.r2?.toFixed(3) ?? '—'}</td>
                          <td className="tabular-nums">{m.rmse?.toFixed(2) ?? '—'}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="mt-4">
                <MetricBars
                  title="Best model per experiment (F1 for classification, R² for regression)"
                  groups={compared.map((e, i): MetricBarGroup => {
                    const best = bestRun(e);
                    const m = best?.metrics ?? {};
                    const isReg = e.task === 'regression';
                    return {
                      label: e.name,
                      tone: toneForModel(i),
                      bars: isReg
                        ? [{ label: 'R²', value: m.r2 ?? null, tone: 'teal' }]
                        : [
                          { label: 'F1', value: m.f1 ?? null, tone: 'teal' },
                          { label: 'Accuracy', value: m.accuracy ?? null, tone: 'sky' },
                          { label: 'ROC-AUC', value: m.roc_auc ?? null, tone: 'violet' },
                        ],
                      note: best ? `Best model: ${best.model_name}` : undefined,
                    };
                  })}
                />
              </div>
            </div>
          ) : (
            <p className="mt-3 text-sm text-zinc-400">Select at least 2 experiments to see the comparison table and chart.</p>
          )}
        </MotionCard>
      )}
      {explain && (
        <MotionCard>
          <SectionTitle>Explainability — {explain.model}</SectionTitle>
          <p className="mt-2 text-sm text-zinc-400">{explain.shap.available ? 'SHAP is available.' : `SHAP: ${explain.shap.reason}`}</p>
          <p className="mt-3 text-sm font-semibold">Permutation importance (test set)</p>
          <div className="mt-2 space-y-2">
            {explain.permutation_importance.map((f: any) => (
              <div key={f.feature} className="flex items-center gap-2 text-sm">
                <span className="w-48 shrink-0 truncate font-medium">{f.feature}</span>
                <div className="h-3 flex-1 overflow-hidden rounded-full bg-zinc-800"><div className="h-3 rounded-full bg-gradient-to-r from-amber-500 to-orange-500 transition-all duration-500" style={{ width: `${Math.min(100, Math.max(2, f.importance * 200))}%` }} /></div>
                <span className="w-16 shrink-0 text-right tabular-nums">{f.importance.toFixed(3)}</span>
              </div>
            ))}
          </div>
          {explain.shap?.available && (
            <div className="mt-5">
              <p className="text-sm font-semibold">SHAP — mean |SHAP| value (global importance)</p>
              <p className="mt-0.5 text-xs text-zinc-500">{explain.shap.method}</p>
              <div className="mt-2 space-y-2">
                {explain.shap.mean_abs_shap.slice(0, 10).map((f: any) => {
                  const max = explain.shap.mean_abs_shap[0]?.importance || 1;
                  return (
                    <div key={f.feature} className="flex items-center gap-2 text-sm">
                      <span className="w-48 shrink-0 truncate font-medium">{f.feature}</span>
                      <div className="h-3 flex-1 overflow-hidden rounded-full bg-zinc-800"><div className="h-3 rounded-full bg-gradient-to-r from-violet-500 to-purple-400 transition-all duration-500" style={{ width: `${Math.min(100, Math.max(2, (f.importance / max) * 100))}%` }} /></div>
                      <span className="w-16 shrink-0 text-right tabular-nums">{f.importance.toFixed(3)}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
          <p className="mt-3 text-xs text-zinc-500">{explain.method_note}</p>

          {/* Per-prediction explanation (smart features, Nov 2026) */}
          <div className="mt-5 rounded-2xl border border-zinc-800 bg-zinc-950/40 p-4">
            <p className="text-sm font-semibold">Explain one prediction</p>
            <p className="mt-0.5 text-xs text-zinc-500">Pick a test row — SHAP shows which features pushed this prediction up or down from the base value.</p>
            <div className="mt-3 flex flex-wrap items-center gap-3">
              <div className="field min-w-32">
                <label className="label" htmlFor="pred-row">Test row index</label>
                <input id="pred-row" type="number" min={0} value={predRow} onChange={(e) => setPredRow(Math.max(0, Number(e.target.value) || 0))} className="input" />
              </div>
              <button className="btn mt-5" onClick={loadPredExplain} disabled={predBusy}>
                {predBusy && <span className="spinner" aria-hidden />}
                Explain this row
              </button>
              {predMsg && <span className="mt-5 text-sm text-zinc-400">{predMsg}</span>}
            </div>
            {predExplain && (
              <div className="mt-4 space-y-2 text-sm">
                <p>
                  Prediction: <b>{String(predExplain.prediction)}</b>
                  {predExplain.actual !== undefined && <> · Actual: <b>{String(predExplain.actual)}</b></>}
                  {predExplain.base_value !== undefined && <> · Base value: <span className="tabular-nums">{Number(predExplain.base_value).toFixed(3)}</span></>}
                </p>
                <p className="text-xs text-zinc-500">{predExplain.method}</p>
                {(() => {
                  const max = Math.max(...predExplain.contributions.map((c: any) => Math.abs(c.contribution)), 0.001);
                  return predExplain.contributions.slice(0, 10).map((c: any) => (
                    <div key={c.feature} className="flex items-center gap-2">
                      <span className="w-48 shrink-0 truncate font-medium">{c.feature}</span>
                      <div className="h-3 flex-1 overflow-hidden rounded-full bg-zinc-800">
                        <div className={`h-3 rounded-full transition-all duration-500 ${c.contribution >= 0 ? 'bg-emerald-500' : 'bg-rose-500'}`} style={{ width: `${Math.min(100, Math.max(2, (Math.abs(c.contribution) / max) * 100))}%` }} />
                      </div>
                      <span className="w-20 shrink-0 text-right tabular-nums">{c.contribution >= 0 ? '+' : ''}{c.contribution.toFixed(3)}</span>
                    </div>
                  ));
                })()}
                <p className="text-xs text-zinc-500">Green pushes the prediction up, red pushes it down (relative to the base value).</p>
              </div>
            )}
          </div>
        </MotionCard>
      )}
    </Page>
  );
}
