'use client';
import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { FlaskConical, Star } from 'lucide-react';
import { apiBase } from '@/lib/store';
import { Alert, Badge, EmptyState, MotionCard, Page, PageHeader, ProgressBar, SectionTitle, Skeleton } from '@/components/ui';
import { MetricBars, RocCurveChart, toneForModel, type CurveSeries, type MetricBarGroup } from '@/components/charts';

const CLS = ['logistic_regression', 'decision_tree', 'random_forest', 'svm', 'knn', 'gradient_boosting', 'xgboost'];
const REG = ['linear_regression', 'ridge', 'lasso', 'decision_tree_regressor', 'random_forest_regressor', 'gradient_boosting_regressor', 'xgboost_regressor'];

export default function AutoMLLab() {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [dsId, setDsId] = useState('');
  const [task, setTask] = useState<'classification' | 'regression'>('classification');
  const [selected, setSelected] = useState<string[]>(['logistic_regression', 'random_forest']);
  const [result, setResult] = useState<any>(null);
  const [msg, setMsg] = useState('');
  const [loading, setLoading] = useState(true);
  const [training, setTraining] = useState(false);
  const base = apiBase();
  const models = task === 'classification' ? CLS : REG;

  useEffect(() => {
    fetch(`${base}/api/v1/datasets`).then((r) => r.ok ? r.json() : []).then((d) => { setDatasets(d); if (d[0]) setDsId(d[0].id); }).catch(() => {}).finally(() => setLoading(false));
  }, [base]);

  const toggle = (m: string) => setSelected((s) => s.includes(m) ? s.filter((x) => x !== m) : [...s, m]);

  const train = async () => {
    if (!dsId) { setMsg('First upload a CSV from the Datasets page and preprocess it in EDA Studio.'); return; }
    setTraining(true);
    setMsg('Training is running… (on CPU, this may take a while)');
    try {
      const r = await fetch(`${base}/api/v1/datasets/${dsId}/train`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ task, models: selected, cv_folds: 3, search: 'none', random_state: 42 }) });
      if (!r.ok) { setMsg(`Training failed: ${await r.text()}`); return; }
      const data = await r.json();
      setResult(data);
      setMsg(`Done — best model by test ${data.best_metric}: ${data.best_model} (${data.best_value.toFixed(3)}). Best by this metric only, not universally best.`);
    } finally { setTraining(false); }
  };

  return (
    <Page>
      <PageHeader
        title="AutoML Lab"
        subtitle="Dataset upload + preprocessing are required first. Only the models you select will train — nothing is trained blindly."
      />
      <MotionCard>
        <div className="grid gap-3 sm:grid-cols-2">
          <div className="field">
            <label className="label" htmlFor="automl-dataset">Dataset</label>
            <select id="automl-dataset" value={dsId} onChange={(e) => setDsId(e.target.value)} className="input" disabled={loading}>
              {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
            <p className="helper">Choose a preprocessed dataset to train on.</p>
          </div>
          <div className="field">
            <label className="label" htmlFor="automl-task">Task</label>
            <select id="automl-task" value={task} onChange={(e) => { setTask(e.target.value as any); setSelected(e.target.value === 'classification' ? ['logistic_regression', 'random_forest'] : ['linear_regression', 'random_forest_regressor']); }} className="input">
              <option value="classification">Classification</option>
              <option value="regression">Regression</option>
            </select>
            <p className="helper">Classification = predict a category (e.g. churn Yes/No).</p>
          </div>
        </div>
        <div className="mt-4">
          <p className="label">Models — select the ones to train (only selected models will train)</p>
          <div className="flex flex-wrap gap-2">
            {models.map((m) => (
              <motion.button
                key={m}
                type="button"
                onClick={() => toggle(m)}
                whileHover={{ scale: 1.04 }}
                whileTap={{ scale: 0.96 }}
                aria-pressed={selected.includes(m)}
                className={`rounded-full border px-3 py-1.5 text-sm transition-colors focus-visible:outline-none ${
                  selected.includes(m)
                    ? 'border-teal-500 bg-teal-600 font-medium text-white shadow-lg shadow-teal-600/30'
                    : 'border-zinc-700 text-zinc-300 hover:border-zinc-500 hover:bg-zinc-800'
                }`}
              >
                {m}
              </motion.button>
            ))}
          </div>
        </div>
        <div className="mt-5 flex flex-wrap items-center gap-3">
          <button onClick={train} className="btn" disabled={!dsId || selected.length === 0 || training}>
            {training && <span className="spinner" aria-hidden />}
            {training ? 'Training is running…' : 'Train selected models'}
          </button>
          <span className="text-sm text-zinc-400">{!training && msg}</span>
        </div>
        {training && (
          <div className="mt-4">
            <ProgressBar label="Training is running… (on CPU, this may take a while)" />
          </div>
        )}
        {loading && <div className="mt-4"><Skeleton lines={2} /></div>}
        {!loading && datasets.length === 0 && (
          <div className="mt-4">
            <EmptyState icon={<FlaskConical className="h-6 w-6" aria-hidden />} tone="teal" title="No datasets yet" hint="First upload a CSV from the Datasets page and preprocess it in EDA Studio, then train here." />
          </div>
        )}
      </MotionCard>
      {result && (
        <MotionCard>
          <div className="flex flex-wrap items-center gap-2">
            <SectionTitle>Comparison — experiment {result.experiment_id.slice(0, 8)}…</SectionTitle>
            <Badge tone="info">Best: {result.best_model}</Badge>
          </div>
          <div className="mt-3 overflow-x-auto rounded-xl border border-zinc-800">
            <table className="table">
              <thead><tr><th>Model</th><th>CV mean</th><th>{task === 'classification' ? 'Accuracy / F1' : 'RMSE / R2'}</th></tr></thead>
              <tbody>
                {result.results.map((r: any) => (
                  <tr key={r.model}>
                    <td className="font-medium">{r.model}{r.model === result.best_model && <Star className="ml-1 inline h-3.5 w-3.5 fill-amber-400 text-amber-400" aria-label="Best model" />}</td>
                    <td className="tabular-nums">{r.cv_mean.toFixed(3)} ± {r.cv_std.toFixed(3)}</td>
                    <td className="tabular-nums">{task === 'classification' ? `${r.test_metrics.accuracy.toFixed(3)} / ${r.test_metrics.f1.toFixed(3)}` : `${r.test_metrics.rmse.toFixed(2)} / ${r.test_metrics.r2.toFixed(3)}`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {result.skipped.length > 0 && (
            <div className="mt-3">
              <Alert tone="amber" title="Skipped models">{result.skipped.map((s: any) => `${s.model} — ${s.reason}`).join('; ')}</Alert>
            </div>
          )}
          <p className="mt-3 text-xs text-zinc-500">{result.selection_note}</p>
        </MotionCard>
      )}
      {result && (
        <MotionCard>
          <SectionTitle>Model comparison charts</SectionTitle>
          <p className="mt-1 text-sm text-zinc-400">Same test-set numbers as the table above — drawn as bars so the best model is obvious at a glance.</p>
          <div className="mt-4">
            <MetricBars
              title={task === 'classification' ? 'Test metrics per model' : 'Test R² per model'}
              groups={result.results.map((r: any, i: number): MetricBarGroup => {
                if (task === 'classification') {
                  return {
                    label: r.model,
                    tone: toneForModel(i),
                    bars: [
                      { label: 'F1', value: r.test_metrics.f1 ?? null, tone: 'teal' },
                      { label: 'Accuracy', value: r.test_metrics.accuracy ?? null, tone: 'sky' },
                      { label: 'ROC-AUC', value: r.test_metrics.roc_auc ?? null, tone: 'violet' },
                    ],
                    note: r.model === result.best_model ? 'Best by ' + result.best_metric : undefined,
                  };
                }
                return {
                  label: r.model,
                  tone: toneForModel(i),
                  bars: [{ label: 'R²', value: r.test_metrics.r2 ?? null, tone: 'teal' }],
                  note: `RMSE ${r.test_metrics.rmse?.toFixed(2) ?? '—'}${r.model === result.best_model ? ' · Best by ' + result.best_metric : ''}`,
                };
              })}
            />
          </div>
          {task === 'classification' && (
            <div className="mt-6">
              {(() => {
                const series: CurveSeries[] = result.results
                  .map((r: any, i: number) => ({ model: r.model, tone: toneForModel(i), roc: r.roc_curve ?? null, pr: r.pr_curve ?? null }))
                  .filter((s: CurveSeries) => s.roc);
                if (series.length === 0) {
                  return <p className="text-sm text-zinc-400">ROC curves need predicted probabilities — none of these models provide them (binary classification only).</p>;
                }
                return <RocCurveChart series={series} title="ROC / Precision–Recall curves — test set" />;
              })()}
            </div>
          )}
        </MotionCard>
      )}
    </Page>
  );
}
