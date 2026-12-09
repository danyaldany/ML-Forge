'use client';
import { useMemo, useState } from 'react';
import type { Tone } from '@/lib/nav';

/* Shared model-chart visuals (18 Nov 2026 model-charts feature).
   All charts render REAL backend data only — metric bars from test_metrics,
   ROC/PR curves from roc_curve/pr_curve, confusion matrix + per-class bars
   from the evaluation endpoint. Plain SVG/divs, no chart library, reusing
   the tone colour system in globals.css (var(--tone) inside .tone-*). */

/* One tone per model, cycling — the same model keeps its colour across
   the bar chart, the ROC chart and the legend within one view. */
export const MODEL_TONES: Tone[] = ['teal', 'sky', 'blue', 'violet', 'emerald', 'amber', 'rose'];

export function toneForModel(index: number): Tone {
  return MODEL_TONES[index % MODEL_TONES.length];
}

/* ------------------------------------------------------------------ */
/* Metric bars: grouped horizontal bars, one group per model.          */
/* Values are 0–1 metrics (F1, accuracy, ROC-AUC, R²); a null value    */
/* renders as '—' instead of a fake zero.                              */
/* ------------------------------------------------------------------ */
export type MetricBarGroup = {
  label: string;
  tone: Tone;
  bars: { label: string; value: number | null; tone: Tone }[];
  note?: string;
};

export function MetricBars({ groups, title }: { groups: MetricBarGroup[]; title?: string }) {
  if (groups.length === 0) return null;
  return (
    <div>
      {title && <p className="mb-3 text-sm font-semibold">{title}</p>}
      <div className="space-y-4">
        {groups.map((g) => (
          <div key={g.label} className={`tone-${g.tone}`}>
            <div className="flex flex-wrap items-baseline gap-2">
              <span className="font-semibold">{g.label}</span>
              {g.note && <span className="text-xs text-zinc-400">{g.note}</span>}
            </div>
            <div className="mt-2 space-y-1.5">
              {g.bars.map((b) => (
                <div key={b.label} className={`tone-${b.tone} flex items-center gap-2 text-sm`}>
                  <span className="w-20 shrink-0 text-zinc-400">{b.label}</span>
                  <span className="h-2.5 min-w-0 flex-1 overflow-hidden rounded-full bg-zinc-800/60" aria-hidden>
                    <span
                      className="block h-full rounded-full"
                      style={{ width: `${b.value === null ? 0 : Math.max(0, Math.min(1, b.value)) * 100}%`, background: 'var(--tone)' }}
                    />
                  </span>
                  <span className="w-14 shrink-0 text-right tabular-nums text-zinc-300">
                    {b.value === null || b.value === undefined ? '—' : b.value.toFixed(3)}
                  </span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* ROC / precision-recall curve chart (binary classification only).    */
/* Plain SVG, one polyline per model, chance diagonal on the ROC view. */
/* ------------------------------------------------------------------ */
export type CurveData = { fpr: number[]; tpr: number[]; auc: number } | null;
export type PrCurveData = { recall: number[]; precision: number[]; auc: number } | null;

export type CurveSeries = {
  model: string;
  tone: Tone;
  roc: CurveData;
  pr: PrCurveData;
};

const PLOT = { left: 38, right: 336, top: 10, bottom: 216, width: 340, height: 250 };

function toXY(x: number, y: number): [number, number] {
  const px = PLOT.left + x * (PLOT.right - PLOT.left);
  const py = PLOT.bottom - y * (PLOT.bottom - PLOT.top);
  return [px, py];
}

export function RocCurveChart({ series, title }: { series: CurveSeries[]; title?: string }) {
  const [mode, setMode] = useState<'roc' | 'pr'>('roc');
  const usable = useMemo(() => series.filter((s) => (mode === 'roc' ? s.roc : s.pr)), [series, mode]);
  if (series.length === 0 || usable.length === 0) return null;

  const grid = [0, 0.25, 0.5, 0.75, 1];
  const xLabel = mode === 'roc' ? 'False positive rate' : 'Recall';
  const yLabel = mode === 'roc' ? 'True positive rate' : 'Precision';

  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        {title && <p className="text-sm font-semibold">{title}</p>}
        <div className="ml-auto flex gap-1 rounded-full border border-zinc-700 p-0.5 text-xs" role="tablist" aria-label="Curve type">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'roc'}
            onClick={() => setMode('roc')}
            className={`rounded-full px-2.5 py-1 ${mode === 'roc' ? 'bg-blue-600 font-medium text-white' : 'text-zinc-300 hover:bg-zinc-800'}`}
          >
            ROC curve
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'pr'}
            onClick={() => setMode('pr')}
            className={`rounded-full px-2.5 py-1 ${mode === 'pr' ? 'bg-blue-600 font-medium text-white' : 'text-zinc-300 hover:bg-zinc-800'}`}
          >
            Precision–Recall
          </button>
        </div>
      </div>
      <svg viewBox={`0 0 ${PLOT.width} ${PLOT.height}`} className="mt-2 w-full max-w-xl" role="img" aria-label={`${mode === 'roc' ? 'ROC' : 'Precision-Recall'} curves`}>
        {grid.map((g) => {
          const [gx] = toXY(g, 0);
          const [, gy] = toXY(0, g);
          return (
            <g key={g}>
              <line x1={gx} y1={PLOT.top} x2={gx} y2={PLOT.bottom} stroke="currentColor" className="text-zinc-800" strokeWidth="1" />
              <line x1={PLOT.left} y1={gy} x2={PLOT.right} y2={gy} stroke="currentColor" className="text-zinc-800" strokeWidth="1" />
              <text x={gx} y={PLOT.bottom + 14} textAnchor="middle" fontSize="9" className="fill-zinc-500">{g}</text>
              <text x={PLOT.left - 5} y={gy + 3} textAnchor="end" fontSize="9" className="fill-zinc-500">{g}</text>
            </g>
          );
        })}
        <text x={(PLOT.left + PLOT.right) / 2} y={PLOT.height - 4} textAnchor="middle" fontSize="10" className="fill-zinc-400">{xLabel}</text>
        <text x={10} y={(PLOT.top + PLOT.bottom) / 2} textAnchor="middle" fontSize="10" className="fill-zinc-400" transform={`rotate(-90 10 ${(PLOT.top + PLOT.bottom) / 2})`}>{yLabel}</text>
        {mode === 'roc' && (
          <line x1={PLOT.left} y1={PLOT.bottom} x2={PLOT.right} y2={PLOT.top} stroke="currentColor" className="text-zinc-600" strokeWidth="1" strokeDasharray="4 4" />
        )}
        {usable.map((s) => {
          const xs: number[] = mode === 'roc' ? s.roc!.fpr : s.pr!.recall;
          const ys: number[] = mode === 'roc' ? s.roc!.tpr : s.pr!.precision;
          const points = xs.map((x, i) => toXY(x, ys[i]).join(',')).join(' ');
          return (
            <polyline
              key={s.model}
              points={points}
              fill="none"
              strokeWidth="2"
              strokeLinejoin="round"
              strokeLinecap="round"
              className={`tone-${s.tone}`}
              style={{ stroke: 'var(--tone)' }}
            />
          );
        })}
      </svg>
      <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-zinc-400">
        {usable.map((s) => {
          const curve = mode === 'roc' ? s.roc! : s.pr!;
          return (
            <span key={s.model} className={`tone-${s.tone} inline-flex items-center gap-1.5`}>
              <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: 'var(--tone)' }} aria-hidden />
              {s.model} · AUC {curve.auc.toFixed(3)}
            </span>
          );
        })}
        {mode === 'roc' && <span className="text-zinc-500">Dashed line = random guessing (AUC 0.500).</span>}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Confusion matrix as a colour-coded heatmap table. Rows = actual,    */
/* columns = predicted. Darker green = more predictions in that cell.  */
/* ------------------------------------------------------------------ */
export function ConfusionMatrixHeatmap({ matrix, labels }: { matrix: number[][]; labels: string[] }) {
  const max = Math.max(1, ...matrix.flat());
  const total = matrix.flat().reduce((s, v) => s + v, 0);
  return (
    <div>
      <div className="mt-2 overflow-x-auto rounded-xl border border-zinc-800">
        <table className="table">
          <thead>
            <tr>
              <th>Actual \ Predicted</th>
              {labels.map((l) => <th key={l} className="text-center">{l}</th>)}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={labels[i]}>
                <td className="font-medium">{labels[i]}</td>
                {row.map((v, j) => {
                  const alpha = 0.05 + 0.5 * (v / max);
                  const isDiag = i === j;
                  return (
                    <td
                      key={j}
                      className={`text-center tabular-nums ${isDiag ? 'font-bold' : ''}`}
                      style={{ background: `rgb(16 185 129 / ${alpha})` }}
                      title={`${labels[i]} actually ${labels[i]}, predicted ${labels[j]}: ${v} (${total ? ((v / total) * 100).toFixed(1) : '0.0'}% of test rows)`}
                    >
                      {v}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-zinc-400">
        <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm" style={{ background: 'rgb(16 185 129 / 0.55)' }} aria-hidden /> More predictions in this cell</span>
        <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm" style={{ background: 'rgb(16 185 129 / 0.05)' }} aria-hidden /> Fewer predictions</span>
        <span>Bold cells = correct predictions (diagonal). {total.toLocaleString()} test rows.</span>
      </p>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Per-class precision / recall / F1 bars, from classification_report. */
/* 'accuracy', 'macro avg' and 'weighted avg' are summary rows, not     */
/* classes, so they are excluded.                                      */
/* ------------------------------------------------------------------ */
export function PerClassBars({ report }: { report: Record<string, any> }) {
  const classes = Object.entries(report).filter(
    ([k, v]) => k !== 'accuracy' && k !== 'macro avg' && k !== 'weighted avg' && v && typeof v === 'object',
  );
  if (classes.length === 0) return null;
  const metrics: { key: string; label: string; tone: Tone }[] = [
    { key: 'precision', label: 'Precision', tone: 'sky' },
    { key: 'recall', label: 'Recall', tone: 'teal' },
    { key: 'f1-score', label: 'F1', tone: 'emerald' },
  ];
  return (
    <div className="mt-3">
      <p className="mb-2 text-sm font-semibold">Per-class metrics</p>
      <div className="space-y-3">
        {classes.map(([label, vals]) => (
          <div key={label}>
            <p className="text-sm font-medium">
              {label}
              {typeof vals.support === 'number' && <span className="ml-2 text-xs font-normal text-zinc-400">{vals.support} test rows</span>}
            </p>
            <div className="mt-1.5 space-y-1.5">
              {metrics.map((m) => {
                const v = typeof vals[m.key] === 'number' ? vals[m.key] : null;
                return (
                  <div key={m.key} className={`tone-${m.tone} flex items-center gap-2 text-sm`}>
                    <span className="w-20 shrink-0 text-zinc-400">{m.label}</span>
                    <span className="h-2.5 min-w-0 flex-1 overflow-hidden rounded-full bg-zinc-800/60" aria-hidden>
                      <span
                        className="block h-full rounded-full"
                        style={{ width: `${v === null ? 0 : Math.max(0, Math.min(1, v)) * 100}%`, background: 'var(--tone)' }}
                      />
                    </span>
                    <span className="w-14 shrink-0 text-right tabular-nums text-zinc-300">{v === null ? '—' : v.toFixed(3)}</span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
