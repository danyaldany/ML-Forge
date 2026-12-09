'use client';
import { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, ArrowUpDown, Hash } from 'lucide-react';
import type { Tone } from '@/lib/nav';
import { Badge } from '@/components/ui';

/* Shared EDA profile visuals (18 Nov 2026 EDA display fix): the profile
   used to render as raw JSON dumps and plain bullet lists. These components
   render the same backend data as bars, tables and a heatmap instead. */

export type ProfileColumn = {
  name: string;
  dtype: string;
  missing: number;
  missing_pct: number;
  unique?: number;
};

/* ------------------------------------------------------------------ */
/* Columns table: name, type badge, missing (count + % + bar), unique. */
/* Sortable by clicking a column header. Missing > 0 stands out amber. */
/* ------------------------------------------------------------------ */
type SortKey = 'name' | 'dtype' | 'missing' | 'unique';

export function ProfileColumnsTable({ columns, rows }: { columns: ProfileColumn[]; rows: number }) {
  const [sortKey, setSortKey] = useState<SortKey>('name');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');

  const sorted = useMemo(() => {
    const arr = [...columns];
    const dir = sortDir === 'asc' ? 1 : -1;
    arr.sort((a, b) => {
      if (sortKey === 'name' || sortKey === 'dtype') return a[sortKey].localeCompare(b[sortKey]) * dir;
      const av = sortKey === 'missing' ? a.missing : (a.unique ?? -1);
      const bv = sortKey === 'missing' ? b.missing : (b.unique ?? -1);
      return (av - bv) * dir;
    });
    return arr;
  }, [columns, sortKey, sortDir]);

  const toggle = (key: SortKey) => {
    if (key === sortKey) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    else { setSortKey(key); setSortDir(key === 'name' || key === 'dtype' ? 'asc' : 'desc'); }
  };

  const headers: { key: SortKey; label: string; align?: string }[] = [
    { key: 'name', label: 'Column' },
    { key: 'dtype', label: 'Type' },
    { key: 'missing', label: 'Missing' },
    { key: 'unique', label: 'Unique values', align: 'text-right' },
  ];

  return (
    <div className="mt-2 overflow-x-auto rounded-xl border border-zinc-800">
      <table className="table">
        <thead>
          <tr>
            {headers.map((h) => (
              <th key={h.key} className={h.align}>
                <button
                  type="button"
                  onClick={() => toggle(h.key)}
                  className="inline-flex items-center gap-1 font-semibold hover:text-zinc-100"
                  aria-label={`Sort by ${h.label}`}
                >
                  {h.label}
                  {sortKey === h.key ? (
                    sortDir === 'asc' ? <ArrowUp className="h-3.5 w-3.5" aria-hidden /> : <ArrowDown className="h-3.5 w-3.5" aria-hidden />
                  ) : (
                    <ArrowUpDown className="h-3.5 w-3.5 opacity-50" aria-hidden />
                  )}
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((c) => {
            const hasMissing = c.missing > 0;
            return (
              <tr key={c.name}>
                <td className="font-medium">{c.name}</td>
                <td><Badge tone="neutral">{c.dtype}</Badge></td>
                <td>
                  <div className="flex min-w-40 items-center gap-2">
                    <span className={`tabular-nums ${hasMissing ? 'font-medium text-amber-300' : ''}`}>
                      {c.missing.toLocaleString()} ({c.missing_pct}%)
                    </span>
                    <span className="h-2 min-w-16 flex-1 overflow-hidden rounded-full bg-zinc-800/60" aria-hidden>
                      <span
                        className={`block h-full rounded-full ${hasMissing ? 'bg-amber-500' : 'bg-zinc-600'}`}
                        style={{ width: `${Math.max(c.missing_pct, hasMissing ? 2 : 0)}%` }}
                      />
                    </span>
                  </div>
                </td>
                <td className="text-right tabular-nums">{c.unique === undefined ? '—' : c.unique.toLocaleString()}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="px-3 py-2 text-xs text-zinc-500">{rows.toLocaleString()} rows · click a column header to sort.</p>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Categorical distribution: one horizontal bar per value.             */
/* High-cardinality rule: the backend returns the top 10 values only. */
/* If a column has more than 10 distinct values we show those top 10   */
/* bars plus an honest summary line — never the full list. Columns     */
/* with > 50 distinct values are tagged ID-like (they are dropped at   */
/* preprocessing, same threshold as the one-hot guard).                */
/* ------------------------------------------------------------------ */
const DIST_TONES: Tone[] = ['cyan', 'sky', 'teal', 'violet', 'emerald', 'amber', 'blue'];
const TOP_N = 10;
const ID_LIKE_THRESHOLD = 50;

export function CategoricalDistribution({
  distribution,
  columns,
  rows,
}: {
  distribution: Record<string, Record<string, number>>;
  columns: ProfileColumn[];
  rows: number;
}) {
  const uniqueByColumn = useMemo(() => {
    const m = new Map<string, number>();
    for (const c of columns) if (c.unique !== undefined) m.set(c.name, c.unique);
    return m;
  }, [columns]);

  const entries = Object.entries(distribution);
  if (entries.length === 0) return null;

  return (
    <div className="mt-3 grid gap-3 lg:grid-cols-2">
      {entries.map(([col, dist], idx) => {
        const tone = DIST_TONES[idx % DIST_TONES.length];
        const sorted = Object.entries(dist).sort((a, b) => b[1] - a[1]);
        const maxCount = sorted[0]?.[1] ?? 0;
        const unique = uniqueByColumn.get(col);
        const truncated = unique !== undefined && unique > TOP_N;
        const idLike = unique !== undefined && unique > ID_LIKE_THRESHOLD;
        return (
          <div key={col} className={`tone-${tone} rounded-xl border border-zinc-800 p-4`}>
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold">{col}</span>
              {unique !== undefined && (
                <span className="text-xs text-zinc-400">{unique.toLocaleString()} unique value{unique === 1 ? '' : 's'}</span>
              )}
              {idLike && <Badge tone="warning">ID-like column</Badge>}
            </div>
            <div className="mt-3 space-y-2">
              {sorted.map(([value, count]) => (
                <div key={value} className="flex items-center gap-2 text-sm">
                  <span className="w-40 shrink-0 truncate text-zinc-300" title={value}>{value}</span>
                  <span className="h-2.5 min-w-0 flex-1 overflow-hidden rounded-full bg-zinc-800/60" aria-hidden>
                    <span className="block h-full rounded-full" style={{ width: `${maxCount ? (count / maxCount) * 100 : 0}%`, background: 'var(--tone)' }} />
                  </span>
                  <span className="w-24 shrink-0 text-right tabular-nums text-zinc-400">
                    {count.toLocaleString()} · {rows ? ((count / rows) * 100).toFixed(1) : '0.0'}%
                  </span>
                </div>
              ))}
            </div>
            {truncated && (
              <p className="mt-3 text-xs text-zinc-400">
                {unique!.toLocaleString()} unique values — showing the top {TOP_N} most common
                {idLike ? '. ID-like columns are dropped at preprocessing (too many distinct values to one-hot encode).' : '.'}
              </p>
            )}
          </div>
        );
      })}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Correlation (numeric): colour-coded grid. Positive = emerald tint,  */
/* negative = rose tint, near zero = muted. Diagonal is 1.00.          */
/* ------------------------------------------------------------------ */
function corrBg(v: number | null): string {
  if (v === null || v === undefined) return 'transparent';
  if (Math.abs(v - 1) < 1e-9) return 'rgb(113 113 122 / 0.25)';
  const a = Math.min(Math.abs(v) * 0.55, 0.55);
  return v > 0 ? `rgb(16 185 129 / ${a})` : `rgb(225 29 72 / ${a})`;
}

export function CorrelationHeatmap({ correlation }: { correlation: Record<string, Record<string, number | null>> }) {
  const cols = Object.keys(correlation);
  if (cols.length < 2) {
    return <p className="mt-2 text-sm text-zinc-400">Not enough numeric columns for a correlation matrix.</p>;
  }
  return (
    <div>
      <div className="mt-2 overflow-x-auto rounded-xl border border-zinc-800">
        <table className="table">
          <thead>
            <tr>
              <th>Column</th>
              {cols.map((c) => <th key={c} className="text-center">{c}</th>)}
            </tr>
          </thead>
          <tbody>
            {cols.map((row) => (
              <tr key={row}>
                <td className="font-medium">{row}</td>
                {cols.map((col) => {
                  const v = correlation[row]?.[col];
                  return (
                    <td key={col} className="text-center tabular-nums" style={{ background: corrBg(v) }}>
                      {v === null || v === undefined ? '—' : <span className={Math.abs(v) > 0.5 && Math.abs(v - 1) > 1e-9 ? 'font-semibold' : ''}>{v.toFixed(2)}</span>}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-zinc-400">
        <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm" style={{ background: 'rgb(225 29 72 / 0.55)' }} aria-hidden /> Strong negative (−1)</span>
        <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm" style={{ background: 'rgb(113 113 122 / 0.15)' }} aria-hidden /> Near zero (no link)</span>
        <span><span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm" style={{ background: 'rgb(16 185 129 / 0.55)' }} aria-hidden /> Strong positive (+1)</span>
      </p>
    </div>
  );
}

/* Small helper: render a {label: count} map as plain text, not JSON. */
export function formatCounts(counts: Record<string, number> | null | undefined): string {
  if (!counts) return '—';
  return Object.entries(counts).map(([k, v]) => `${k}: ${Number(v).toLocaleString()}`).join(', ');
}

/* ------------------------------------------------------------------ */
/* Preprocessing result — features, grouped by source column.          */
/* The backend names features after their transformer: num__<col>,      */
/* cat__<col>_<value> (one-hot) or cat__<col> (ordinal), and             */
/* tfidf_<col>__<token>. Grouping uses the summary's own column lists,  */
/* so it is exact even when column names contain underscores.           */
/* ------------------------------------------------------------------ */
export type FeatureGroupsInput = {
  featureNames: string[];
  numericColumns?: string[];
  categoricalColumns?: string[];
  textColumns?: string[];
};

export type FeatureGroup =
  | { kind: 'numeric'; column: string; values: string[] }
  | { kind: 'onehot'; column: string; values: string[] }
  | { kind: 'tfidf'; column: string; terms: number }
  | { kind: 'other'; column: string; values: string[] };

export function groupFeatures(input: FeatureGroupsInput): FeatureGroup[] {
  const { featureNames, numericColumns = [], categoricalColumns = [], textColumns = [] } = input;
  const groups: FeatureGroup[] = [];
  const numericValues: string[] = [];
  const catMap = new Map<string, string[]>();
  const tfidfMap = new Map<string, number>();
  const otherValues: string[] = [];

  const catByLength = [...categoricalColumns].sort((a, b) => b.length - a.length);
  const textByLength = [...textColumns].sort((a, b) => b.length - a.length);

  for (const f of featureNames) {
    if (f.startsWith('num__')) {
      numericValues.push(f.slice(5));
      continue;
    }
    if (f.startsWith('cat__')) {
      const rest = f.slice(5);
      let matched: string | null = null;
      for (const col of catByLength) {
        if (rest === col || rest.startsWith(`${col}_`)) { matched = col; break; }
      }
      if (matched) {
        const value = rest === matched ? null : rest.slice(matched.length + 1);
        const arr = catMap.get(matched) ?? [];
        if (value !== null) arr.push(value);
        catMap.set(matched, arr);
      } else {
        // Fallback: split on the first underscore.
        const i = rest.indexOf('_');
        const col = i === -1 ? rest : rest.slice(0, i);
        const arr = catMap.get(col) ?? [];
        if (i !== -1) arr.push(rest.slice(i + 1));
        catMap.set(col, arr);
      }
      continue;
    }
    if (f.startsWith('tfidf_')) {
      let matched: string | null = null;
      for (const col of textByLength) {
        if (f.startsWith(`tfidf_${col.replaceAll('__', '_')}__`)) { matched = col; break; }
      }
      tfidfMap.set(matched ?? 'TF-IDF vocabulary', (tfidfMap.get(matched ?? 'TF-IDF vocabulary') ?? 0) + 1);
      continue;
    }
    otherValues.push(f);
  }

  if (numericValues.length > 0) groups.push({ kind: 'numeric', column: 'Numeric', values: numericValues });
  const catOrder = categoricalColumns.length > 0 ? categoricalColumns : [...catMap.keys()];
  for (const col of catOrder) {
    if (catMap.has(col)) groups.push({ kind: 'onehot', column: col, values: catMap.get(col)! });
  }
  for (const col of catMap.keys()) {
    if (!catOrder.includes(col)) groups.push({ kind: 'onehot', column: col, values: catMap.get(col)! });
  }
  for (const [col, n] of tfidfMap) groups.push({ kind: 'tfidf', column: col, terms: n });
  if (otherValues.length > 0) groups.push({ kind: 'other', column: 'Other', values: otherValues });
  return groups;
}

function Chip({ children, tone }: { children: React.ReactNode; tone: Tone }) {
  return (
    <span
      className={`tone-${tone} inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium`}
      style={{ background: 'var(--tone-bg)', color: 'var(--tone-text)' }}
    >
      {children}
    </span>
  );
}

export function FeatureGroups({ summary }: { summary: FeatureGroupsInput }) {
  const groups = useMemo(() => groupFeatures(summary), [summary]);
  const total = summary.featureNames.length;
  const nNumeric = groups.filter((g) => g.kind === 'numeric').reduce((s, g) => s + g.values.length, 0);
  const nOnehot = groups.filter((g) => g.kind === 'onehot').reduce((s, g) => s + g.values.length, 0);
  const nTfidf = groups.filter((g) => g.kind === 'tfidf').reduce((s, g) => s + (g as { terms: number }).terms, 0);
  const nOther = groups.filter((g) => g.kind === 'other').reduce((s, g) => s + g.values.length, 0);
  // Source columns: each numeric feature is its own column; each one-hot /
  // TF-IDF group is one source column (the numeric group is one group
  // holding several columns, so groups.length would undercount).
  const nSourceColumns =
    nNumeric +
    groups.filter((g) => g.kind === 'onehot' || g.kind === 'tfidf').length +
    (nOther > 0 ? 1 : 0);

  return (
    <div>
      <p className="text-sm text-zinc-300">
        <span className="font-semibold text-zinc-100">{total.toLocaleString()} features</span>
        {' · '}
        {nNumeric > 0 && <>{nNumeric} numeric · </>}
        {nOnehot > 0 && <>{nOnehot} one-hot · </>}
        {nTfidf > 0 && <>{nTfidf.toLocaleString()} TF-IDF terms · </>}
        {nOther > 0 && <>{nOther} other · </>}
        from {nSourceColumns} source {nSourceColumns === 1 ? 'column' : 'columns'}
      </p>
      <div className="mt-3 space-y-3">
        {groups.map((g) => {
          if (g.kind === 'numeric') {
            return (
              <div key="numeric">
                <p className="text-xs font-semibold uppercase tracking-wide text-zinc-400">Numeric — {g.values.length} {g.values.length === 1 ? 'column' : 'columns'}</p>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {g.values.map((v) => <Chip key={v} tone="sky">{v}</Chip>)}
                </div>
              </div>
            );
          }
          if (g.kind === 'onehot') {
            return (
              <div key={`cat-${g.column}`}>
                <p className="text-xs font-semibold uppercase tracking-wide text-zinc-400">
                  {g.column} — {g.values.length} {g.values.length === 1 ? 'category' : 'categories'} (one-hot)
                </p>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {g.values.map((v) => <Chip key={v} tone="teal">{v}</Chip>)}
                </div>
              </div>
            );
          }
          if (g.kind === 'tfidf') {
            return (
              <div key={`tfidf-${g.column}`}>
                <p className="text-xs font-semibold uppercase tracking-wide text-zinc-400">{g.column} — TF-IDF</p>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  <Chip tone="violet">{g.terms.toLocaleString()} terms in vocabulary</Chip>
                </div>
              </div>
            );
          }
          return (
            <div key="other">
              <p className="text-xs font-semibold uppercase tracking-wide text-zinc-400">Other — {g.values.length} features</p>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {g.values.map((v) => <Chip key={v} tone="neutral">{v}</Chip>)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Class balance — one clean before/after visual instead of two        */
/* redundant text lines. Train only, after the split; test untouched.  */
/* ------------------------------------------------------------------ */
export function BalanceVisual({
  balance,
  before,
  after,
  test,
}: {
  balance: string;
  before: Record<string, number>;
  after: Record<string, number>;
  test: Record<string, number>;
}) {
  const classes = [...new Set([...Object.keys(before), ...Object.keys(after), ...Object.keys(test)])];
  const sum = (m: Record<string, number>) => Object.values(m).reduce((s, v) => s + (Number(v) || 0), 0);
  const beforeTotal = sum(before);
  const afterTotal = sum(after);
  const delta = afterTotal - beforeTotal;

  const sections: { title: string; counts: Record<string, number>; tone: Tone; note?: string }[] = [
    { title: 'Train — before balancing', counts: before, tone: 'amber' },
    { title: 'Train — after balancing', counts: after, tone: 'emerald' },
    { title: 'Test — untouched', counts: test, tone: 'sky' },
  ];

  return (
    <div className="rounded-xl border border-zinc-800 p-4">
      <p className="font-semibold">
        Class balance ({balance}) <span className="font-normal text-zinc-400">— train only, after the split. The test set is never touched.</span>
      </p>
      {delta !== 0 && (
        <p className="mt-1 text-sm text-zinc-400">
          Train rows: {beforeTotal.toLocaleString()} → {afterTotal.toLocaleString()} ({delta > 0 ? `+${delta.toLocaleString()} duplicated rows` : `${Math.abs(delta).toLocaleString()} rows removed`})
        </p>
      )}
      <div className="mt-3 grid gap-4 md:grid-cols-3">
        {sections.map((s) => {
          const max = Math.max(1, ...Object.values(s.counts).map((v) => Number(v) || 0));
          return (
            <div key={s.title} className={`tone-${s.tone}`}>
              <p className="text-xs font-semibold uppercase tracking-wide text-zinc-400">{s.title}</p>
              <div className="mt-2 space-y-2">
                {classes.map((c) => {
                  const n = Number(s.counts[c]) || 0;
                  return (
                    <div key={c} className="flex items-center gap-2 text-sm">
                      <span className="w-20 shrink-0 truncate text-zinc-300" title={c}>{c}</span>
                      <span className="h-2.5 min-w-0 flex-1 overflow-hidden rounded-full bg-zinc-800/60" aria-hidden>
                        <span className="block h-full rounded-full" style={{ width: `${(n / max) * 100}%`, background: 'var(--tone)' }} />
                      </span>
                      <span className="w-16 shrink-0 text-right tabular-nums text-zinc-400">{n.toLocaleString()}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* Small helper: render a {column: count} map as plain text, not JSON. */
export function DuplicateValuesText({ values }: { values: Record<string, number> }) {
  const entries = Object.entries(values);
  if (entries.length === 0) return null;
  return (
    <span>
      {entries.map(([col, n]) => (
        <span key={col} className="mr-3 inline-flex items-center gap-1">
          <Hash className="h-3.5 w-3.5 opacity-60" aria-hidden />
          {col}: {n.toLocaleString()} duplicate value{n === 1 ? '' : 's'}
        </span>
      ))}
    </span>
  );
}
