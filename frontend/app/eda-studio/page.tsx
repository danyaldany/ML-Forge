'use client';
import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { BarChart3 } from 'lucide-react';
import { apiBase } from '@/lib/store';
import { Alert, Badge, EmptyState, Metric, MotionCard, Page, PageHeader, ProgressBar, SectionTitle, Skeleton } from '@/components/ui';
import { BalanceVisual, CategoricalDistribution, CorrelationHeatmap, DuplicateValuesText, FeatureGroups, ProfileColumnsTable } from '@/components/profile';

export default function EdaStudio() {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [profile, setProfile] = useState<any>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [target, setTarget] = useState('churned');
  const [textHandling, setTextHandling] = useState('tfidf');
  const [tfidfMaxFeatures, setTfidfMaxFeatures] = useState(1000);
  const [maxOnehotCategories, setMaxOnehotCategories] = useState(50);
  const [balance, setBalance] = useState('none');
  const [prep, setPrep] = useState<any>(null);
  const [prepMsg, setPrepMsg] = useState('');
  const [prepping, setPrepping] = useState(false);
  const base = apiBase();
  useEffect(() => {
    fetch(`${base}/api/v1/datasets`).then((r) => r.ok ? r.json() : []).then(setDatasets).catch(() => {}).finally(() => setLoading(false));
  }, [base]);
  return (
    <Page>
      <PageHeader
        title="EDA Studio"
        subtitle="First upload a CSV from the Datasets page, then view its profile here. All numbers come from real pandas computation."
      />
      <MotionCard>
        <SectionTitle>Choose a dataset</SectionTitle>
        {loading ? (
          <div className="mt-3"><Skeleton lines={2} /></div>
        ) : datasets.length === 0 ? (
          <div className="mt-3">
            <EmptyState icon={<BarChart3 className="h-6 w-6" aria-hidden />} tone="cyan" title="No datasets yet" hint="First upload a CSV from the Datasets page — then view its profile here." />
          </div>
        ) : (
          <div className="mt-3 flex flex-wrap gap-2">
            {datasets.map((d) => (
              <motion.button
                key={d.id}
                type="button"
                whileHover={{ scale: 1.03 }}
                whileTap={{ scale: 0.97 }}
                onClick={async () => { const r = await fetch(`${base}/api/v1/datasets/${d.id}/profile`); if (r.ok) { setProfile(await r.json()); setSelectedId(d.id); } }}
                className={`btn-ghost ${selectedId === d.id ? '!border-blue-500 !bg-blue-600 !text-white' : ''}`}
              >
                {d.name}
              </motion.button>
            ))}
          </div>
        )}
      </MotionCard>
      {profile && (
        <MotionCard>
          <div className="flex flex-wrap items-center gap-2">
            <SectionTitle>Profile — {profile.shape.rows.toLocaleString()} rows × {profile.shape.columns} columns</SectionTitle>
            <Badge tone="success">{profile.shape.rows.toLocaleString()} rows</Badge>
            <Badge tone="info">{profile.shape.columns} columns</Badge>
            <a className="btn-ghost ml-auto inline-block" href={`${base}/api/v1/datasets/${selectedId}/report.pdf`} target="_blank" rel="noreferrer">Download PDF report</a>
          </div>
          <div className="mt-4 flex flex-wrap gap-3">
            <Metric label="Duplicate rows" value={String(profile.duplicate_rows)} />
            <Metric label="Missing values" value={String(profile.columns.reduce((s: number, c: any) => s + (c.missing || 0), 0))} />
          </div>

          <h3 className="mt-5 font-semibold">Columns</h3>
          <ProfileColumnsTable columns={profile.columns} rows={profile.shape.rows} />

          <h3 className="mt-5 font-semibold">Numeric summary</h3>
          <div className="mt-2 overflow-x-auto rounded-xl border border-zinc-800">
            <table className="table">
              <thead><tr><th>Column</th><th>Mean</th><th>Median</th><th>Min</th><th>Max</th><th>IQR outliers</th></tr></thead>
              <tbody>
                {Object.entries(profile.numeric_summary).map(([k, v]: any) => (
                  <tr key={k}>
                    <td className="font-medium">{k}</td>
                    <td className="tabular-nums">{v.mean?.toFixed?.(2) ?? v.mean}</td>
                    <td className="tabular-nums">{v.median}</td>
                    <td className="tabular-nums">{v.min}</td>
                    <td className="tabular-nums">{v.max}</td>
                    <td className="tabular-nums">{profile.outliers_iqr?.[k] ?? 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h3 className="mt-5 font-semibold">Categorical distribution</h3>
          <CategoricalDistribution distribution={profile.categorical_distribution} columns={profile.columns} rows={profile.shape.rows} />

          <h3 className="mt-5 font-semibold">Correlation (numeric)</h3>
          <CorrelationHeatmap correlation={profile.correlation} />

          <div className="mt-4 space-y-3">
            {profile.duplicate_text_values && Object.keys(profile.duplicate_text_values).length > 0 && (
              <Alert tone="amber" title="Duplicate values in text columns">
                <DuplicateValuesText values={profile.duplicate_text_values} />
              </Alert>
            )}
            {profile.text_columns && profile.text_columns.length > 0 && (
              <Alert tone="info" title="Free-text columns detected (TF-IDF candidates)">
                {profile.text_columns.join(', ')} — preprocessing will apply TF-IDF to these, not one-hot encoding.
              </Alert>
            )}
            {profile.converted_to_numeric && profile.converted_to_numeric.length > 0 && (
              <Alert tone="emerald" title="Text columns that look like numbers">
                These will be treated as numbers: {profile.converted_to_numeric.map((e: any) => `${e.column} (${Math.round(e.parse_rate * 100)}% parseable)`).join(', ')}
              </Alert>
            )}
            {profile.high_cardinality_columns && profile.high_cardinality_columns.length > 0 && (
              <Alert tone="amber" title="High-cardinality columns — these will be DROPPED in preprocessing">
                One-hot encoding them would create thousands of features: {profile.high_cardinality_columns.map((e: any) => `${e.column} (${e.distinct_values} distinct)`).join(', ')}
              </Alert>
            )}
          </div>

          {selectedId && <a className="btn-ghost mt-4 inline-block" href={`${base}/api/v1/datasets/${selectedId}/eda-report`} target="_blank" rel="noreferrer">Download EDA report (Markdown)</a>}

          {selectedId && profile && (
            <div className="mt-5 rounded-2xl border border-zinc-800 bg-zinc-950/40 p-4 md:p-5">
              <h3 className="text-base font-semibold tracking-tight">Preprocessing — leakage-free: split first, fit on train only</h3>
              <p className="mt-1 text-sm text-zinc-400">Choose the target column, then click Run. The train/test split happens first, so no test data leaks into training.</p>
              <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                <div className="field">
                  <label className="label" htmlFor="eda-target">Target</label>
                  <select id="eda-target" value={target} onChange={(e) => setTarget(e.target.value)} className="input">
                    {profile.columns.map((c: any) => <option key={c.name} value={c.name}>{c.name}</option>)}
                  </select>
                  <p className="helper">The column to predict (e.g. churned / Churn).</p>
                </div>
                <div className="field">
                  <label className="label" htmlFor="eda-text">Text handling</label>
                  <select id="eda-text" value={textHandling} onChange={(e) => setTextHandling(e.target.value)} className="input">
                    <option value="tfidf">TF-IDF (for text columns)</option>
                    <option value="onehot">One-hot (legacy method)</option>
                    <option value="drop">Drop text columns</option>
                  </select>
                  <p className="helper">How long-text columns are handled.</p>
                </div>
                {textHandling === 'tfidf' && (
                  <div className="field">
                    <label className="label" htmlFor="eda-tfidf">TF-IDF max features</label>
                    <input id="eda-tfidf" type="number" min={10} max={10000} value={tfidfMaxFeatures} onChange={(e) => setTfidfMaxFeatures(Number(e.target.value) || 1000)} className="input" />
                    <p className="helper">Maximum TF-IDF vocabulary size (10–10000).</p>
                  </div>
                )}
                <div className="field">
                  <label className="label" htmlFor="eda-maxonehot">Max one-hot categories</label>
                  <input id="eda-maxonehot" type="number" min={2} max={10000} value={maxOnehotCategories} onChange={(e) => setMaxOnehotCategories(Number(e.target.value) || 50)} className="input" />
                  <p className="helper">Columns with more distinct values than this are dropped (e.g. customerID).</p>
                </div>
                <div className="field">
                  <label className="label" htmlFor="eda-balance">Class balance (train only, after the split)</label>
                  <select id="eda-balance" value={balance} onChange={(e) => setBalance(e.target.value)} className="input">
                    <option value="none">None (as is)</option>
                    <option value="undersample">Undersample (shrink the majority class)</option>
                    <option value="oversample">Oversample (grow the minority class)</option>
                    <option value="smote">SMOTE (synthesise new minority rows)</option>
                  </select>
                  <p className="helper">The test set is never touched — balancing applies to train only.</p>
                </div>
              </div>
              <div className="mt-5 flex flex-wrap items-center gap-3">
                <button className="btn" disabled={prepping} onClick={async () => {
                  setPrepping(true);
                  setPrepMsg('Preprocessing is running…');
                  try {
                    const r = await fetch(`${base}/api/v1/datasets/${selectedId}/preprocess`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ target_column: target, task: 'classification', test_size: 0.2, random_state: 42, stratify: true, drop_duplicates: true, outlier_handling: 'none', numeric_impute: 'median', numeric_scaling: 'standard', categorical_encoding: 'onehot', text_handling: textHandling, tfidf_max_features: tfidfMaxFeatures, max_onehot_categories: maxOnehotCategories, balance, feature_selection: 'none' }) });
                    if (!r.ok) { setPrepMsg(`Failed: ${await r.text()}`); return; }
                    const data = await r.json(); setPrep(data.summary); setPrepMsg('Done — train/test splits and pipeline saved.');
                  } finally { setPrepping(false); }
                }}>
                  {prepping && <span className="spinner" aria-hidden />}
                  {prepping ? 'Preprocessing is running…' : 'Run preprocessing'}
                </button>
                <span className="text-sm text-zinc-400">{!prepping && prepMsg}</span>
              </div>
              {prepping && (
                <div className="mt-4">
                  <ProgressBar label="Preprocessing is running…" />
                </div>
              )}
              {prep && (
                <div className="mt-5 space-y-3 text-sm">
                  <div className="flex flex-wrap gap-3">
                    <Metric label="Train rows" value={String(prep.train_rows)} />
                    <Metric label="Test rows" value={String(prep.test_rows)} />
                    <Metric label="Features" value={String(prep.n_features)} />
                    <Metric label="Duplicates dropped" value={String(prep.duplicates_dropped)} />
                  </div>
                  <FeatureGroups summary={{ featureNames: prep.feature_names, numericColumns: prep.numeric_columns, categoricalColumns: prep.categorical_columns, textColumns: prep.text_columns }} />
                  <p className="flex flex-wrap items-center gap-2">
                    <Badge tone={prep.stratified ? 'success' : 'neutral'}>{prep.stratified ? 'Stratified split' : 'Not stratified'}</Badge>
                    <span className="text-sm text-zinc-400">{prep.stratified ? 'The split preserves the target class proportions.' : 'The split does not preserve class proportions.'}</span>
                  </p>
                  {prep.text_columns?.length > 0 && (
                    <p className="text-sky-300">Text columns: {prep.text_columns.join(', ')} · Handling: {prep.text_handling}{prep.text_handling === 'tfidf' ? ` · TF-IDF features (vocabulary): ${prep.tfidf_features}` : ''}</p>
                  )}
                  {prep.dropped_text_columns?.length > 0 && (
                    <p className="text-zinc-400">Dropped text columns: {prep.dropped_text_columns.join(', ')}</p>
                  )}
                  {prep.converted_to_numeric?.length > 0 && (
                    <p className="text-emerald-300">Text columns converted to numbers: {prep.converted_to_numeric.map((e: any) => `${e.column} (${Math.round(e.parse_rate * 100)}% parseable)`).join(', ')}</p>
                  )}
                  {prep.dropped_high_cardinality_columns?.length > 0 && (
                    <Alert tone="amber" title={`High-cardinality columns dropped — one-hot encoding them would create ${prep.dropped_high_cardinality_columns.reduce((s: number, e: any) => s + (e.distinct_values || 0), 0)} features:`}>
                      {prep.dropped_high_cardinality_columns.map((e: any) => (
                        <p key={e.column}>`{e.column}` — {e.distinct_values} distinct values (limit: {prep.max_onehot_categories})</p>
                      ))}
                      <p className="mt-1 text-xs opacity-80">These columns are not in the features — if one of them matters, raise Max one-hot categories and preprocess again.</p>
                    </Alert>
                  )}
                  {prep.balance && prep.balance !== 'none' && (
                    <BalanceVisual balance={prep.balance} before={prep.train_class_counts_before} after={prep.train_class_counts_after} test={prep.test_class_counts} />
                  )}
                  {prep.dedup_ignored_columns?.length > 0 && (
                    <p className="text-zinc-400">Dedup ignored these (index-like columns): {prep.dedup_ignored_columns.join(', ')}</p>
                  )}
                  {prep.duplicate_text_values && Object.keys(prep.duplicate_text_values).length > 0 && (
                    <p className="text-amber-300">Duplicate values in text columns: <DuplicateValuesText values={prep.duplicate_text_values} /></p>
                  )}
                  {prep.leakage_flags?.length > 0 && (
                    <Alert tone="red" title="Leakage warning — check before training, these columns were NOT removed:">
                      {prep.leakage_flags.map((f: any) => (
                        <p key={f.column}>`{f.column}` — {f.reason} (score {f.score})</p>
                      ))}
                      <p className="mt-1 text-xs opacity-80">If this column is a copy of the target, remove it from the dataset and preprocess again — otherwise the model will show a fake perfect score.</p>
                    </Alert>
                  )}
                </div>
              )}
            </div>
          )}
        </MotionCard>
      )}
    </Page>
  );
}
