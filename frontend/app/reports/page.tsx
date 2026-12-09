'use client';
import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { FileText } from 'lucide-react';
import { apiBase } from '@/lib/store';
import { EmptyState, MotionCard, Page, PageHeader, SectionTitle, Skeleton } from '@/components/ui';

// Reports — wired to the real backend EDA report endpoint:
// GET /api/v1/datasets/{id}/eda-report returns the Markdown report built by
// the real pandas profiler (no fake/demo content).
export default function Reports() {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedName, setSelectedName] = useState('');
  const [report, setReport] = useState<string | null>(null);
  const [msg, setMsg] = useState('');
  const [loading, setLoading] = useState(true);
  const [loadingReport, setLoadingReport] = useState(false);
  const base = apiBase();

  useEffect(() => {
    fetch(`${base}/api/v1/datasets`).then((r) => r.ok ? r.json() : []).then(setDatasets).catch(() => {}).finally(() => setLoading(false));
  }, [base]);

  const loadReport = async (id: string, name: string) => {
    setSelectedId(id);
    setSelectedName(name);
    setReport(null);
    setLoadingReport(true);
    setMsg('Loading report…');
    try {
      const r = await fetch(`${base}/api/v1/datasets/${id}/eda-report`);
      if (!r.ok) { setMsg(`Report not found: ${r.status} — first upload a dataset from the Datasets page and let its profile build.`); return; }
      setReport(await r.text());
      setMsg('');
    } finally { setLoadingReport(false); }
  };

  return (
    <Page>
      <PageHeader
        title="Reports"
        subtitle="Choose a dataset — its EDA report (Markdown) is built by the real pandas profiler. You can download it too."
      />
      <MotionCard>
        {loading ? (
          <Skeleton lines={2} />
        ) : datasets.length === 0 ? (
          <EmptyState icon={<FileText className="h-6 w-6" aria-hidden />} tone="sky" title="No datasets yet" hint="First upload a CSV from the Datasets page — then view and download its EDA report here." />
        ) : (
          <div className="flex flex-wrap gap-2">
            {datasets.map((d) => (
              <motion.button
                key={d.id}
                type="button"
                whileHover={{ scale: 1.03 }}
                whileTap={{ scale: 0.97 }}
                onClick={() => loadReport(d.id, d.name)}
                className={`btn-ghost ${selectedId === d.id ? '!border-blue-500 !bg-blue-600 !text-white' : ''}`}
              >
                {d.name}
              </motion.button>
            ))}
          </div>
        )}
        {msg && <p className="mt-3 text-sm text-zinc-400">{msg}</p>}
      </MotionCard>
      {selectedId && report !== null && (
        <MotionCard>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <SectionTitle>EDA Report — {selectedName}</SectionTitle>
            <div className="flex flex-wrap gap-2">
              <a className="btn inline-block" href={`${base}/api/v1/datasets/${selectedId}/report.pdf`} target="_blank" rel="noreferrer">Download PDF</a>
              <a className="btn-ghost inline-block" href={`${base}/api/v1/datasets/${selectedId}/eda-report`} target="_blank" rel="noreferrer">Download (.md)</a>
            </div>
          </div>
          <pre className="mt-3 max-h-[32rem] overflow-auto whitespace-pre-wrap rounded-xl border border-zinc-800 bg-zinc-950 p-4 text-xs leading-relaxed text-zinc-200">{report}</pre>
        </MotionCard>
      )}
      {loadingReport && (
        <MotionCard><Skeleton lines={5} /></MotionCard>
      )}
    </Page>
  );
}
