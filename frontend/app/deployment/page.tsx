'use client';
import { useEffect, useState } from 'react';
import { Download, Rocket } from 'lucide-react';
import { apiBase } from '@/lib/store';
import { EmptyState, MotionCard, Page, PageHeader, ProgressBar, SectionTitle, Skeleton } from '@/components/ui';

export default function Deployment() {
  const [models, setModels] = useState<any[]>([]);
  const [artId, setArtId] = useState('');
  const [info, setInfo] = useState<any>(null);
  const [msg, setMsg] = useState('');
  const [loading, setLoading] = useState(true);
  const [generating, setGenerating] = useState(false);
  const base = apiBase();

  useEffect(() => {
    fetch(`${base}/api/v1/registry/models`).then((r) => r.ok ? r.json() : []).then((d) => { setModels(d); if (d[0]) setArtId(d[0].id); }).catch(() => {}).finally(() => setLoading(false));
  }, [base]);

  const generate = async () => {
    if (!artId) return;
    setGenerating(true);
    setMsg('Generating package…');
    try {
      const r = await fetch(`${base}/api/v1/deployment/package/${artId}`, { method: 'POST' });
      if (!r.ok) { setMsg(`Failed: ${await r.text()}`); return; }
      setInfo(await r.json());
      setMsg('Package is ready — download it below.');
    } finally { setGenerating(false); }
  };

  return (
    <Page>
      <PageHeader
        title="Deployment"
        subtitle="Generate a standalone FastAPI prediction package from a registered model — app.py, model, preprocessing pipeline, requirements.txt, Dockerfile, README. This only builds the package; nothing is ever deployed externally without your approval."
      />
      <MotionCard>
        {loading ? (
          <Skeleton lines={2} />
        ) : models.length === 0 ? (
          <EmptyState icon={<Rocket className="h-6 w-6" aria-hidden />} tone="emerald" title="No registered models yet" hint="Train models in AutoML Lab first — a trained model appears in the registry, then you can build its deployment package here." />
        ) : (
          <div className="flex flex-wrap items-end gap-3">
            <div className="field min-w-64 flex-1">
              <label className="label" htmlFor="deploy-model">Registered model</label>
              <select id="deploy-model" value={artId} onChange={(e) => setArtId(e.target.value)} className="input">
                {models.map((m) => <option key={m.id} value={m.id}>{m.name} {m.version} — {m.stage}</option>)}
              </select>
            </div>
            <button onClick={generate} className="btn" disabled={generating}>
              {generating && <span className="spinner" aria-hidden />}
              Generate package
            </button>
            <span className="text-sm text-zinc-400">{!generating && msg}</span>
          </div>
        )}
        {generating && (
          <div className="mt-4">
            <ProgressBar label="Generating package…" />
          </div>
        )}
      </MotionCard>
      {info && (
        <MotionCard>
          <SectionTitle>{info.model} {info.version} — package ready</SectionTitle>
          <p className="mt-2 text-sm text-zinc-300">Files: {info.files.join(', ')}</p>
          <p className="mt-1 text-sm text-zinc-300">Features: {info.features.join(', ')}</p>
          <a className="btn mt-4 inline-block" href={`${base}${info.download_url}`}><Download className="h-4 w-4" aria-hidden /> Download .zip</a>
          <p className="mt-3 text-xs leading-relaxed text-zinc-500">Unzip, then <code>pip install -r requirements.txt</code> and <code>uvicorn app:app --port 8000</code> — or <code>docker build</code>. The README includes an example curl.</p>
        </MotionCard>
      )}
    </Page>
  );
}
