'use client';
import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Check, Sparkles } from 'lucide-react';
import { apiBase } from '@/lib/store';
import { Alert, EmptyState, MotionCard, Page, PageHeader, Skeleton } from '@/components/ui';

type Msg = { role: 'user' | 'assistant'; content: string };

export default function AIWorkspace() {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [dsId, setDsId] = useState('');
  const [target, setTarget] = useState('churned');
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [input, setInput] = useState('');
  const [convId, setConvId] = useState<string | null>(null);
  const [needsApproval, setNeedsApproval] = useState(false);
  const [pendingMsg, setPendingMsg] = useState('');
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [summary, setSummary] = useState<any>(null);
  const [explanation, setExplanation] = useState('');
  const [explainMsg, setExplainMsg] = useState('');
  const [explaining, setExplaining] = useState(false);
  const base = apiBase();

  useEffect(() => {
    fetch(`${base}/api/v1/datasets`).then((r) => r.ok ? r.json() : []).then((d) => { setDatasets(d); if (d[0]) setDsId(d[0].id); }).catch(() => {}).finally(() => setLoading(false));
  }, [base]);

  // Explain my data — real computed summary first, then Gemini narration
  // when a key is set. Without a key the backend says so clearly and the
  // computed summary is still shown (it needs no key).
  const explainData = async () => {
    if (!dsId) { setExplainMsg('First select a dataset above.'); return; }
    setExplaining(true);
    setExplanation('');
    setExplainMsg('');
    try {
      const r = await fetch(`${base}/api/v1/assistant/explain-data`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset_id: dsId, target_column: target || null }) });
      const data = await r.json();
      if (!r.ok) { setExplainMsg(data.detail || 'Could not build the summary.'); return; }
      setSummary(data.summary);
      if (data.explanation) setExplanation(data.explanation);
      if (data.message) setExplainMsg(data.message);
    } catch {
      setExplainMsg('Could not reach the backend — start it first: cd backend && uvicorn app.main:app --port 8000');
    } finally { setExplaining(false); }
  };

  const send = async (text: string, approved: boolean) => {
    if (!text.trim()) return;
    setMsgs((m) => [...m, { role: 'user', content: text + (approved ? ' (approved)' : '') }]);
    setBusy(true);
    try {
      const r = await fetch(`${base}/api/v1/assistant/chat`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message: text, dataset_id: dsId || null, target_column: target || null, approved, conversation_id: convId }) });
      if (!r.ok) { const errText = await r.text(); setMsgs((m) => [...m, { role: 'assistant', content: `Error: ${errText}` }]); return; }
      const data = await r.json();
      setConvId(data.conversation_id);
      setNeedsApproval(data.needs_approval);
      setPendingMsg(data.needs_approval ? text : '');
      setMsgs((m) => [...m, { role: 'assistant', content: `[${data.intent} · ${data.status}] ${data.reply}` }]);
    } catch {
      setMsgs((m) => [...m, { role: 'assistant', content: 'Could not reach the backend — start it first: cd backend && uvicorn app.main:app --port 8000' }]);
    } finally { setBusy(false); }
  };

  const quick = ["analyze my dataset", "preprocess, target churned", "train classification models, target churned", "evaluate", "explain"];

  return (
    <Page>
      <PageHeader
        title="AI Workspace"
        subtitle="LangGraph orchestrator + 7 agents, Gemini as primary (when a key is set). Without a key, rule-based routing + real backend tools still work — no fake replies. Training needs your approval first."
      />
      <MotionCard>
        <div className="grid gap-3 sm:grid-cols-2">
          <div className="field">
            <label className="label" htmlFor="ai-dataset">Dataset</label>
            <select id="ai-dataset" value={dsId} onChange={(e) => setDsId(e.target.value)} className="input" disabled={loading}>
              <option value="">— select a dataset —</option>
              {datasets.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
          </div>
          <div className="field">
            <label className="label" htmlFor="ai-target">Target column</label>
            <input id="ai-target" value={target} onChange={(e) => setTarget(e.target.value)} placeholder="target column (e.g. churned)" className="input" />
          </div>
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          {quick.map((q) => <button key={q} onClick={() => send(q, false)} className="btn-ghost text-xs">{q}</button>)}
        </div>
        {loading && <div className="mt-3"><Skeleton lines={1} /></div>}
      </MotionCard>
      <MotionCard>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-semibold">Explain my data</h3>
            <p className="text-sm text-zinc-400">Real numbers from your dataset (rows, missing values, target balance, leakage, latest training) plus a concrete next step. With a Gemini key set, the assistant explains it in words — without one, the computed summary still shows.</p>
          </div>
          <button className="btn" onClick={explainData} disabled={explaining || !dsId}>
            {explaining && <span className="spinner" aria-hidden />}
            Explain my data
          </button>
        </div>
        {explainMsg && (
          <Alert tone="amber">
            {explainMsg} {!explanation && <>Set the key in <a className="underline" href="/settings">Settings → Gemini API key</a>.</>}
          </Alert>
        )}
        {summary && (
          <div className="mt-3 space-y-3 text-sm leading-relaxed">
            <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-3 whitespace-pre-wrap text-zinc-200">{summary.summary_text}</div>
            {summary.next_step && (
              <p><b className="text-emerald-300">Next step:</b> <span className="text-zinc-200">{summary.next_step}</span></p>
            )}
            {explanation && (
              <div className="rounded-xl border border-violet-500/25 bg-violet-500/10 p-3 whitespace-pre-wrap text-zinc-100">{explanation}</div>
            )}
          </div>
        )}
      </MotionCard>
      <MotionCard>
        <div className="min-h-64 space-y-3">
          {msgs.length === 0 && (
            <EmptyState icon={<Sparkles className="h-6 w-6" aria-hidden />} tone="violet" title="No messages yet" hint="Click a quick action above or type below — the assistant can analyze, preprocess, train, evaluate or explain your dataset." />
          )}
          {msgs.map((m, i) => (
            <motion.div
              key={i}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.2 }}
              className={`rounded-xl p-3 text-sm whitespace-pre-wrap ${m.role === 'user' ? 'border border-blue-500/30 bg-blue-600/10' : 'border border-violet-500/25 bg-violet-500/10'}`}
            >
              <b className={m.role === 'assistant' ? 'text-violet-300' : undefined}>{m.role === 'user' ? 'You' : 'MLForge AI'}</b><br />{m.content}
            </motion.div>
          ))}
          {busy && (
            <div className="flex items-center gap-2 rounded-xl border border-violet-500/25 bg-violet-500/10 p-3 text-sm text-zinc-400">
              <span className="spinner spinner-dark" aria-hidden /> MLForge AI is thinking…
            </div>
          )}
          {needsApproval && (
            <Alert tone="amber" title="Approval needed:">
              Training is an expensive job. Should I approve it?
              <button className="btn ml-3 mt-2" onClick={() => { setNeedsApproval(false); send(pendingMsg, true); }}><Check className="h-4 w-4" aria-hidden /> Approve &amp; train</button>
            </Alert>
          )}
        </div>
      </MotionCard>
      <div className="flex gap-2">
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask the assistant…" className="input" onKeyDown={(e) => { if (e.key === 'Enter') { send(input, false); setInput(''); } }} disabled={busy} />
        <button onClick={() => { send(input, false); setInput(''); }} className="btn" disabled={busy}>
          {busy && <span className="spinner" aria-hidden />}
          Send
        </button>
      </div>
    </Page>
  );
}
