'use client';
import { useEffect, useState } from 'react';
import { MotionCard, Page, PageHeader, SectionTitle } from '@/components/ui';
import { apiBase } from '@/lib/store';
import { fetchBackendVersion } from '@/lib/version';

export default function Settings() {
  const [provider, setProvider] = useState('gemini');
  const [model, setModel] = useState('gemini-2.0-flash');
  const [hasKey, setHasKey] = useState(false);
  const [keyInput, setKeyInput] = useState('');
  const [keyMsg, setKeyMsg] = useState('');
  const [keyBusy, setKeyBusy] = useState(false);
  const [saved, setSaved] = useState('');
  const [version, setVersion] = useState<string | null>(null);

  useEffect(() => {
    setProvider(localStorage.getItem('mlforge-llm-provider') || 'gemini');
    setModel(localStorage.getItem('mlforge-llm-model') || 'gemini-2.0-flash');
    fetchBackendVersion(apiBase()).then(setVersion);
    fetch(`${apiBase()}/api/v1/settings/llm-status`).then((r) => r.ok ? r.json() : null).then((d) => { if (d) setHasKey(!!d.gemini_configured); }).catch(() => {});
  }, []);

  const saveKey = async () => {
    if (!keyInput.trim()) { setKeyMsg('Paste the key first.'); return; }
    setKeyBusy(true);
    setKeyMsg('');
    try {
      const r = await fetch(`${apiBase()}/api/v1/settings/gemini-key`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key: keyInput.trim() }) });
      const data = await r.json();
      if (!r.ok) { setKeyMsg(data.detail || 'Could not save the key.'); return; }
      setHasKey(true);
      setKeyInput('');
      setKeyMsg(data.message || 'Gemini API key saved.');
    } catch {
      setKeyMsg('Could not reach the backend — start it first.');
    } finally { setKeyBusy(false); }
  };

  const removeKey = async () => {
    setKeyBusy(true);
    setKeyMsg('');
    try {
      const r = await fetch(`${apiBase()}/api/v1/settings/gemini-key`, { method: 'DELETE' });
      const data = await r.json();
      if (!r.ok) { setKeyMsg(data.detail || 'Could not remove the key.'); return; }
      setHasKey(false);
      setKeyMsg(data.message || 'Gemini API key removed.');
    } catch {
      setKeyMsg('Could not reach the backend — start it first.');
    } finally { setKeyBusy(false); }
  };

  const save = () => {
    localStorage.setItem('mlforge-llm-provider', provider);
    localStorage.setItem('mlforge-llm-model', model);
    setSaved('Saved — this choice is stored in this browser. The Gemini key above is separate: it is saved to the backend .env.');
  };

  return (
    <Page>
      <PageHeader
        title="Settings"
        subtitle="Set the LLM provider and backend connection here. The Gemini key can be pasted below — it is saved to the backend .env, never shown back."
      />
      <MotionCard>
        <SectionTitle>Version</SectionTitle>
        <p className="mt-2 text-sm leading-relaxed text-zinc-400">
          {version ? (
            <>MLForge AI <b className="text-zinc-100">v{version}</b> — model charts, smart features (one-click dataset fix, SHAP, XGBoost + SMOTE, batch prediction), Docker one-command setup, Gemini AI Workspace, PDF reports.</>
          ) : (
            <>Backend not reachable — version unknown. Start the backend first: <code>cd backend &amp;&amp; uvicorn app.main:app --port 8000</code></>
          )}
        </p>
        <p className="mt-1 text-xs text-zinc-500">The version shown here comes from the backend /health endpoint, so the frontend and backend can never disagree.</p>
      </MotionCard>
      <MotionCard>
        <SectionTitle>LLM Provider — Gemini (primary)</SectionTitle>
        <div className="mt-4 grid gap-4 sm:grid-cols-2">
          <div className="field">
            <label className="label" htmlFor="settings-provider">Provider</label>
            <select id="settings-provider" value={provider} onChange={(e) => setProvider(e.target.value)} className="input">
              <option value="gemini">Gemini (primary)</option>
              <option value="openai">OpenAI (fallback)</option>
              <option value="ollama">Ollama (optional, local)</option>
              <option value="none">None — core ML only</option>
            </select>
            <p className="helper">Which LLM the assistant talks to.</p>
          </div>
          <div className="field">
            <label className="label" htmlFor="settings-model">Gemini model</label>
            <input id="settings-model" value={model} onChange={(e) => setModel(e.target.value)} className="input" />
            <p className="helper">Model name — e.g. gemini-2.0-flash.</p>
          </div>
        </div>
        <div className="mt-4 rounded-xl border border-zinc-800 bg-zinc-950 p-3">
          <p className="text-sm">
            Gemini API key: {hasKey ? <b className="text-emerald-400">set</b> : <b className="text-amber-400">not set</b>}
            {!hasKey && <span className="text-zinc-400"> — without a key the AI Workspace still shows real computed summaries, but no AI explanations.</span>}
          </p>
          <div className="mt-3 flex flex-wrap gap-2">
            <input type="password" value={keyInput} onChange={(e) => setKeyInput(e.target.value)} placeholder="Paste Gemini API key (AIza…)" className="input min-w-64 flex-1" autoComplete="off" disabled={keyBusy} />
            <button onClick={saveKey} className="btn" disabled={keyBusy}>{keyBusy ? 'Saving…' : 'Save key'}</button>
            {hasKey && <button onClick={removeKey} className="btn-ghost" disabled={keyBusy}>Remove key</button>}
          </div>
          {keyMsg && <p className="mt-2 text-sm text-zinc-300">{keyMsg}</p>}
          <p className="mt-2 text-xs leading-relaxed text-zinc-500">The key is saved to the backend .env (never shown back, never logged). Get one free at Google AI Studio: https://aistudio.google.com/app/apikey — no restart needed, the assistant picks it up immediately.</p>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <button onClick={save} className="btn">Save settings</button>
          {saved && <p className="text-sm font-medium text-emerald-400">{saved}</p>}
        </div>
      </MotionCard>
      <MotionCard>
        <SectionTitle>Backend</SectionTitle>
        <p className="mt-2 text-sm leading-relaxed text-zinc-400">API URL: <code className="rounded bg-zinc-800 px-1.5 py-0.5 text-xs">{process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}</code><br />The app talks to the backend over this URL. If pages show empty lists or connection errors, start the backend first: <code>cd backend &amp;&amp; uvicorn app.main:app --port 8000</code>.</p>
      </MotionCard>
    </Page>
  );
}
