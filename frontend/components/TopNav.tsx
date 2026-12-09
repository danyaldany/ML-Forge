'use client';
import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { Bell, Moon, Search, Sun } from 'lucide-react';
import { NAV } from '@/lib/nav';
import Link from 'next/link';

export default function TopNav({ theme, onTheme }: { theme: 'dark' | 'light'; onTheme: () => void }) {
  const [q, setQ] = useState('');
  const [showNotif, setShowNotif] = useState(false);
  const results = q.trim() ? NAV.filter((n) => n.label.toLowerCase().includes(q.toLowerCase())) : [];
  return (
    <header className="chrome flex h-16 items-center gap-3 border-b border-zinc-800 px-4">
      <div className="relative max-w-md flex-1">
        <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-500" aria-hidden />
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search — Overview, Datasets, AutoML…" className="input pl-9" />
        <AnimatePresence>
          {results.length > 0 && (
            <motion.div
              initial={{ opacity: 0, y: -4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.15 }}
              className="absolute z-10 mt-1 w-full rounded-xl border border-zinc-700 bg-zinc-900 p-1 shadow-xl"
            >
              {results.map((r) => {
                const Icon = r.icon;
                return (
                  <Link key={r.href} href={r.href} onClick={() => setQ('')} className="flex items-center gap-2 rounded-lg px-3 py-2 text-sm transition-colors hover:bg-zinc-800">
                    <span className={`tone-text tone-${r.tone}`}><Icon className="h-4 w-4" aria-hidden /></span> {r.label}
                  </Link>
                );
              })}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
      <div className="ml-auto flex items-center gap-2">
        <button onClick={onTheme} className="btn-ghost" aria-label="Toggle theme">
          {theme === 'dark' ? <><Sun className="h-4 w-4 text-amber-400" aria-hidden /> Light</> : <><Moon className="h-4 w-4 text-sky-400" aria-hidden /> Dark</>}
        </button>
        <div className="relative">
          <button onClick={() => setShowNotif((v) => !v)} className="btn-ghost" aria-label="Notifications"><Bell className="h-4 w-4" aria-hidden /></button>
          <AnimatePresence>
            {showNotif && (
              <motion.div
                initial={{ opacity: 0, y: -4, scale: 0.97 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -4, scale: 0.97 }}
                transition={{ duration: 0.15 }}
                className="absolute right-0 z-10 mt-2 w-72 rounded-xl border border-zinc-700 bg-zinc-900 p-3 text-sm shadow-xl"
              >
                <b>Notifications</b>
                <p className="mt-2 text-zinc-400">No notifications yet. Training jobs and experiment updates from the backend will appear here.</p>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
        <span className="rounded-full bg-gradient-to-r from-blue-600 to-violet-600 px-3 py-1 text-sm font-medium text-white">Dani</span>
      </div>
    </header>
  );
}
