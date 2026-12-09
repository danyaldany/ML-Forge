'use client';
import { useEffect, useState } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { motion } from 'framer-motion';
import { Menu } from 'lucide-react';
import { NAV } from '@/lib/nav';
import { apiBase } from '@/lib/store';
import { fetchBackendVersion } from '@/lib/version';

export default function Sidebar({ collapsed, onToggle }: { collapsed: boolean; onToggle: () => void }) {
  const pathname = usePathname();
  const [version, setVersion] = useState<string | null>(null);
  useEffect(() => { fetchBackendVersion(apiBase()).then(setVersion); }, []);
  return (
    <aside className={`${collapsed ? 'w-16' : 'w-64'} chrome flex shrink-0 flex-col border-r border-zinc-800 transition-all duration-200`}>
      <div className="flex h-16 items-center justify-between px-4">
        {!collapsed && <span className="text-lg font-bold tracking-tight">MLForge <span className="text-blue-400">AI</span></span>}
        <button onClick={onToggle} aria-label="Toggle sidebar" className="rounded-lg border border-zinc-700 p-1.5 text-sm transition-colors hover:bg-zinc-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500"><Menu className="h-4 w-4" aria-hidden /></button>
      </div>
      <nav className="space-y-1 px-2">
        {NAV.map((item) => {
          const active = pathname === item.href;
          const Icon = item.icon;
          return (
            <Link key={item.href} href={item.href}
              className={`relative flex items-center gap-3 rounded-xl px-3 py-2 text-sm transition-colors ${active ? 'text-white' : 'text-zinc-300 hover:bg-zinc-800 hover:text-zinc-100'}`}>
              {active && (
                <motion.span
                  layoutId="sidebar-active"
                  className="absolute inset-0 rounded-xl bg-blue-600"
                  transition={{ type: 'spring', stiffness: 400, damping: 32 }}
                />
              )}
              {/* Inactive icons carry their section colour; the active icon
                  stays white on the blue pill. */}
              <span className={`relative z-10 ${active ? '' : `tone-text tone-${item.tone}`}`}><Icon className="h-4 w-4" aria-hidden /></span>
              {!collapsed && <span className="relative z-10">{item.label}</span>}
            </Link>
          );
        })}
      </nav>
      {!collapsed && (
        <div className="mx-3 mt-6 rounded-xl border border-violet-500/25 bg-violet-500/5 p-3 text-xs leading-relaxed text-zinc-400">
          LLM: <b className="text-violet-300">Gemini</b> (primary)<br />
          Model: gemini-2.0-flash<br />
          <span className="text-zinc-500">API key lives in the backend .env — see Settings for status.</span>
        </div>
      )}
      {!collapsed && (
        <div className="mx-3 mb-3 mt-auto px-1 pt-6 text-xs text-zinc-500">
          MLForge AI {version ? `v${version}` : '—'}
        </div>
      )}
    </aside>
  );
}
