'use client';
import { useState } from 'react';
import Link from 'next/link';
import { motion } from 'framer-motion';
import { Trash2 } from 'lucide-react';
import type { Tone } from '@/lib/nav';
import type { ReactNode } from 'react';

/* Shared motion variants — one easing system for the whole app. */
export const stagger = {
  hidden: {},
  show: { transition: { staggerChildren: 0.06 } },
};
export const fadeUp = {
  hidden: { opacity: 0, y: 12 },
  show: { opacity: 1, y: 0, transition: { duration: 0.28, ease: 'easeOut' } },
};

/** Page wrapper: fade/slide entrance with staggered children. */
export function Page({ children }: { children: ReactNode }) {
  return (
    <motion.div variants={stagger} initial="hidden" animate="show" className="space-y-4">
      {children}
    </motion.div>
  );
}

/** Motion wrapper for a single card/section. */
export function MotionCard({ children, className = '' }: { children: ReactNode; className?: string }) {
  return (
    <motion.div variants={fadeUp} className={`card ${className}`}>
      {children}
    </motion.div>
  );
}

/** Every page gets a clear title + one line saying what to do here. */
export function PageHeader({ title, subtitle }: { title: string; subtitle: string }) {
  return (
    <motion.div variants={fadeUp}>
      <h1 className="text-2xl font-bold tracking-tight md:text-3xl">{title}</h1>
      <p className="mt-1 max-w-3xl text-sm text-zinc-400">{subtitle}</p>
    </motion.div>
  );
}

/** Empty state that says what to do instead of blank space.
 * `icon` is a Lucide icon element — never an emoji. `tone` colours the
 * icon chip to match the page's section colour. */
export function EmptyState({ icon, title, hint, action, tone = 'blue' }: { icon: ReactNode; title: string; hint: string; action?: ReactNode; tone?: Tone }) {
  return (
    <motion.div variants={fadeUp} className="flex flex-col items-start gap-2 rounded-xl border border-dashed border-zinc-700 p-5">
      <span className={`chip tone-${tone}`} aria-hidden>{icon}</span>
      <p className="text-sm font-medium">{title}</p>
      <p className="text-sm text-zinc-400">{hint}</p>
      {action}
    </motion.div>
  );
}

/** Dashboard stat card: coloured top accent bar, coloured icon chip and
 * coloured number — one tone per stat so the four cards are instantly
 * distinguishable. */
export function StatCard({ tone, icon, value, label, href }: { tone: Tone; icon: ReactNode; value: number | string; label: string; href: string }) {
  return (
    <motion.div variants={fadeUp} className="h-full">
      <Link href={href} className={`card card-hover stat-card tone-${tone} flex h-full flex-col justify-center`}>
        <span className={`chip chip-sm tone-${tone} mb-3 self-start`} aria-hidden>{icon}</span>
        <div className="tone-text text-3xl font-bold tabular-nums">{value}</div>
        <div className="text-sm text-zinc-400">{label}</div>
      </Link>
    </motion.div>
  );
}

/** Delete button with an inline confirm step. First click arms it
 * (trash icon turns into Delete / Cancel), second click deletes.
 * Use everywhere a row or item can be removed. */
export function DeleteButton({
  onDelete,
  itemName,
  confirmText,
  disabled = false,
}: {
  onDelete: () => void | Promise<void>;
  itemName: string;
  confirmText?: string;
  disabled?: boolean;
}) {
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  if (confirming) {
    return (
      <span className="inline-flex items-center gap-1.5">
        <button
          type="button"
          disabled={busy}
          onClick={async () => { setBusy(true); try { await onDelete(); } finally { setBusy(false); setConfirming(false); } }}
          className="btn-danger btn-danger-sm"
        >
          {busy ? 'Deleting…' : (confirmText ?? 'Delete')}
        </button>
        <button type="button" onClick={() => setConfirming(false)} className="btn-ghost btn-ghost-sm">
          Cancel
        </button>
      </span>
    );
  }
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={() => setConfirming(true)}
      aria-label={`Delete ${itemName}`}
      title={`Delete ${itemName}`}
      className="btn-icon"
    >
      <Trash2 className="h-4 w-4" aria-hidden />
    </button>
  );
}

/** Consistent status badge — one colour per meaning, everywhere. */
export function Badge({ tone, children }: { tone: 'success' | 'warning' | 'error' | 'info' | 'neutral'; children: ReactNode }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

/** Consistent alert callout. */
export function Alert({ tone, title, children }: { tone: 'amber' | 'red' | 'emerald' | 'info'; title?: string; children: ReactNode }) {
  return (
    <motion.div variants={fadeUp} className={`alert alert-${tone}`} role="status">
      {title && <p className="alert-title">{title}</p>}
      <div className="mt-0.5">{children}</div>
    </motion.div>
  );
}

/** Animated loading skeleton (block + optional lines). */
export function Skeleton({ lines = 3, className = '' }: { lines?: number; className?: string }) {
  return (
    <div className={`space-y-2 ${className}`} aria-label="Loading…">
      {Array.from({ length: lines }).map((_, i) => (
        <div key={i} className="skeleton h-4" style={{ width: `${100 - i * 12}%` }} />
      ))}
    </div>
  );
}

/** Indeterminate animated progress bar for long-running jobs. */
export function ProgressBar({ label }: { label: string }) {
  return (
    <div className="space-y-1.5" role="progressbar" aria-label={label}>
      <p className="text-sm text-zinc-400">{label}</p>
      <div className="h-2 overflow-hidden rounded-full bg-zinc-800">
        <motion.div
          className="h-full w-1/3 rounded-full bg-gradient-to-r from-blue-500 via-sky-500 to-violet-500"
          animate={{ x: ['-100%', '300%'] }}
          transition={{ duration: 1.4, repeat: Infinity, ease: 'easeInOut' }}
        />
      </div>
    </div>
  );
}

/** Big readable metric chip (Train / Test / Features …).
 * `tone` colours the value to match the page's section colour. */
export function Metric({ label, value, tone }: { label: string; value: string; tone?: Tone }) {
  return (
    <div className="metric">
      <div className={`metric-value${tone ? ` tone-text tone-${tone}` : ''}`}>{value}</div>
      <div className="metric-label">{label}</div>
    </div>
  );
}

/** Section heading inside a card. */
export function SectionTitle({ children }: { children: ReactNode }) {
  return <h2 className="text-base font-semibold tracking-tight">{children}</h2>;
}
