'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { motion } from 'framer-motion';
import { Check, ChevronRight } from 'lucide-react';

/* Pipeline stepper — navigation only, no behaviour change.
   Upload > EDA > Preprocess > Train > Evaluate > Deploy. */
const STEPS = [
  { label: 'Upload', href: '/datasets' },
  { label: 'EDA', href: '/eda-studio' },
  { label: 'Preprocess', href: '/eda-studio' },
  { label: 'Train', href: '/automl-lab' },
  { label: 'Evaluate', href: '/experiments' },
  { label: 'Deploy', href: '/deployment' },
] as const;

const CURRENT_BY_PATH: Record<string, number> = {
  '/datasets': 0,
  '/eda-studio': 2,
  '/automl-lab': 3,
  '/experiments': 4,
  '/deployment': 5,
  '/model-registry': 5,
  '/reports': 1,
};

export default function Stepper() {
  const pathname = usePathname();
  const current = CURRENT_BY_PATH[pathname] ?? -1;
  return (
    <nav aria-label="ML pipeline" className="chrome overflow-x-auto border-b border-zinc-800">
      <ol className="flex min-w-max items-center gap-1 px-4 py-2 md:px-6">
        {STEPS.map((step, i) => {
          const done = current >= 0 && i < current;
          const active = i === current;
          return (
            <li key={`${step.label}-${i}`} className="flex items-center gap-1">
              <Link
                href={step.href}
                aria-current={active ? 'step' : undefined}
                className="relative flex items-center gap-2 rounded-full px-3 py-1.5 text-sm transition-colors"
              >
                {active && (
                  <motion.span
                    layoutId="stepper-active"
                    className="absolute inset-0 rounded-full bg-blue-600"
                    transition={{ type: 'spring', stiffness: 400, damping: 32 }}
                  />
                )}
                {/* Done = emerald check, current = blue pill, upcoming = muted. */}
                <span
                  className={`relative z-10 flex h-5 w-5 items-center justify-center rounded-full text-[11px] font-bold ${
                    done ? 'bg-emerald-500 text-white' : active ? 'bg-white/20 text-white' : 'bg-zinc-800 text-zinc-400'
                  }`}
                >
                  {done ? <Check className="h-3 w-3" aria-hidden /> : i + 1}
                </span>
                <span className={`relative z-10 ${active ? 'font-semibold text-white' : done ? 'font-medium text-emerald-300' : 'text-zinc-400'}`}>
                  {step.label}
                </span>
              </Link>
              {i < STEPS.length - 1 && <ChevronRight className={`h-4 w-4 ${done ? 'text-emerald-500' : 'text-zinc-600'}`} aria-hidden />}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
