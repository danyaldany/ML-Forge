import {
  Archive,
  BarChart3,
  Database,
  FileText,
  FlaskConical,
  LayoutDashboard,
  Rocket,
  Settings,
  Sparkles,
  TestTube,
  type LucideIcon,
} from 'lucide-react';

/* Semantic tone per section — matches the v3 colour system in globals.css:
   blue = primary/projects · sky = datasets · cyan = EDA · teal = AutoML ·
   amber = experiments (pending/running) · violet = AI/registry ·
   emerald = deployment (go-live) · neutral = settings (utility). */
export type Tone = 'blue' | 'sky' | 'cyan' | 'teal' | 'emerald' | 'violet' | 'amber' | 'rose' | 'neutral';

export const NAV: { href: string; label: string; icon: LucideIcon; tone: Tone }[] = [
  { href: '/', label: 'Overview', icon: LayoutDashboard, tone: 'blue' },
  { href: '/ai-workspace', label: 'AI Workspace', icon: Sparkles, tone: 'violet' },
  { href: '/datasets', label: 'Datasets', icon: Database, tone: 'sky' },
  { href: '/eda-studio', label: 'EDA Studio', icon: BarChart3, tone: 'cyan' },
  { href: '/automl-lab', label: 'AutoML Lab', icon: FlaskConical, tone: 'teal' },
  { href: '/experiments', label: 'Experiments', icon: TestTube, tone: 'amber' },
  { href: '/model-registry', label: 'Model Registry', icon: Archive, tone: 'violet' },
  { href: '/deployment', label: 'Deployment', icon: Rocket, tone: 'emerald' },
  { href: '/reports', label: 'Reports', icon: FileText, tone: 'sky' },
  { href: '/settings', label: 'Settings', icon: Settings, tone: 'neutral' },
];
