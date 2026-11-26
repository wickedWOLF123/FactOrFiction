import {
  BookOpen,
  CircleCheck,
  CircleHelp,
  CircleX,
  Database,
  Globe,
  GraduationCap,
  MessageCircle,
  TriangleAlert,
  type LucideIcon,
} from 'lucide-react'
import type { OverallLabel, RunStatus, Side, Stance, StopReason } from '../api/types'

export type Tone = 'green' | 'red' | 'amber' | 'slate' | 'sky'

/** Full class strings (Tailwind only sees literal class names). */
export const TONE: Record<
  Tone,
  { badge: string; panel: string; icon: string; text: string; bar: string; mark: string; ring: string }
> = {
  green: {
    badge: 'bg-emerald-50 text-emerald-800 ring-emerald-600/25',
    panel: 'bg-emerald-50 border-emerald-200',
    icon: 'bg-emerald-600 text-white',
    text: 'text-emerald-700',
    bar: 'bg-emerald-500',
    mark: 'bg-emerald-100/70 decoration-emerald-500',
    ring: 'ring-emerald-500',
  },
  red: {
    badge: 'bg-rose-50 text-rose-800 ring-rose-600/25',
    panel: 'bg-rose-50 border-rose-200',
    icon: 'bg-rose-600 text-white',
    text: 'text-rose-700',
    bar: 'bg-rose-500',
    mark: 'bg-rose-100/70 decoration-rose-500',
    ring: 'ring-rose-500',
  },
  amber: {
    badge: 'bg-amber-50 text-amber-900 ring-amber-600/30',
    panel: 'bg-amber-50 border-amber-200',
    icon: 'bg-amber-500 text-white',
    text: 'text-amber-800',
    bar: 'bg-amber-500',
    mark: 'bg-amber-100/70 decoration-amber-500',
    ring: 'ring-amber-500',
  },
  slate: {
    badge: 'bg-slate-100 text-slate-700 ring-slate-500/25',
    panel: 'bg-slate-50 border-slate-200',
    icon: 'bg-slate-500 text-white',
    text: 'text-slate-600',
    bar: 'bg-slate-400',
    mark: 'bg-slate-100 decoration-slate-400',
    ring: 'ring-slate-400',
  },
  sky: {
    badge: 'bg-sky-50 text-sky-800 ring-sky-600/25',
    panel: 'bg-sky-50 border-sky-200',
    icon: 'bg-sky-600 text-white',
    text: 'text-sky-700',
    bar: 'bg-sky-500',
    mark: 'bg-sky-100/70 decoration-sky-500',
    ring: 'ring-sky-500',
  },
}

export const LABEL_INFO: Record<
  OverallLabel,
  { short: string; tone: Tone; icon: LucideIcon; meaning: string }
> = {
  Supported: {
    short: 'True',
    tone: 'green',
    icon: CircleCheck,
    meaning: 'The evidence backs this up.',
  },
  Refuted: {
    short: 'False',
    tone: 'red',
    icon: CircleX,
    meaning: 'The evidence shows this is wrong or misleading.',
  },
  'Conflicting Evidence/Cherrypicking': {
    short: 'Partly true',
    tone: 'amber',
    icon: TriangleAlert,
    meaning: 'Parts are true, but sources disagree or important context is missing.',
  },
  'Not Enough Evidence': {
    short: "Couldn't verify",
    tone: 'slate',
    icon: CircleHelp,
    meaning: 'We could not find enough reliable sources either way.',
  },
  Opinion: {
    short: 'Opinion',
    tone: 'sky',
    icon: MessageCircle,
    meaning: "This is someone's opinion, not a fact that can be checked.",
  },
}

export const STANCE_INFO: Record<Stance, { label: string; className: string }> = {
  supports: { label: 'Backs the claim', className: 'bg-emerald-50 text-emerald-800 ring-emerald-600/20' },
  refutes: { label: 'Goes against it', className: 'bg-rose-50 text-rose-800 ring-rose-600/20' },
  context: { label: 'Background', className: 'bg-slate-100 text-slate-700 ring-slate-500/20' },
}

export const SIDE_INFO: Record<Side, { label: string; role: string; dot: string; text: string; panel: string }> = {
  supporter: {
    label: 'Supporter',
    role: 'argues the claim is true',
    dot: 'bg-indigo-500',
    text: 'text-indigo-700',
    panel: 'border-indigo-200 bg-indigo-50/50',
  },
  skeptic: {
    label: 'Skeptic',
    role: 'argues the claim is false',
    dot: 'bg-fuchsia-500',
    text: 'text-fuchsia-700',
    panel: 'border-fuchsia-200 bg-fuchsia-50/50',
  },
}

export function sideInfo(side: string) {
  return SIDE_INFO[side as Side] ?? {
    label: side.replace(/_/g, ' '),
    role: '',
    dot: 'bg-stone-400',
    text: 'text-stone-700',
    panel: 'border-stone-200 bg-stone-50',
  }
}

export const TOOL_INFO: Record<string, { label: string; icon: LucideIcon }> = {
  web_search: { label: 'Web search', icon: Globe },
  wikipedia_search: { label: 'Wikipedia', icon: BookOpen },
  scholar_search: { label: 'Research papers', icon: GraduationCap },
}

export const BACKEND_LABEL: Record<string, string> = {
  tavily: 'Tavily web search',
  wikipedia: 'Wikipedia',
  semantic_scholar: 'Semantic Scholar',
  knowledge_store: 'AVeriTeC knowledge store',
  fake: 'Test data',
}

export function toolInfo(tool: string) {
  return TOOL_INFO[tool] ?? { label: BACKEND_LABEL[tool] ?? tool, icon: Database }
}

export const STOP_REASON: Record<StopReason, string> = {
  no_evidence: 'Stopped early: no evidence turned up.',
  concede: 'Stopped early: one side gave up.',
  max_rounds: 'Both rounds finished.',
  token_budget: 'Stopped: the token budget ran out.',
  time_budget: 'Stopped: the time limit was reached.',
  error: "This claim's check failed, so it was marked Couldn't verify.",
}

export const STATUS_INFO: Record<RunStatus, { label: string; className: string }> = {
  running: { label: 'Checking…', className: 'bg-indigo-50 text-indigo-700 ring-indigo-600/20' },
  needs_review: { label: 'Needs review', className: 'bg-amber-50 text-amber-900 ring-amber-600/30' },
  delivered: { label: 'Delivered', className: 'bg-stone-100 text-stone-700 ring-stone-500/20' },
  delivered_after_review: { label: 'Reviewed', className: 'bg-emerald-50 text-emerald-800 ring-emerald-600/20' },
  rejected: { label: 'Rejected', className: 'bg-rose-50 text-rose-800 ring-rose-600/20' },
  failed: { label: 'Failed', className: 'bg-rose-50 text-rose-800 ring-rose-600/20' },
}
