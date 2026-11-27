/** Rules the pipeline applies in code, copied so the mock gives the same answers. */
import type { Label, OverallLabel } from '../api/types'

/** src/agents/report.py HEADLINE: what parents see for each overall label. */
export const HEADLINE: Record<OverallLabel, string> = {
  Opinion: 'This is an opinion, nothing to fact-check.',
  Refuted: 'False or misleading.',
  Supported: 'True.',
  'Conflicting Evidence/Cherrypicking': 'Partly true / missing context.',
  'Not Enough Evidence': "Couldn't verify.",
}

/** src/agents/report.py overall_label(): one label for the whole post. */
export function overallLabel(labels: Label[]): OverallLabel {
  if (labels.length === 0) return 'Opinion'
  if (labels.includes('Refuted')) return 'Refuted'
  if (labels.every((l) => l === 'Supported')) return 'Supported'
  const conflicting = 'Conflicting Evidence/Cherrypicking'
  if (labels.includes(conflicting) && labels.every((l) => l === 'Supported' || l === conflicting))
    return conflicting
  return 'Not Enough Evidence'
}

/** configs/budgets.yaml */
export const BUDGETS = {
  maxClaims: 4,
  maxRounds: 2,
  minConfidence: 60,
  reviewOnOverride: true,
}
