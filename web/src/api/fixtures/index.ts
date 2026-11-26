/**
 * Demo data for mock mode. The verdicts follow real smoke runs (traces/smoke_*.md), but the
 * debate text and quotes are written for the demo: they are not real fact-checks.
 */
import type { CheckRun } from '../types'
import { buildRun, type ClaimSpec, type RunSpec } from './build'
import { HONEY_TEXT, honey } from './honey'
import { NIGERIA_DATE, NIGERIA_TEXT, nigeria } from './nigeria'
import { TITANIC_TEXT, titanic } from './titanic'
import { VACCINES_TEXT, vaccines } from './vaccines'

export const OPINION_TEXT =
  'Pineapple on pizza is disgusting and anyone who likes it has no taste.'

const opinion = (createdAt: string): RunSpec => ({
  slug: 'pizza_opinion',
  text: OPINION_TEXT,
  skipped: [
    '"Pineapple on pizza is disgusting": an opinion about taste.',
    '"anyone who likes it has no taste": an opinion about people, not a checkable fact.',
  ],
  claims: [],
  why: 'The post states opinions, not facts that can be checked.',
  strongest: null,
  writtenBy: 'template',
  overhead: { tokens: 1_480, seconds: 5 },
  searchBackends: [],
  createdAt,
})

export interface Example {
  slug: string
  label: string
  text: string
  date?: string
  make: (createdAt: string) => RunSpec
}

/** Shown as "Try an example" on the home page; also the posts the mock knows answers for. */
export const EXAMPLES: Example[] = [
  { slug: 'titanic', label: 'Titanic survivors', text: TITANIC_TEXT, make: titanic },
  { slug: 'vaccines', label: 'Vaccines and autism', text: VACCINES_TEXT, make: vaccines },
  { slug: 'honey', label: 'Honey never spoils', text: HONEY_TEXT, make: honey },
  { slug: 'nigeria', label: 'Nigeria facts (2020)', text: NIGERIA_TEXT, date: NIGERIA_DATE, make: nigeria },
  { slug: 'pizza_opinion', label: 'Just an opinion', text: OPINION_TEXT, make: opinion },
]

const words = (text: string) => new Set(text.toLowerCase().match(/[a-z0-9]+/g) ?? [])

/** The example whose text is close enough to `text` (word overlap), if any. */
export function matchExample(text: string): Example | undefined {
  const mine = words(text)
  let best: Example | undefined
  let bestScore = 0
  for (const ex of EXAMPLES) {
    const theirs = words(ex.text)
    const shared = [...mine].filter((w) => theirs.has(w)).length
    const score = shared / Math.max(mine.size, theirs.size, 1)
    if (score > bestScore) [best, bestScore] = [ex, score]
  }
  return bestScore >= 0.6 ? best : undefined
}

/**
 * Any other text: split it into sentences and give each one a "Couldn't verify" verdict, the
 * way the real pipeline answers when no evidence turns up.
 */
export function genericSpec(text: string, claimDate: string | null, createdAt: string): RunSpec {
  const sentences = (text.match(/[^.!?\n]+[.!?]?/g) ?? [])
    .map((s) => s.trim())
    .filter((s) => s.split(/\s+/).length >= 4)
    .slice(0, 4)
  const slug = `custom_${Date.now().toString(36)}`
  const claims: ClaimSpec[] = sentences.map((s) => {
    const query = s.replace(/[^\w\s]/g, '').split(/\s+/).slice(0, 7).join(' ')
    return {
      text: s,
      span: s,
      stop: 'no_evidence',
      roundsCompleted: 1,
      tokens: 6_800,
      seconds: 21,
      turns: [
        {
          side: 'supporter',
          round: 1,
          phase: 'opening',
          argument: 'I will look for news reports or reference pages that confirm this.',
          queries: [['web_search', query, 'Find a source confirming the claim.']],
        },
        {
          side: 'skeptic',
          round: 1,
          phase: 'opening',
          argument: 'I will look for sources that contradict this or show it is missing context.',
          queries: [['web_search', `${query} false`, 'Find a source contradicting the claim.']],
        },
      ],
      evidence: [],
      sub: {
        stronger: 'neither',
        reasoning: 'No evidence was found for either side.',
        weights: [0, 0, 100, 0],
        key: [],
        decidedBy: 'rule',
      },
      final: {
        label: 'Not Enough Evidence',
        confidence: 100,
        stronger: 'neither',
        reasoning: 'No evidence was found for either side.',
        key: [],
        decidedBy: 'rule',
      },
      row: { reason: 'No evidence was found for either side.', detail: 'No evidence was found for either side.' },
    }
  })
  return {
    slug,
    text,
    claimDate,
    skipped: claims.length ? [] : ['The post has no sentence that states a checkable fact.'],
    claims,
    why: claims.length
      ? 'We could not find enough reliable evidence to check this.'
      : 'The post states opinions, not facts that can be checked.',
    strongest: null,
    writtenBy: 'template',
    overhead: { tokens: 1_900, seconds: 6 },
    searchBackends: claims.length ? ['tavily'] : [],
    createdAt,
  }
}

const HOUR = 3_600_000

/** What the History page shows the first time the demo opens. */
export function seedRuns(now = Date.now()): CheckRun[] {
  const at = (hoursAgo: number) => new Date(now - hoursAgo * HOUR).toISOString()
  return [
    buildRun(honey(at(3))), // needs review
    buildRun(vaccines(at(26))),
    buildRun(titanic(at(50))),
    buildRun(opinion(at(97))),
    buildRun(nigeria(at(146))),
  ]
}
