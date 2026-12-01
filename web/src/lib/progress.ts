/**
 * Turns the stream of progress events into what the progress screen shows: one state per
 * pipeline step, one line per claim, and a plain-language activity feed.
 */
import type { Claim, Label, MediaItem, Phase, ProgressEvent, RunStatus, Side } from '../api/types'
import { LABEL_INFO, sideInfo, toolInfo } from './labels'
import { plural } from './format'

export type StepState = 'pending' | 'active' | 'done' | 'skipped' | 'waiting'

export interface Step {
  key: string
  title: string
  state: StepState
  detail?: string
}

export interface ClaimProgress {
  claim_id: string
  n: number
  text: string
  state: 'waiting' | 'debating' | 'judging' | 'done'
  round: number
  phase: Phase | null
  searches: number
  pages: number
  concededBy: Side | null
  leaning: Label | null // the sub-judge's top label
}

export interface FeedItem {
  key: string
  seconds: number // since the first event
  text: string
  tone: 'default' | 'good' | 'warn'
}

export interface Progress {
  steps: Step[]
  claims: ClaimProgress[]
  feed: FeedItem[]
  status: RunStatus | null
  skipped: string[]
}

const STEPS: [key: string, title: string][] = [
  ['find_claims', 'Finding the claims in the post'],
  ['check_claim', 'Checking each claim: two agents debate with real sources'],
  ['main_judge', 'Weighing all the claims together'],
  ['report', 'Writing the answer'],
  ['citation_check', 'Checking the quotes behind the answer'],
  ['gate', 'Final safety check'],
]

const str = (value: unknown) => (typeof value === 'string' ? value : '')

/** The Media Agent step's title, for the kinds of files sent ('' when none). */
export function mediaStepTitle(media: MediaItem[] = []): string {
  const images = media.some((m) => m.kind === 'image')
  const sound = media.some((m) => m.kind !== 'image')
  if (images && sound) return 'Reading the image and listening to the audio'
  if (images) return media.length > 1 ? 'Reading the images' : 'Reading the image'
  return sound ? 'Listening to the audio' : ''
}

export function deriveProgress(events: ProgressEvent[], knownClaims: Claim[], media: MediaItem[] = []): Progress {
  let claims: Claim[] = knownClaims
  let nClaims: number | null = knownClaims.length || null
  let skipped: string[] = []
  let status: RunStatus | null = null
  const started = new Map<string, number>()
  const ended = new Map<string, number>()
  const byClaim = new Map<string, ClaimProgress>()
  const feed: FeedItem[] = []
  const t0 = events.length ? new Date(events[0].ts).getTime() : 0
  let gateDeliver: boolean | null = null
  let gateReason = ''
  let mediaRead = 0
  let mediaFailed = 0

  const claimProgress = (id: string): ClaimProgress | undefined => byClaim.get(id)
  const claimN = (id: unknown) => byClaim.get(str(id))?.n

  const ensureClaims = () => {
    claims.forEach((c, i) => {
      if (!byClaim.has(c.claim_id))
        byClaim.set(c.claim_id, {
          claim_id: c.claim_id,
          n: i + 1,
          text: c.text,
          state: 'waiting',
          round: 0,
          phase: null,
          searches: 0,
          pages: 0,
          concededBy: null,
          leaning: null,
        })
    })
  }
  ensureClaims()

  events.forEach((e, index) => {
    const d = e.data ?? {}
    const add = (text: string, tone: FeedItem['tone'] = 'default') =>
      feed.push({ key: `${index}`, seconds: (new Date(e.ts).getTime() - t0) / 1000, text, tone })
    const agent = e.agent ?? ''
    const c = claimProgress(str(d.claim_id))

    switch (e.event) {
      case 'node_start':
        started.set(agent, (started.get(agent) ?? 0) + 1)
        if (agent === 'sub_judge' && c) c.state = 'judging'
        break
      case 'node_end':
        ended.set(agent, (ended.get(agent) ?? 0) + 1)
        if (agent === 'check_claim' && c) c.state = 'done'
        break
      case 'media_read': {
        mediaRead += 1
        if (str(d.kind) === 'image') {
          const chars = Number(d.chars_visible_text ?? 0)
          add(chars ? `Read the image: ${plural(chars, 'character')} of text` : 'Looked at the image: no text in it')
        } else {
          const secs = Math.round(Number(d.seconds ?? 0))
          add(`Listened to the ${str(d.kind) === 'video' ? 'video' : 'audio'} (${secs} s)${d.truncated ? ': only the first part' : ''}`)
        }
        break
      }
      case 'media_failed':
        mediaFailed += 1
        add(`Could not read ${str(d.kind) === 'image' ? 'an image' : 'the recording'}; the check carries on`, 'warn')
        break
      case 'claims_found': {
        nClaims = Number(d.n_claims ?? 0)
        skipped = Array.isArray(d.skipped) ? d.skipped.map(String) : []
        add(
          nClaims
            ? `Found ${plural(nClaims, 'claim')} to check${skipped.length ? `, skipped ${skipped.length} that can't be checked` : ''}`
            : 'Found no facts to check: the post is opinion',
        )
        break
      }
      case 'claims':
        if (Array.isArray(d.claims)) {
          claims = d.claims as Claim[]
          ensureClaims()
        }
        break
      case 'debate_turn': {
        if (!c) break
        const side = sideInfo(agent).label
        const phase = str(d.phase) as Phase
        c.state = c.state === 'waiting' ? 'debating' : c.state
        c.round = Number(d.round ?? c.round)
        c.phase = phase
        if (d.concede) {
          c.concededBy = agent as Side
          add(`${side} gave up on claim ${c.n}: the evidence is against it`, 'good')
        } else if (phase === 'opening') add(`${side} planned searches for claim ${c.n}`)
        else if (phase === 'rebuttal') add(`${side} answered the other side on claim ${c.n} (round ${c.round})`)
        else add(`${side} gave a closing argument on claim ${c.n}`)
        break
      }
      case 'tool_call': {
        if (!c || !str(d.query) || e.status !== 'ok') break
        c.searches += 1
        c.pages += Number(d.n_kept ?? 0)
        add(`${sideInfo(agent).label} searched ${toolInfo(str(d.tool)).label}: “${str(d.query)}”`)
        break
      }
      case 'sub_judge': {
        if (!c) break
        const label = str(d.top_label) as Label
        c.leaning = label
        add(`First verdict on claim ${c.n}: ${LABEL_INFO[label]?.short ?? label}`)
        break
      }
      case 'main_judge':
        add('The main judge made the final call on each claim')
        break
      case 'report':
        add('Wrote the answer')
        break
      case 'citation_check':
        if (d.passed) add(d.n_cited ? `All ${plural(Number(d.n_cited), 'cited quote')} found word for word in the pages that were read` : 'No quotes to check', 'good')
        else add('A citation problem was found', 'warn')
        break
      case 'gate': {
        gateDeliver = Boolean(d.deliver)
        const reasons = Array.isArray(d.reasons) ? d.reasons.map(String) : []
        gateReason = reasons[0] ?? ''
        if (gateDeliver) add('Passed the final check', 'good')
        else add(`Sent to a human reviewer: ${gateReason}`, 'warn')
        break
      }
      case 'resume':
        add(`A reviewer chose to ${str(d.action)} the answer`, 'good')
        break
      case 'search_failed':
      case 'search_skipped':
      case 'turn_failed':
      case 'claim_failed':
        add(`Something went wrong${claimN(d.claim_id) ? ` on claim ${claimN(d.claim_id)}` : ''}; the check carries on`, 'warn')
        break
      case 'run_status':
        status = str(d.status) as RunStatus
        break
    }
  })

  const startedN = (k: string) => started.get(k) ?? 0
  const endedN = (k: string) => ended.get(k) ?? 0
  const noClaims = nClaims === 0
  const finished = status !== null && status !== 'running'

  const mediaTitle = mediaStepTitle(media)
  const allSteps: [string, string][] = mediaTitle ? [['media', mediaTitle], ...STEPS] : STEPS
  const steps: Step[] = allSteps.map(([key, title]) => {
    let state: StepState = 'pending'
    let detail: string | undefined
    if (key === 'check_claim' || key === 'main_judge') {
      if (noClaims) state = 'skipped'
      else if (key === 'check_claim' && nClaims && endedN(key) >= nClaims) state = 'done'
      else if (key === 'main_judge' && endedN(key) > 0) state = 'done'
      else if (startedN(key) > 0) state = 'active'
    } else if (endedN(key) > 0) state = 'done'
    else if (startedN(key) > 0) state = 'active'

    if (key === 'media' && (mediaRead || mediaFailed))
      detail = mediaFailed
        ? `${plural(mediaRead, 'file')} read, ${mediaFailed} could not be read.`
        : `${plural(mediaRead, 'file')} read.`
    if (key === 'find_claims' && nClaims !== null)
      detail = nClaims ? `Found ${plural(nClaims, 'claim')} to check.` : 'No checkable facts found.'
    if (key === 'gate' && gateDeliver === false) {
      state = finished ? 'waiting' : state
      detail = `Waiting for a human reviewer: ${gateReason}`
    }
    if (key === 'gate' && gateDeliver === true) detail = 'Passed. The answer is ready.'
    return { key, title, state, detail }
  })

  return { steps, claims: [...byClaim.values()].sort((a, b) => a.n - b.n), feed, status, skipped }
}
