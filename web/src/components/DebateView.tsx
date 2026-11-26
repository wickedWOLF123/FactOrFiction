import { Crosshair, Flag, Search } from 'lucide-react'
import type { ClaimResult, DebateTurnRecord, Phase } from '../api/types'
import { cx } from '../lib/cx'
import { plural } from '../lib/format'
import { SIDE_INFO, STOP_REASON, toolInfo } from '../lib/labels'
import { EvidenceChip, RichText } from './Evidence'
import { Pill } from './ui'

const PHASE_ORDER: Record<Phase, number> = { opening: 0, rebuttal: 1, closing: 2 }
const PHASE_TITLE: Record<Phase, string> = {
  opening: 'Opening: each side plans its searches',
  rebuttal: 'Rebuttal: each side answers the other',
  closing: 'Closing arguments (no more searches)',
}

/** The Supporter vs Skeptic transcript for one claim, round by round. */
export function DebateView({ result }: { result: ClaimResult }) {
  const { turns, stop_reason, rounds_completed } = result.debate
  if (!turns.length)
    return (
      <p className="rounded-xl bg-stone-50 px-4 py-3 text-stone-600">
        No debate was recorded for this claim.{result.error && ` The check failed: ${result.error}`}
      </p>
    )

  const groups = new Map<string, DebateTurnRecord[]>()
  ;[...turns]
    .sort((a, b) => a.round - b.round || PHASE_ORDER[a.phase] - PHASE_ORDER[b.phase])
    .forEach((t) => {
      const key = `${t.round}:${t.phase}`
      groups.set(key, [...(groups.get(key) ?? []), t])
    })
  const conceder = turns.find((t) => t.concede)
  const searchedUpTo = stop_reason === 'concede' ? rounds_completed : Infinity

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-stone-600">
        {(['supporter', 'skeptic'] as const).map((side) => (
          <span key={side} className="inline-flex items-center gap-1.5">
            <span className={cx('size-2.5 rounded-full', SIDE_INFO[side].dot)} aria-hidden />
            <strong className="font-semibold text-stone-800">{SIDE_INFO[side].label}</strong> {SIDE_INFO[side].role}
          </span>
        ))}
      </div>

      {[...groups.entries()].map(([key, group]) => {
        const { round, phase } = group[0]
        return (
          <section key={key}>
            <h4 className="mb-2 text-sm font-semibold text-stone-700">
              {phase === 'closing' ? '' : `Round ${round} · `}
              {PHASE_TITLE[phase]}
            </h4>
            <div className="grid gap-3 md:grid-cols-2">
              {(['supporter', 'skeptic'] as const).map((side) => {
                const turn = group.find((t) => t.side === side)
                return turn ? (
                  <TurnCard key={side} turn={turn} searched={turn.phase !== 'closing' && turn.round <= searchedUpTo} />
                ) : (
                  <div key={side} className="hidden md:block" />
                )
              })}
            </div>
          </section>
        )
      })}

      <p className="flex items-start gap-2 rounded-xl bg-stone-100 px-4 py-3 text-sm text-stone-700">
        <Flag className="mt-0.5 size-4 shrink-0" aria-hidden />
        <span>
          {conceder && stop_reason === 'concede'
            ? `The ${SIDE_INFO[conceder.side].label.toLowerCase()} gave up in round ${conceder.round}, so the debate ended early.`
            : STOP_REASON[stop_reason]}{' '}
          {plural(rounds_completed, 'search round')} completed · {plural(result.debate.evidence.length, 'quote')} found.
        </span>
      </p>
    </div>
  )
}

function TurnCard({ turn, searched }: { turn: DebateTurnRecord; searched: boolean }) {
  const side = SIDE_INFO[turn.side]
  return (
    <article className={cx('rounded-xl border p-4', side.panel)}>
      <header className="mb-2 flex items-center gap-2">
        <span className={cx('size-2.5 rounded-full', side.dot)} aria-hidden />
        <span className={cx('font-semibold', side.text)}>{side.label}</span>
        {turn.concede && <Pill className="bg-stone-800 text-white ring-stone-800">Gave up</Pill>}
      </header>
      <p className="leading-relaxed text-stone-800">
        <RichText text={turn.argument} />
      </p>

      {turn.targets.length > 0 && (
        <p className="mt-2 flex flex-wrap items-center gap-1 text-sm text-stone-600">
          <Crosshair className="size-3.5" aria-hidden /> Challenges
          {turn.targets.map((id) => (
            <EvidenceChip key={id} id={id} />
          ))}
        </p>
      )}

      {turn.queries.length > 0 && (
        <ul className="mt-3 space-y-1.5 border-t border-black/5 pt-3">
          {turn.queries.map((q) => {
            const tool = toolInfo(q.tool)
            return (
              <li key={q.query} className="flex items-start gap-2 text-sm" title={q.purpose}>
                <tool.icon className="mt-0.5 size-4 shrink-0 text-stone-500" aria-label={tool.label} />
                <span className="min-w-0">
                  <span className="font-medium text-stone-800">“{q.query}”</span>
                  <span className="block text-stone-500">{q.purpose}</span>
                </span>
              </li>
            )
          })}
          <li className="flex items-center gap-2 pt-1 text-xs text-stone-500">
            <Search className="size-3.5" aria-hidden />
            {searched ? `${plural(turn.n_evidence_found, 'quote')} kept from these searches` : 'Not searched: the debate ended first'}
          </li>
        </ul>
      )}
    </article>
  )
}
