import { Gavel, Scale, TriangleAlert, UserCheck } from 'lucide-react'
import { LABELS, type ClaimResult, type FinalClaimVerdict, type StrongerSide } from '../api/types'
import { cx } from '../lib/cx'
import { LABEL_INFO, TONE } from '../lib/labels'
import { EvidenceCard, RichText } from './Evidence'
import { LabelBadge } from './LabelBadge'

const STRONGER: Record<StrongerSide, string> = {
  supporter: 'the supporter',
  skeptic: 'the skeptic',
  both: 'both sides (strong evidence each way)',
  neither: 'neither side (no relevant, reliable evidence)',
}

const DECIDED_BY: Record<FinalClaimVerdict['decided_by'], string> = {
  llm: 'Decided by the Main Judge after comparing all claims.',
  rule: 'Decided by rule: no evidence was found anywhere, so no AI call was made.',
  fallback: "The Main Judge call failed, so the sub-judge's verdict stands.",
  human: 'Set by a human reviewer.',
}

/** The Sub-judge's first verdict (weights, its reading of each quote) and the Main Judge's call. */
export function JudgeView({ result, final }: { result: ClaimResult; final?: FinalClaimVerdict }) {
  const v = result.sub_verdict
  const reviews = new Map(v.evidence_review.map((r) => [r.evidence_id, r]))
  return (
    <div className="space-y-5">
      <section className="rounded-xl border border-stone-200 p-4">
        <header className="mb-3 flex flex-wrap items-center gap-2">
          <Scale className="size-5 text-stone-500" aria-hidden />
          <h4 className="font-semibold text-stone-800">First verdict: the sub-judge</h4>
          <LabelBadge label={v.top_label} size="sm" />
        </header>
        {v.decided_by === 'rule' ? (
          <p className="text-stone-700">Decided by rule: no evidence was found, so no AI call was made.</p>
        ) : (
          <>
            <Weights weights={v.weights} top={v.top_label} />
            <p className="mt-3 text-stone-700">
              Stronger evidence: <strong className="font-semibold">{STRONGER[v.stronger_side]}</strong>.
            </p>
            <p className="mt-1 leading-relaxed text-stone-800">
              <RichText text={v.reasoning} />
            </p>
            {v.side_label_mismatch && (
              <p className="mt-2 flex items-start gap-2 text-sm text-amber-800">
                <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
                The side it called stronger does not match its top label (a check for the judge leaning on neutral labels).
              </p>
            )}
          </>
        )}
      </section>

      {final && (
        <section className="rounded-xl border border-stone-200 p-4">
          <header className="mb-2 flex flex-wrap items-center gap-2">
            {final.decided_by === 'human' ? (
              <UserCheck className="size-5 text-stone-500" aria-hidden />
            ) : (
              <Gavel className="size-5 text-stone-500" aria-hidden />
            )}
            <h4 className="font-semibold text-stone-800">Final verdict: the main judge</h4>
            <LabelBadge label={final.label} size="sm" />
            <span className="text-sm text-stone-600">{final.confidence}% sure</span>
          </header>
          {final.overrode_sub_judge && (
            <p className="mb-2 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900">
              Changed the sub-judge’s label from <strong>{LABEL_INFO[final.sub_judge_label].short}</strong> to{' '}
              <strong>{LABEL_INFO[final.label].short}</strong>.
            </p>
          )}
          <p className="leading-relaxed text-stone-800">
            <RichText text={final.reasoning} />
          </p>
          <p className="mt-2 text-sm text-stone-500">{DECIDED_BY[final.decided_by]}</p>
        </section>
      )}

      {result.debate.evidence.length > 0 && (
        <section>
          <h4 className="mb-2 text-sm font-semibold text-stone-700">How the sub-judge read each quote</h4>
          <div className="space-y-3">
            {result.debate.evidence.map((e) => (
              <EvidenceCard key={e.evidence_id} id={e.evidence_id} review={reviews.get(e.evidence_id)} />
            ))}
          </div>
        </section>
      )}
    </div>
  )
}

function Weights({ weights, top }: { weights: Record<(typeof LABELS)[number], number>; top: string }) {
  return (
    <div className="space-y-1.5" role="list" aria-label="How the sub-judge spread 100 points over the four labels">
      {LABELS.map((label) => {
        const info = LABEL_INFO[label]
        return (
          <div key={label} role="listitem" className="grid grid-cols-[7.5rem_1fr_2.5rem] items-center gap-3 text-sm">
            <span className={cx('truncate', label === top ? 'font-semibold text-stone-900' : 'text-stone-600')}>{info.short}</span>
            <span className="h-2.5 overflow-hidden rounded-full bg-stone-100">
              <span className={cx('block h-full rounded-full', TONE[info.tone].bar)} style={{ width: `${weights[label]}%` }} />
            </span>
            <span className="text-right text-stone-700 tabular-nums">{weights[label]}</span>
          </div>
        )
      })}
    </div>
  )
}
