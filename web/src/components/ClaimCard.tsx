import { TriangleAlert, UserCheck } from 'lucide-react'
import { useState } from 'react'
import type { ClaimResult, FinalClaimVerdict, ReportClaimRow } from '../api/types'
import { LABEL_INFO, STANCE_INFO, TONE } from '../lib/labels'
import { plural } from '../lib/format'
import { DebateView } from './DebateView'
import { EvidenceCard, RichText } from './Evidence'
import { JudgeView } from './JudgeView'
import { LabelBadge } from './LabelBadge'
import { SOURCE_WORDS, type ClaimSource } from '../lib/media'
import { Card, Disclosure, Meter, Pill, Tabs } from './ui'

type Tab = 'debate' | 'judges' | 'evidence'

/** One claim: label, how sure, the plain reason, key sources, and "how we checked". */
export function ClaimCard({
  n,
  row,
  final,
  result,
  source,
}: {
  n: number
  row: ReportClaimRow
  final?: FinalClaimVerdict
  result?: ClaimResult
  /** Where the claim's words were found (null: not found word for word anywhere). */
  source?: ClaimSource | null
}) {
  const [tab, setTab] = useState<Tab>('debate')
  const tone = TONE[LABEL_INFO[row.label].tone]
  const evidence = result?.debate.evidence ?? []
  const keyIds = row.evidence_ids.slice(0, 2)
  const spanDiffers =
    result && result.claim.original_span.replace(/[.!?]+$/, '').toLowerCase() !== row.claim_text.replace(/[.!?]+$/, '').toLowerCase()

  return (
    <Card className="overflow-visible p-4 sm:p-6">
      <div className="flex items-start gap-4">
        <span className="hidden size-8 shrink-0 place-items-center rounded-full bg-stone-100 text-sm font-bold text-stone-700 sm:grid" aria-hidden>
          {n}
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
            <span className="text-sm font-bold text-stone-500 sm:sr-only">Claim {n}</span>
            <LabelBadge label={row.label} />
            {final && final.decided_by !== 'rule' && (
              <span className="flex items-center gap-2 text-sm text-stone-600">
                How sure
                <span className="w-20">
                  <Meter value={final.confidence} className={tone.bar} label="Confidence" />
                </span>
                <span className="font-semibold text-stone-800 tabular-nums">{final.confidence}%</span>
              </span>
            )}
          </div>

          <h3 className="mt-3 text-lg leading-snug font-semibold text-stone-900">{row.claim_text}</h3>
          {result && source && source !== 'post' ? (
            <p className="mt-1 text-sm text-stone-500">
              <Pill className="mr-1.5 bg-indigo-50 text-indigo-800 ring-indigo-600/20">from {source === 'image' ? 'the image' : 'the audio'}</Pill>
              From {SOURCE_WORDS[source]}: “{result.claim.original_span}”
            </p>
          ) : (
            spanDiffers && <p className="mt-1 text-sm text-stone-500">From the post: “{result.claim.original_span}”</p>
          )}
          <p className="mt-2 text-[1.05rem] leading-relaxed text-stone-700">
            <RichText text={row.reason} />
          </p>

          {final?.decided_by === 'human' && (
            <p className="mt-3 flex items-start gap-2 rounded-lg bg-emerald-50 px-3 py-2 text-sm text-emerald-900">
              <UserCheck className="mt-0.5 size-4 shrink-0" aria-hidden /> A fact-checker set this label.
            </p>
          )}
          {final?.overrode_sub_judge && final.decided_by !== 'human' && (
            <p className="mt-3 flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900">
              <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
              The main judge changed the first verdict from {LABEL_INFO[final.sub_judge_label].short} to {LABEL_INFO[final.label].short}.
            </p>
          )}
          {result?.error && (
            <p className="mt-3 flex items-start gap-2 rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-900">
              <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden /> This claim’s check failed, so it could not be verified.
            </p>
          )}

          {keyIds.length > 0 && (
            <div className="mt-4 space-y-3">
              <p className="text-sm font-semibold text-stone-600">{keyIds.length === 1 ? 'Key source' : 'Key sources'}</p>
              {keyIds.map((id) => (
                <EvidenceCard key={id} id={id} />
              ))}
            </div>
          )}

          {result && (
            <Disclosure
              className="mt-4 border-t border-stone-100 pt-2"
              title="How we checked this claim"
              subtitle={`The debate, the judges and all ${plural(evidence.length, 'quote')}`}
            >
              <Tabs<Tab>
                label="Details for this claim"
                value={tab}
                onChange={setTab}
                tabs={[
                  { key: 'debate', label: 'Debate' },
                  { key: 'judges', label: 'Judges' },
                  { key: 'evidence', label: 'All quotes', count: evidence.length },
                ]}
              />
              <div className="mt-4">
                {tab === 'debate' && <DebateView result={result} />}
                {tab === 'judges' && <JudgeView result={result} final={final} />}
                {tab === 'evidence' && <AllEvidence result={result} />}
              </div>
            </Disclosure>
          )}
        </div>
      </div>
    </Card>
  )
}

function AllEvidence({ result }: { result: ClaimResult }) {
  const evidence = result.debate.evidence
  if (!evidence.length) return <p className="text-stone-600">No quotes were found for this claim.</p>
  const counts = (['supports', 'refutes', 'context'] as const)
    .map((s) => [s, evidence.filter((e) => e.stance === s).length] as const)
    .filter(([, c]) => c > 0)
  return (
    <div className="space-y-3">
      <p className="text-sm text-stone-600">
        {counts.map(([s, c]) => `${c} ${STANCE_INFO[s].label.toLowerCase()}`).join(' · ')}
        <span className="text-stone-400"> (the Evidence Reader's labels)</span>
      </p>
      {evidence.map((e) => (
        <EvidenceCard key={e.evidence_id} id={e.evidence_id} />
      ))}
    </div>
  )
}
