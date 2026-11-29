import { CircleCheck, CircleX, FileText, Gauge, Link2, ListChecks, ShieldCheck } from 'lucide-react'
import { useState } from 'react'
import { api } from '../api/client'
import type { CheckRun, CitationProblem, CrossClaimLink } from '../api/types'
import { cx } from '../lib/cx'
import { formatClock, formatDateTime, formatDuration, formatNumber, plural } from '../lib/format'
import { BACKEND_LABEL } from '../lib/labels'
import { deriveProgress, type FeedItem } from '../lib/progress'
import { EvidenceChip, RichText } from './Evidence'
import { Card, Disclosure, Spinner } from './ui'

const LINK_KIND: Record<string, string> = {
  shared_evidence: 'Shared evidence',
  contradiction: 'Contradiction',
  dependency: 'One depends on the other',
  other: 'Link',
}

/** Links the Main Judge found between claims. */
export function CrossClaimLinks({ links, claimNumber }: { links: CrossClaimLink[]; claimNumber: Map<string, number> }) {
  if (!links.length) return null
  return (
    <Card className="p-5 sm:p-6">
      <h2 className="font-display mb-3 flex items-center gap-2 text-lg font-semibold text-stone-900">
        <Link2 className="size-5 text-stone-500" aria-hidden /> How the claims connect
      </h2>
      <ul className="space-y-3">
        {links.map((link, i) => (
          <li key={i} className="rounded-xl bg-stone-50 px-4 py-3">
            <p className="text-sm font-semibold text-stone-600">
              {LINK_KIND[link.kind] ?? link.kind} · claims {link.claim_ids.map((id) => claimNumber.get(id) ?? '?').join(' and ')}
              {link.evidence_ids.length > 0 && (
                <span className="ml-1.5 font-normal">
                  {link.evidence_ids.map((id) => (
                    <EvidenceChip key={id} id={id} />
                  ))}
                </span>
              )}
            </p>
            <p className="mt-1 text-stone-800">
              <RichText text={link.note} />
            </p>
          </li>
        ))}
      </ul>
    </Card>
  )
}

const PROBLEM: Record<CitationProblem, string> = {
  unknown_id: 'cites a quote that does not exist',
  wrong_claim: "cites another claim's quote",
  not_verbatim: 'quote not found word for word in the page',
  no_citation: 'verdict with no quote behind it',
  quote_not_at_url: 'quote not on the live page',
  url_unreachable: 'page could not be opened',
}

/** For fact-checkers: the full report, quality checks, run stats and the activity log. */
export function RunDetails({ run }: { run: CheckRun }) {
  const result = run.result!
  const { report, citations, gate, review } = result
  const stats = run.stats
  const [feed, setFeed] = useState<FeedItem[] | null>(null)
  const [feedError, setFeedError] = useState<string | null>(null)

  const loadFeed = () => {
    if (feed) return
    api
      .listEvents(run.id)
      .then((events) => setFeed(deriveProgress(events, run.claims).feed))
      .catch((e: unknown) => setFeedError(String(e)))
  }

  return (
    <Card className="divide-y divide-stone-100 px-4 py-2 sm:px-5">
      <Disclosure
        icon={FileText}
        title="Full report"
        subtitle={report.written_by === 'llm' ? 'Written by the Writer agent, with a citation for every fact' : "Built from the judges' own reasoning"}
        className="py-2"
      >
        <div className="space-y-4 pb-2 pl-8">
          {report.full_report.split(/\n{2,}/).map((para, i) => {
            const [first, ...rest] = para.split('\n')
            return (
              <div key={i}>
                <p className={rest.length ? 'font-semibold text-stone-800' : 'leading-relaxed text-stone-700'}>
                  <RichText text={first} />
                </p>
                {rest.map((line, j) => (
                  <p key={j} className="leading-relaxed text-stone-700">
                    <RichText text={line} />
                  </p>
                ))}
              </div>
            )
          })}
        </div>
      </Disclosure>

      <Disclosure
        icon={ShieldCheck}
        title="Quality checks"
        subtitle={`Citations: ${citations.passed ? 'passed' : 'failed'} · Gate: ${gate.deliver ? 'no review needed' : 'held for review'}`}
        className="py-2"
      >
        <div className="space-y-4 pb-2 pl-8">
          <div>
            <p className="flex items-center gap-2 font-semibold text-stone-800">
              {citations.passed ? <CircleCheck className="size-4.5 text-emerald-600" aria-hidden /> : <CircleX className="size-4.5 text-rose-600" aria-hidden />}
              Citation check {citations.passed ? 'passed' : 'failed'}
            </p>
            <p className="text-stone-600">
              {plural(citations.n_cited, 'cited quote')} compared with the page text the pipeline read{citations.refetched && ' and with the live pages'}. This does not check whether a source is right.
            </p>
            {citations.issues.length > 0 && (
              <ul className="mt-2 space-y-1 text-sm">
                {citations.issues.map((issue, i) => (
                  <li key={i} className={issue.blocking ? 'text-rose-800' : 'text-stone-600'}>
                    {issue.blocking ? 'Blocking' : 'Note'}: {issue.where} {PROBLEM[issue.problem]} ({issue.evidence_id})
                  </li>
                ))}
              </ul>
            )}
          </div>
          <div>
            <p className="font-semibold text-stone-800">Gate</p>
            {gate.reasons.length ? (
              <ul className="list-disc pl-5 text-stone-700">
                {gate.reasons.map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
            ) : (
              <p className="text-stone-600">Every claim was confident enough and every citation checked out, so no review was needed.</p>
            )}
          </div>
          {review && (
            <div>
              <p className="font-semibold text-stone-800">Human review</p>
              <p className="text-stone-700">
                {review.reviewer} chose to <strong>{review.action}</strong>
                {Object.keys(review.labels).length > 0 && ` and changed ${plural(Object.keys(review.labels).length, 'label')}`}.
                {review.note && ` “${review.note}”`}
              </p>
            </div>
          )}
        </div>
      </Disclosure>

      {stats && (
        <Disclosure
          icon={Gauge}
          title="Run stats"
          subtitle={`${formatDuration(stats.seconds)} · ${formatNumber(stats.tokens)} tokens · ${plural(stats.llm_calls, 'AI call')}`}
          className="py-2"
        >
          <dl className="grid grid-cols-1 gap-x-6 gap-y-2 pb-2 pl-8 text-sm sm:grid-cols-2">
            <Stat label="Time" value={formatDuration(stats.seconds)} />
            <Stat label="Model" value={stats.model} />
            <Stat label="Tokens" value={`${formatNumber(stats.tokens)} (${formatNumber(stats.input_tokens)} in, ${formatNumber(stats.output_tokens)} out)`} />
            <Stat label="AI calls" value={formatNumber(stats.llm_calls)} />
            <Stat label="Searches" value={formatNumber(stats.searches)} />
            <Stat label="Search backends" value={stats.search_backends.map((b) => BACKEND_LABEL[b] ?? b).join(', ') || 'none'} />
            {result.claim_results.map((r, i) => (
              <Stat key={r.claim.claim_id} label={`Claim ${i + 1}`} value={`${formatDuration(r.seconds)} · ${formatNumber(r.tokens)} tokens`} />
            ))}
            <Stat label="Started" value={formatDateTime(run.created_at)} />
            <Stat label="Run id" value={run.id} mono />
            <Stat label="Post id" value={run.post.post_id} mono />
          </dl>
        </Disclosure>
      )}

      <Disclosure icon={ListChecks} title="Activity log" subtitle="Every step the pipeline took, in order" onOpen={loadFeed} className="py-2">
        <div className="pb-2 pl-8">
          {feedError ? (
            <p className="text-rose-700">Could not load the log: {feedError}</p>
          ) : !feed ? (
            <Spinner />
          ) : (
            <ol className="space-y-1 text-sm">
              {feed.map((item) => (
                <li key={item.key} className="flex gap-3">
                  <span className="w-10 shrink-0 font-mono text-xs leading-5 text-stone-400 tabular-nums">{formatClock(item.seconds)}</span>
                  <span className={cx('text-stone-700', item.tone === 'warn' && 'text-amber-800')}>{item.text}</span>
                </li>
              ))}
            </ol>
          )}
        </div>
      </Disclosure>
    </Card>
  )
}

function Stat({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex gap-2">
      <dt className="w-32 shrink-0 text-stone-500">{label}</dt>
      <dd className={cx('min-w-0 break-words text-stone-800', mono && 'font-mono text-xs leading-5')}>{value}</dd>
    </div>
  )
}
