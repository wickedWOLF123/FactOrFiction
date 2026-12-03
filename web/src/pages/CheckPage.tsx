import { ArrowLeft, Ban, CircleMinus, History, TriangleAlert, UserCheck } from 'lucide-react'
import { useMemo } from 'react'
import { Link, useParams } from 'react-router'
import type { CheckRun, Label } from '../api/types'
import { USE_MOCK } from '../api/client'
import { ClaimCard } from '../components/ClaimCard'
import { ComparePanel } from '../components/ComparePanel'
import { MediaNotes } from '../components/MediaNotes'
import { claimSource } from '../lib/media'
import { StatusBadge } from '../components/LabelBadge'
import { PostText } from '../components/PostText'
import { ProgressPanel } from '../components/ProgressPanel'
import { ReviewPanel } from '../components/ReviewPanel'
import { CrossClaimLinks, RunDetails } from '../components/RunDetails'
import { ButtonLink, ErrorNote, SectionTitle, Spinner } from '../components/ui'
import { VerdictHero } from '../components/VerdictHero'
import { useCheck } from '../hooks/useCheck'
import { indexEvidence } from '../lib/evidence'
import { EvidenceContext } from '../lib/evidenceContext'
import { formatDate, formatDateTime } from '../lib/format'

export function CheckPage() {
  const { id = '' } = useParams()
  const { run, events, error, update } = useCheck(id)

  if (error)
    return (
      <div className="space-y-4">
        <ErrorNote>Could not load this check: {error}</ErrorNote>
        <Link to="/" className="font-semibold text-indigo-700 hover:underline">
          Check a new message
        </Link>
      </div>
    )
  if (!run)
    return (
      <div className="flex items-center gap-3 py-20 text-stone-600" role="status">
        <Spinner /> Loading…
      </div>
    )

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3 text-sm text-stone-500">
        <Link to="/history" className="inline-flex items-center gap-1 font-semibold text-stone-600 hover:text-stone-900">
          <ArrowLeft className="size-4" aria-hidden /> All checks
        </Link>
        <span aria-hidden>·</span>
        <span>{formatDateTime(run.created_at)}</span>
        <StatusBadge status={run.status} />
      </div>

      {run.status === 'failed' ? (
        <>
          <Failed run={run} />
          <PostText post={run.post} claims={run.claims} />
          <MediaNotes runId={run.id} items={run.post.media ?? []} notes={[]} />
        </>
      ) : run.status === 'running' || !run.result ? (
        <>
          <ProgressPanel run={run} events={events} />
          <PostText post={run.post} claims={run.claims} />
          <MediaNotes runId={run.id} items={run.post.media ?? []} notes={[]} />
        </>
      ) : (
        <Result run={run} onReviewed={update} />
      )}
    </div>
  )
}

/** No answer, and why: never shown as "Couldn't verify", because nothing was really checked. */
function Failed({ run }: { run: CheckRun }) {
  return (
    <section className="rounded-3xl border border-rose-200 bg-rose-50 p-6 sm:p-8" role="alert">
      <h1 className="font-display flex items-center gap-3 text-2xl font-bold text-stone-900">
        <TriangleAlert className="size-7 text-rose-600" aria-hidden /> This message was not checked
      </h1>
      <p className="mt-3 text-lg text-stone-800">{run.error ?? 'The check stopped because of an unexpected error.'}</p>
      <p className="mt-1 text-stone-600">This says nothing about whether the message is true or false.</p>
      <ButtonLink to="/" variant="primary" className="mt-5">
        Try again
      </ButtonLink>
    </section>
  )
}

function Result({ run, onReviewed }: { run: CheckRun; onReviewed: (run: CheckRun) => void }) {
  const result = run.result!
  const index = useMemo(() => indexEvidence(result.claim_results), [result])
  const finals = new Map(result.verdict.claims.map((c) => [c.claim_id, c]))
  const results = new Map(result.claim_results.map((r) => [r.claim.claim_id, r]))
  const labels = new Map<string, Label>(result.verdict.claims.map((c) => [c.claim_id, c.label]))
  const claimNumber = new Map(result.report.claim_rows.map((r, i) => [r.claim_id, i + 1]))
  const review = result.review

  return (
    <EvidenceContext.Provider value={index}>
      <div className="space-y-6">
        {run.recorded_at && (
          <p className="flex items-start gap-3 rounded-2xl border border-amber-200 bg-amber-50 px-5 py-3 text-amber-950">
            <History className="mt-0.5 size-5 shrink-0 text-amber-600" aria-hidden />
            <span>
              <strong className="font-semibold">Recorded example.</strong> This is a real check from {formatDate(run.recorded_at)},{' '}
              {result.review ? 'changed only by your demo review' : 'shown as the pipeline produced it, mistakes included'}. Nothing was
              searched just now.
            </span>
          </p>
        )}
        {run.problems.length > 0 && (
          <div className="rounded-2xl border border-amber-200 bg-amber-50 px-5 py-3 text-amber-950">
            <p className="flex items-center gap-2 font-semibold">
              <TriangleAlert className="size-5 shrink-0 text-amber-600" aria-hidden /> Some steps failed, so this answer may be weaker than usual
            </p>
            <ul className="mt-1 list-disc pl-12">
              {run.problems.map((p) => (
                <li key={p}>{p}</li>
              ))}
            </ul>
          </div>
        )}
        {run.status === 'needs_review' && <ReviewPanel run={run} onReviewed={onReviewed} />}

        {run.status === 'rejected' && (
          <p className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 px-5 py-4 text-rose-900">
            <Ban className="mt-0.5 size-5 shrink-0" aria-hidden />
            <span>
              <strong className="font-semibold">A fact-checker rejected this answer, so it was not sent.</strong>
              {review?.note && <span className="block">“{review.note}” ({review.reviewer})</span>}
            </span>
          </p>
        )}
        {run.status === 'delivered_after_review' && review && (
          <p className="flex items-start gap-3 rounded-2xl border border-emerald-200 bg-emerald-50 px-5 py-3 text-emerald-900">
            <UserCheck className="mt-0.5 size-5 shrink-0" aria-hidden />
            <span>
              Checked by a person ({review.reviewer}) before sending
              {review.action === 'edit' ? ', who changed some labels' : ''}.{review.note && ` “${review.note}”`}
            </span>
          </p>
        )}

        <VerdictHero run={run} />
        <PostText post={run.post} claims={result.claims} labels={labels} />
        <MediaNotes runId={run.id} items={run.post.media ?? []} notes={result.media_notes ?? []} />

        {result.report.claim_rows.length > 0 && (
          <section aria-labelledby="claims">
            <SectionTitle>
              <span id="claims">Claim by claim</span>
            </SectionTitle>
            <div className="space-y-4">
              {result.report.claim_rows.map((row, i) => (
                <ClaimCard
                  key={row.claim_id}
                  n={i + 1}
                  row={row}
                  final={finals.get(row.claim_id)}
                  result={results.get(row.claim_id)}
                  source={results.get(row.claim_id) && claimSource(results.get(row.claim_id)!.claim, run.post, result.media_notes)}
                />
              ))}
            </div>
          </section>
        )}

        {result.skipped.length > 0 && (
          <section className="rounded-2xl border border-stone-200 bg-white px-5 py-4">
            <h2 className="mb-1 flex items-center gap-2 font-semibold text-stone-700">
              <CircleMinus className="size-4.5 text-stone-400" aria-hidden /> Not checked
            </h2>
            <ul className="space-y-0.5 text-stone-600">
              {result.skipped.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          </section>
        )}

        <CrossClaimLinks links={result.verdict.cross_claim} claimNumber={claimNumber} />

        {result.claims.length > 0 && (run.baseline || !USE_MOCK) && <ComparePanel run={run} onStarted={onReviewed} />}

        <section aria-labelledby="details">
          <SectionTitle>
            <span id="details">For fact-checkers</span>
          </SectionTitle>
          <RunDetails run={run} />
        </section>

      </div>
    </EvidenceContext.Provider>
  )
}
