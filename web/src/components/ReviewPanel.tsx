import { Ban, Check, ClipboardCheck, Send, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import { api } from '../api/client'
import { LABELS, type CheckRun, type Label, type ReviewAction, type ReviewRequest } from '../api/types'
import { LABEL_INFO } from '../lib/labels'
import { LabelBadge } from './LabelBadge'
import { RichText } from './Evidence'
import { Button, Card, ErrorNote } from './ui'

const REVIEWER_KEY = 'isthisreal.reviewer'

function requestFor(run: CheckRun): ReviewRequest | null {
  if (run.review_request) return run.review_request
  const result = run.result
  if (!result) return null
  return {
    reasons: result.gate.reasons,
    post: run.post.text,
    overall_label: result.report.overall_label,
    plain_answer: result.report.headline,
    claims: result.verdict.claims.map((c) => ({
      claim_id: c.claim_id,
      claim: c.claim_text,
      label: c.label,
      confidence: c.confidence,
      reasoning: c.reasoning,
    })),
  }
}

/** The human_review step: approve the draft, fix labels, or reject it. */
export function ReviewPanel({ run, onReviewed }: { run: CheckRun; onReviewed: (run: CheckRun) => void }) {
  const request = requestFor(run)
  const [labels, setLabels] = useState<Record<string, Label>>({})
  const [note, setNote] = useState('')
  const [reviewer, setReviewer] = useState(() => localStorage.getItem(REVIEWER_KEY) ?? '')
  const [busy, setBusy] = useState<ReviewAction | null>(null)
  const [confirmReject, setConfirmReject] = useState(false)
  const [error, setError] = useState<string | null>(null)
  if (!request) return null

  const changes = Object.fromEntries(
    Object.entries(labels).filter(([id, label]) => request.claims.find((c) => c.claim_id === id)?.label !== label),
  )
  const nChanges = Object.keys(changes).length

  const submit = async (action: ReviewAction) => {
    setBusy(action)
    setError(null)
    const name = reviewer.trim() || 'reviewer'
    localStorage.setItem(REVIEWER_KEY, reviewer.trim())
    try {
      const updated = await api.submitReview(run.id, {
        action,
        labels: action === 'edit' ? changes : {},
        note: note.trim(),
        reviewer: name,
      })
      onReviewed(updated)
      setBusy(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setBusy(null)
    }
  }

  return (
    <Card className="border-amber-300 p-5 ring-4 ring-amber-100 sm:p-6">
      <h2 className="font-display flex items-center gap-2 text-xl font-semibold text-stone-900">
        <ClipboardCheck className="size-6 text-amber-600" aria-hidden /> Review this answer before it is sent
      </h2>
      <p className="mt-1 text-stone-600">
        The final safety check held this answer back. Look at the claims below, then send it as it is, fix the labels, or reject it.
      </p>

      <ul className="mt-4 space-y-1.5">
        {request.reasons.map((reason) => (
          <li key={reason} className="flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2 text-amber-950">
            <TriangleAlert className="mt-0.5 size-4 shrink-0 text-amber-600" aria-hidden />
            {reason}
          </li>
        ))}
      </ul>

      <div className="mt-5 space-y-3">
        {request.claims.map((c, i) => {
          const chosen = labels[c.claim_id] ?? c.label
          const changed = chosen !== c.label
          return (
            <div key={c.claim_id} className="rounded-xl border border-stone-200 p-4">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm font-bold text-stone-500">Claim {i + 1}</span>
                <LabelBadge label={c.label} size="sm" />
                <span className="text-sm text-stone-500">{c.confidence}% sure</span>
              </div>
              <p className="mt-1.5 font-semibold text-stone-900">{c.claim}</p>
              <p className="mt-1 text-sm leading-relaxed text-stone-600">
                <RichText text={c.reasoning} />
              </p>
              <label className="mt-3 flex flex-wrap items-center gap-2 text-sm">
                <span className="font-medium text-stone-700">Label to send:</span>
                <select
                  value={chosen}
                  onChange={(e) => setLabels({ ...labels, [c.claim_id]: e.target.value as Label })}
                  className="rounded-lg border border-stone-300 bg-white px-2.5 py-1.5 text-stone-900"
                >
                  {LABELS.map((l) => (
                    <option key={l} value={l}>
                      {LABEL_INFO[l].short} ({l})
                    </option>
                  ))}
                </select>
                {changed && <span className="font-medium text-indigo-700">changed from {LABEL_INFO[c.label].short}</span>}
              </label>
            </div>
          )
        })}
      </div>

      <div className="mt-5 grid gap-4 sm:grid-cols-[1fr_14rem]">
        <label className="block">
          <span className="text-sm font-medium text-stone-700">Note (optional, shown in the run details)</span>
          <textarea
            value={note}
            onChange={(e) => setNote(e.target.value)}
            rows={2}
            className="mt-1 block w-full rounded-xl border border-stone-300 px-3 py-2"
            placeholder="Why you approved, changed or rejected it"
          />
        </label>
        <label className="block">
          <span className="text-sm font-medium text-stone-700">Your name</span>
          <input
            value={reviewer}
            onChange={(e) => setReviewer(e.target.value)}
            className="mt-1 block w-full rounded-xl border border-stone-300 px-3 py-2"
            placeholder="reviewer"
            autoComplete="name"
          />
        </label>
      </div>

      {error && (
        <div className="mt-4">
          <ErrorNote>Could not send the review: {error}</ErrorNote>
        </div>
      )}

      <div className="mt-5 flex flex-wrap items-center gap-3">
        {nChanges > 0 ? (
          <Button variant="primary" icon={Send} loading={busy === 'edit'} disabled={!!busy} onClick={() => submit('edit')}>
            Send with my {nChanges === 1 ? 'change' : `${nChanges} changes`}
          </Button>
        ) : (
          <Button variant="success" icon={Check} loading={busy === 'approve'} disabled={!!busy} onClick={() => submit('approve')}>
            Approve and send
          </Button>
        )}
        {confirmReject ? (
          <>
            <Button variant="danger" icon={Ban} loading={busy === 'reject'} disabled={!!busy} onClick={() => submit('reject')}>
              Yes, reject it
            </Button>
            <Button variant="ghost" disabled={!!busy} onClick={() => setConfirmReject(false)}>
              Cancel
            </Button>
          </>
        ) : (
          <Button variant="danger" icon={Ban} disabled={!!busy} onClick={() => setConfirmReject(true)}>
            Reject
          </Button>
        )}
        {nChanges > 0 && !confirmReject && (
          <Button variant="ghost" disabled={!!busy} onClick={() => setLabels({})}>
            Undo changes
          </Button>
        )}
      </div>
      {confirmReject && <p className="mt-2 text-sm text-stone-600">A rejected answer is never sent; it stays in the history marked Rejected.</p>}
    </Card>
  )
}
