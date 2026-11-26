import { ChevronRight, TriangleAlert } from 'lucide-react'
import { Link } from 'react-router'
import type { CheckRun } from '../api/types'
import { plural, timeAgo } from '../lib/format'
import { LabelBadge, StatusBadge } from './LabelBadge'
import { Spinner } from './ui'

/** One check in a list (History, Review queue, recent checks). */
export function RunListItem({ run, showReasons = false }: { run: CheckRun; showReasons?: boolean }) {
  const label = run.result?.report.overall_label
  const nClaims = run.result?.claims.length ?? run.claims.length
  const reasons = run.review_request?.reasons ?? run.result?.gate.reasons ?? []
  return (
    <li>
      <Link
        to={`/checks/${run.id}`}
        className="group flex items-start gap-3 rounded-2xl border border-stone-200 bg-white p-4 shadow-sm shadow-stone-200/40 transition hover:border-indigo-300 hover:shadow-md"
      >
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            {run.status === 'running' ? (
              <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-indigo-700">
                <Spinner className="size-4 text-indigo-600" /> Checking…
              </span>
            ) : (
              label && <LabelBadge label={label} size="sm" />
            )}
            {run.status !== 'delivered' && run.status !== 'running' && <StatusBadge status={run.status} />}
            <span className="ml-auto text-sm text-stone-500">{timeAgo(run.created_at)}</span>
          </div>
          <p className="mt-2 line-clamp-2 text-stone-800">{run.post.text}</p>
          <p className="mt-1 text-sm text-stone-500">
            {run.status === 'running' ? 'In progress' : nClaims ? plural(nClaims, 'claim') : 'No checkable claims'}
            {run.post.claim_date && ` · posted ${run.post.claim_date}`}
          </p>
          {showReasons && reasons.length > 0 && (
            <ul className="mt-2 space-y-1">
              {reasons.map((r) => (
                <li key={r} className="flex items-start gap-1.5 text-sm text-amber-900">
                  <TriangleAlert className="mt-0.5 size-3.5 shrink-0 text-amber-600" aria-hidden /> {r}
                </li>
              ))}
            </ul>
          )}
        </div>
        <ChevronRight className="mt-1 size-5 shrink-0 text-stone-300 transition group-hover:translate-x-0.5 group-hover:text-indigo-500" aria-hidden />
      </Link>
    </li>
  )
}
