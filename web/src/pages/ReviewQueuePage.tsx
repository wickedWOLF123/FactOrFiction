import { Inbox } from 'lucide-react'
import { RunListItem } from '../components/RunListItem'
import { ButtonLink, EmptyState, ErrorNote, Spinner } from '../components/ui'
import { useChecks } from '../hooks/useChecks'
import { BUDGETS } from '../lib/rules'

export function ReviewQueuePage() {
  const { runs, error } = useChecks()
  const waiting = runs?.filter((r) => r.status === 'needs_review') ?? []

  return (
    <div className="space-y-6">
      <header>
        <h1 className="font-display text-3xl font-bold text-stone-900">Review queue</h1>
        <p className="mt-2 max-w-2xl text-stone-600">
          Answers the final safety check held back. A check waits here when a claim is under {BUDGETS.minConfidence}% sure, when the
          main judge changed a sub-judge’s label, when a citation fails, or when a claim’s check broke. Nothing here is sent until a
          person approves it.
        </p>
      </header>

      {error && <ErrorNote>Could not load the queue: {error}</ErrorNote>}
      {!runs && !error && <Spinner />}
      {runs && waiting.length === 0 && (
        <EmptyState icon={Inbox} title="Nothing waiting for review" action={<ButtonLink to="/history">See all checks</ButtonLink>}>
          Every answer so far passed the safety check or has already been reviewed.
        </EmptyState>
      )}
      {waiting.length > 0 && (
        <ul className="space-y-3">
          {waiting.map((run) => (
            <RunListItem key={run.id} run={run} showReasons />
          ))}
        </ul>
      )}
    </div>
  )
}
