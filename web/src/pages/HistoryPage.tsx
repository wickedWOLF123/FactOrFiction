import { History, RotateCcw, Search } from 'lucide-react'
import { useState } from 'react'
import { CHECKS_CHANGED, USE_MOCK } from '../api/client'
import { resetDemo } from '../api/mock'
import type { CheckSummary } from '../api/types'
import { RunListItem } from '../components/RunListItem'
import { Button, ButtonLink, EmptyState, ErrorNote, Spinner, Tabs } from '../components/ui'
import { useChecks } from '../hooks/useChecks'

type Filter = 'all' | 'review' | 'sent' | 'stopped'

const FILTERS: Record<Filter, (r: CheckSummary) => boolean> = {
  all: () => true,
  review: (r) => r.status === 'needs_review',
  sent: (r) => r.status === 'delivered' || r.status === 'delivered_after_review',
  stopped: (r) => r.status === 'rejected' || r.status === 'failed',
}

export function HistoryPage() {
  const { runs, error } = useChecks()
  const [filter, setFilter] = useState<Filter>('all')
  const [query, setQuery] = useState('')
  const q = query.trim().toLowerCase()
  const shown = (runs ?? []).filter(FILTERS[filter]).filter((r) => !q || r.post.text.toLowerCase().includes(q))
  const count = (f: Filter) => (runs ?? []).filter(FILTERS[f]).length

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="font-display text-3xl font-bold text-stone-900">History</h1>
          <p className="mt-2 text-stone-600">Every message checked so far, newest first.</p>
        </div>
        {USE_MOCK && (
          <Button
            size="sm"
            variant="ghost"
            icon={RotateCcw}
            onClick={() => {
              void resetDemo().then(() => window.dispatchEvent(new Event(CHECKS_CHANGED)))
            }}
          >
            Reset demo data
          </Button>
        )}
      </header>

      <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
        <div className="sm:w-96">
          <Tabs<Filter>
            label="Filter checks"
            value={filter}
            onChange={setFilter}
            tabs={[
              { key: 'all', label: 'All', count: count('all') },
              { key: 'review', label: 'Needs review', count: count('review') },
              { key: 'sent', label: 'Sent', count: count('sent') },
              { key: 'stopped', label: 'Not sent', count: count('stopped') },
            ]}
          />
        </div>
        <label className="relative flex-1">
          <span className="sr-only">Search messages</span>
          <Search className="pointer-events-none absolute top-1/2 left-3 size-4.5 -translate-y-1/2 text-stone-400" aria-hidden />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search messages"
            className="w-full rounded-xl border border-stone-300 bg-white py-2 pr-3 pl-9"
          />
        </label>
      </div>

      {error && <ErrorNote>Could not load the history: {error}</ErrorNote>}
      {!runs && !error && <Spinner />}
      {runs && shown.length === 0 && (
        <EmptyState
          icon={History}
          title={runs.length ? 'No checks match' : 'No checks yet'}
          action={!runs.length && <ButtonLink to="/" variant="primary">Check a message</ButtonLink>}
        >
          {runs.length ? 'Try another filter or search.' : 'Messages you check will show up here.'}
        </EmptyState>
      )}
      {shown.length > 0 && (
        <ul className="space-y-3">
          {shown.map((run) => (
            <RunListItem key={run.id} run={run} />
          ))}
        </ul>
      )}
    </div>
  )
}
