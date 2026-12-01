import { Circle, CircleCheck, CircleMinus, Hourglass } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import type { CheckRun, ProgressEvent } from '../api/types'
import { cx } from '../lib/cx'
import { formatClock, formatDate, plural } from '../lib/format'
import { LABEL_INFO } from '../lib/labels'
import { deriveProgress, type ClaimProgress, type StepState } from '../lib/progress'
import { BUDGETS } from '../lib/rules'
import { Card, Spinner } from './ui'

function useElapsed(since: string, running: boolean) {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!running) return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [running])
  return (now - new Date(since).getTime()) / 1000
}

function StepIcon({ state }: { state: StepState }) {
  if (state === 'done') return <CircleCheck className="size-6 text-emerald-600" aria-label="Done" />
  if (state === 'active') return <Spinner className="size-6 text-indigo-600" />
  if (state === 'waiting') return <Hourglass className="size-6 text-amber-600" aria-label="Waiting" />
  if (state === 'skipped') return <CircleMinus className="size-6 text-stone-300" aria-label="Skipped" />
  return <Circle className="size-6 text-stone-300" aria-label="Not started" />
}

/** Live view of a running check: pipeline steps, one line per claim, and an activity feed. */
export function ProgressPanel({ run, events }: { run: CheckRun; events: ProgressEvent[] }) {
  const progress = useMemo(() => deriveProgress(events, run.claims, run.post.media), [events, run.claims, run.post.media])
  const running = run.status === 'running'
  const resumed = run.result !== null // a reviewer decided; the pipeline is wrapping up
  const elapsed = useElapsed(run.created_at, running)
  const feed = progress.feed.slice(-6).reverse()

  return (
    <Card className="p-5 sm:p-7">
      <div className="flex items-center gap-3">
        <Spinner className="size-7 text-indigo-600" />
        <h1 className="font-display text-2xl font-bold text-stone-900">
          {run.recorded_at ? 'Replaying a recorded check…' : resumed ? 'Finishing after the review…' : 'Checking your message…'}
        </h1>
        {!resumed && (
          <span className="ml-auto rounded-lg bg-stone-100 px-2.5 py-1 font-mono text-sm text-stone-700 tabular-nums" aria-label="Time so far">
            {formatClock(elapsed)}
          </span>
        )}
      </div>
      <p className="mt-2 text-stone-600">
        {run.recorded_at
          ? `Demo mode: nothing is being searched now. This replays a real check from ${formatDate(run.recorded_at)}, sped up to about 15 seconds.`
          : resumed
          ? 'The reviewer has decided. The answer is being updated; this takes a few seconds.'
          : 'This usually takes one to three minutes. You can leave this page: the check keeps going and will be in your history.'}
      </p>

      <ol className="mt-6 space-y-1" aria-label="Steps">
        {progress.steps.map((step) => (
          <li key={step.key} className="flex gap-3">
            <span className="flex flex-col items-center">
              <StepIcon state={step.state} />
              <span className="my-1 w-px flex-1 bg-stone-200" aria-hidden />
            </span>
            <div className="min-w-0 flex-1 pb-4">
              <p className={cx('font-semibold', step.state === 'pending' || step.state === 'skipped' ? 'text-stone-400' : 'text-stone-900')}>
                {step.title}
                {step.state === 'skipped' && <span className="ml-2 text-sm font-normal">(skipped: no claims)</span>}
              </p>
              {step.detail && <p className="text-sm text-stone-600">{step.detail}</p>}
              {step.key === 'find_claims' && progress.skipped.length > 0 && (
                <ul className="mt-1 space-y-0.5 text-sm text-stone-500">
                  {progress.skipped.map((s) => (
                    <li key={s}>Not checked: {s}</li>
                  ))}
                </ul>
              )}
              {step.key === 'check_claim' && progress.claims.length > 0 && (
                <ul className="mt-3 space-y-3">
                  {progress.claims.map((c) => (
                    <ClaimLine key={c.claim_id} claim={c} />
                  ))}
                </ul>
              )}
            </div>
          </li>
        ))}
      </ol>

      {feed.length > 0 && (
        <section aria-live="polite" className="mt-2 rounded-xl bg-stone-50 p-4">
          <h2 className="mb-2 flex items-center gap-2 text-sm font-semibold text-stone-700">
            <span className="relative flex size-2">
              {running && <span className="absolute inline-flex size-full animate-ping rounded-full bg-indigo-400 opacity-75" />}
              <span className="relative inline-flex size-2 rounded-full bg-indigo-500" />
            </span>
            What's happening
          </h2>
          <ul className="space-y-1.5 text-sm">
            {feed.map((item, i) => (
              <li key={item.key} className={cx('flex gap-3', i > 0 && 'text-stone-500')}>
                <span className="w-10 shrink-0 font-mono text-xs leading-5 text-stone-400 tabular-nums">{formatClock(item.seconds)}</span>
                <span className={cx(item.tone === 'warn' && 'text-amber-800', item.tone === 'good' && i === 0 && 'text-emerald-800')}>{item.text}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </Card>
  )
}

const TOTAL_STAGES = BUDGETS.maxRounds + 2 // rounds, closing, judging

function stage(c: ClaimProgress): number {
  if (c.state === 'done') return TOTAL_STAGES + 1
  if (c.state === 'judging') return TOTAL_STAGES
  if (c.phase === 'closing') return BUDGETS.maxRounds + 1
  return c.round
}

function ClaimLine({ claim: c }: { claim: ClaimProgress }) {
  const status =
    c.state === 'waiting'
      ? 'Waiting to start'
      : c.state === 'judging'
        ? 'The sub-judge is weighing the evidence'
        : c.state === 'done'
          ? 'Checked'
          : c.phase === 'closing'
            ? 'Closing arguments'
            : `Round ${c.round} of ${BUDGETS.maxRounds}: ${c.phase === 'opening' ? 'searching for evidence' : 'answering the other side'}`
  return (
    <li className="rounded-xl border border-stone-200 bg-white p-3">
      <div className="flex items-start gap-2.5">
        <span className="grid size-6 shrink-0 place-items-center rounded-full bg-stone-100 text-xs font-bold text-stone-700">{c.n}</span>
        <div className="min-w-0 flex-1">
          <p className="line-clamp-2 text-stone-800">{c.text}</p>
          <p className="mt-1 flex flex-wrap items-center gap-x-2 text-sm text-stone-500">
            <span>{status}</span>
            {c.searches > 0 && <span>· {plural(c.searches, 'search', 'searches')}, {plural(c.pages, 'page')} read</span>}
            {c.concededBy && <span>· the {c.concededBy} gave up</span>}
            {c.leaning && (
              <span>
                · first verdict: <strong className="font-semibold text-stone-700">{LABEL_INFO[c.leaning].short}</strong>
              </span>
            )}
          </p>
          <span className="mt-2 block h-1.5 overflow-hidden rounded-full bg-stone-100" aria-hidden>
            <span
              className={cx('block h-full rounded-full transition-all duration-700', c.state === 'done' ? 'bg-emerald-500' : 'bg-indigo-500')}
              style={{ width: `${(stage(c) / (TOTAL_STAGES + 1)) * 100}%` }}
            />
          </span>
        </div>
      </div>
    </li>
  )
}
