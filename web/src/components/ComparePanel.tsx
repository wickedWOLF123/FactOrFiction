import { Bot, ExternalLink, GitCompareArrows, Users } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { api } from '../api/client'
import type { BaselineClaim, CheckRun, OverallLabel } from '../api/types'
import { cx } from '../lib/cx'
import { domain, formatDuration, formatNumber, plural } from '../lib/format'
import { STANCE_INFO } from '../lib/labels'
import { LabelBadge } from './LabelBadge'
import { Button, Card, Disclosure, ErrorNote, Pill, SectionTitle, Spinner } from './ui'

const STOPPED: Record<string, string> = {
  enough: 'it judged the evidence sufficient',
  no_queries: 'it had no new searches to run',
  out_of_searches: 'its search budget was used up',
  max_rounds: 'all search rounds were used',
  token_budget: 'the token budget ran out',
  time_budget: 'the time budget ran out',
  error: 'the search stopped because of an error',
}

/** Our multi-agent answer next to the single-agent baseline on the same claims. */
export function ComparePanel({ run, onStarted }: { run: CheckRun; onStarted: (run: CheckRun) => void }) {
  const baseline = run.baseline
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const nClaims = run.result!.claims.length

  const start = async () => {
    setStarting(true)
    setError(null)
    try {
      onStarted(await api.startBaseline(run.id))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setStarting(false)
    }
  }

  return (
    <section aria-labelledby="compare">
      <SectionTitle>
        <span id="compare">Compare with a single agent</span>
      </SectionTitle>
      {baseline?.status === 'done' ? (
        <Compared run={run} />
      ) : (
        <Card className="p-5 sm:p-6">
          {baseline?.status === 'running' ? (
            <p className="flex items-center gap-3 text-stone-700" role="status">
              <Spinner /> One agent is checking the same {plural(nClaims, 'claim')} on its own. This takes about a minute.
            </p>
          ) : (
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <p className="max-w-xl text-stone-600">
                Give the same {plural(nClaims, 'claim')} to one agent that searches, reads and decides alone: no debate, no judges, no
                review. Same model, same search tools, same budget.
              </p>
              <Button variant="primary" icon={GitCompareArrows} loading={starting} onClick={start}>
                {baseline?.status === 'failed' ? 'Try again' : 'Run the single agent'}
              </Button>
            </div>
          )}
          {(error ?? (baseline?.status === 'failed' ? baseline.error : null)) && (
            <div className="mt-4">
              <ErrorNote>{error ?? baseline?.error}</ErrorNote>
            </div>
          )}
        </Card>
      )}
    </section>
  )
}

function Compared({ run }: { run: CheckRun }) {
  const result = run.result!
  const baseline = run.baseline!
  const theirs = new Map(baseline.claims.map((c) => [c.claim_id, c]))
  const ourQuotes = result.claim_results.reduce((n, r) => n + r.debate.evidence.length, 0)
  const theirQuotes = baseline.claims.reduce((n, c) => n + c.evidence.length, 0)
  const differing = result.verdict.claims.filter((c) => theirs.get(c.claim_id) && theirs.get(c.claim_id)!.label !== c.label).length
  const edited = result.review?.action === 'edit'
  const ours = run.stats
  const single = baseline.stats

  return (
    <Card className="overflow-hidden">
      <p className="border-b border-stone-100 bg-stone-50 px-5 py-3 text-stone-700">
        {differing === 0 ? (
          <>
            Both reached <strong className="font-semibold">the same label</strong> on every claim.
          </>
        ) : (
          <>
            They <strong className="font-semibold">disagree on {plural(differing, 'claim')}</strong> of {result.verdict.claims.length}.
          </>
        )}
      </p>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[34rem] text-left">
          <thead>
            <tr className="text-sm text-stone-500">
              <th className="px-5 py-3 font-medium" />
              <th className="w-44 px-3 py-3 font-semibold text-stone-800">
                <span className="inline-flex items-center gap-1.5">
                  <Users className="size-4 text-indigo-600" aria-hidden /> Our system
                </span>
                <span className="block font-normal">debate, judges, review</span>
              </th>
              <th className="w-44 px-3 py-3 pr-5 font-semibold text-stone-800">
                <span className="inline-flex items-center gap-1.5">
                  <Bot className="size-4 text-stone-500" aria-hidden /> Single agent
                </span>
                <span className="block font-normal">one agent, alone</span>
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-stone-100 border-t border-stone-100">
            <Row title="Whole message" strong differs={baseline.overall_label !== result.report.overall_label}>
              <Verdict label={result.report.overall_label} />
              <Verdict label={baseline.overall_label!} />
            </Row>
            {result.verdict.claims.map((c, i) => {
              const b = theirs.get(c.claim_id)
              return (
                <Row key={c.claim_id} title={`${i + 1}. ${c.claim_text}`} differs={!!b && b.label !== c.label}>
                  <Verdict label={c.label} confidence={c.confidence} />
                  {b ? <Verdict label={b.label} confidence={b.confidence} /> : <span className="text-stone-400">not checked</span>}
                </Row>
              )
            })}
          </tbody>
          {ours && single && (
            <tbody className="border-t-2 border-stone-200 text-sm">
              <StatRow title="Time" a={formatDuration(ours.seconds)} b={formatDuration(single.seconds)} />
              <StatRow title="Tokens" a={formatNumber(ours.tokens)} b={formatNumber(single.tokens)} />
              <StatRow title="AI calls" a={formatNumber(ours.llm_calls)} b={formatNumber(single.llm_calls)} />
              <StatRow title="Searches" a={formatNumber(ours.searches)} b={formatNumber(single.searches)} />
              <StatRow title="Quotes kept" a={formatNumber(ourQuotes)} b={formatNumber(theirQuotes)} />
            </tbody>
          )}
        </table>
      </div>

      <p className="border-t border-stone-100 px-5 py-3 text-sm text-stone-500">
        The single agent got the claims our Claim Finder found, so its numbers do not include finding them. It has no citation check
        and no human review.{edited && ' Our labels include the reviewer’s changes.'}
      </p>

      <div className="divide-y divide-stone-100 border-t border-stone-100 px-4 py-1 sm:px-5">
        {baseline.claims.map((c, i) => (
          <SingleClaim key={c.claim_id} n={i + 1} claim={c} />
        ))}
      </div>
    </Card>
  )
}

function Row({ title, strong, differs, children }: { title: string; strong?: boolean; differs: boolean; children: ReactNode[] }) {
  return (
    <tr className={cx(differs && 'bg-amber-50/60')}>
      <th scope="row" className={cx('px-5 py-3 align-top font-normal text-stone-800', strong && 'font-semibold')}>
        {title}
        {differs && <Pill className="ml-2 bg-amber-100 text-amber-900 ring-amber-600/30">different</Pill>}
      </th>
      <td className="px-3 py-3 align-top">{children[0]}</td>
      <td className="px-3 py-3 pr-5 align-top">{children[1]}</td>
    </tr>
  )
}

function Verdict({ label, confidence }: { label: OverallLabel; confidence?: number }) {
  return (
    <>
      <LabelBadge label={label} />
      {confidence !== undefined && <span className="mt-1 block text-xs text-stone-500">{confidence}% sure</span>}
    </>
  )
}

function StatRow({ title, a, b }: { title: string; a: string; b: string }) {
  return (
    <tr>
      <th scope="row" className="px-5 py-1.5 font-normal text-stone-500">
        {title}
      </th>
      <td className="px-3 py-1.5 text-stone-800 tabular-nums">{a}</td>
      <td className="px-3 py-1.5 pr-5 text-stone-800 tabular-nums">{b}</td>
    </tr>
  )
}

/** The single agent's own reasoning and quotes for one claim. Its quotes are numbered S1, S2, ... */
function SingleClaim({ n, claim }: { n: number; claim: BaselineClaim }) {
  const number = new Map(claim.evidence.map((e, i) => [e.evidence_id, i + 1]))
  const reasoning = claim.reasoning.replace(/\[?(ev_[0-9a-f]+)\]?/g, (_, id: string) => (number.has(id) ? `[S${number.get(id)}]` : ''))
  const key = new Set(claim.key_evidence_ids)
  return (
    <Disclosure
      icon={Bot}
      title={`Single agent on claim ${n}`}
      subtitle={`${plural(claim.searches, 'search', 'searches')} · ${plural(claim.evidence.length, 'quote')} · ${formatNumber(claim.tokens)} tokens · ${formatDuration(claim.seconds)}`}
      className="py-1"
    >
      <div className="space-y-3 pb-2 pl-8">
        <p className="leading-relaxed text-stone-800">{reasoning}</p>
        <p className="text-sm text-stone-500">
          It stopped searching because {STOPPED[claim.stop_reason] ?? claim.stop_reason}.
          {claim.decided_by === 'rule' && ' The label was set by a rule, not by the model.'}
          {claim.error && ' A step failed along the way.'}
        </p>
        {claim.evidence.length > 0 && (
          <ol className="space-y-2">
            {claim.evidence.map((e, i) => (
              <li key={e.evidence_id} className={cx('rounded-xl px-4 py-3', key.has(e.evidence_id) ? 'bg-indigo-50/70' : 'bg-stone-50')}>
                <p className="flex flex-wrap items-center gap-2 text-sm">
                  <span className="font-semibold text-stone-700">S{i + 1}</span>
                  <Pill className={STANCE_INFO[e.stance].className}>{STANCE_INFO[e.stance].label}</Pill>
                  {key.has(e.evidence_id) && <Pill className="bg-indigo-100 text-indigo-800 ring-indigo-600/20">the label rests on this</Pill>}
                </p>
                <p className="mt-1 text-stone-800">“{e.quote}”</p>
                <a href={e.url} target="_blank" rel="noreferrer noopener" className="mt-1 inline-flex items-center gap-1 text-sm font-medium text-indigo-700 hover:underline [overflow-wrap:anywhere]">
                  <ExternalLink className="size-3.5 shrink-0" aria-hidden /> {e.title || domain(e.url)} <span className="font-normal text-stone-500">{domain(e.url)}</span>
                </a>
              </li>
            ))}
          </ol>
        )}
      </div>
    </Disclosure>
  )
}
