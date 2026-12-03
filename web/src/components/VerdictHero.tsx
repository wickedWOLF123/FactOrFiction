import { Check, Copy, ExternalLink } from 'lucide-react'
import { useState } from 'react'
import type { CheckRun } from '../api/types'
import { cx } from '../lib/cx'
import { useEvidence } from '../lib/evidenceContext'
import { domain, formatDate, formatDuration, plural } from '../lib/format'
import { LABEL_INFO, TONE } from '../lib/labels'
import { Button } from './ui'

/** The parent-facing answer: headline, one plain sentence, the best source. */
export function VerdictHero({ run }: { run: CheckRun }) {
  const report = run.result!.report
  const index = useEvidence()
  const [copied, setCopied] = useState(false)
  const info = LABEL_INFO[report.overall_label]
  const tone = TONE[info.tone]
  const Icon = info.icon
  const strongest = report.strongest_evidence_id ? index.get(report.strongest_evidence_id) : undefined
  const draft = run.status === 'needs_review'
  const rejected = run.status === 'rejected'
  const nClaims = report.claim_rows.length

  const copy = async () => {
    const text = [
      report.headline,
      report.why,
      report.strongest_source && `Source: ${report.strongest_source}`,
      run.recorded_at ? `(Checked with Fact or Fiction on ${formatDate(run.recorded_at)})` : '(Checked with Fact or Fiction)',
    ]
      .filter(Boolean)
      .join('\n')
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      // clipboard blocked: nothing to do
    }
  }

  return (
    <section
      aria-labelledby="verdict-headline"
      className={cx('animate-fade-in rounded-3xl border p-6 sm:p-8', tone.panel, rejected && 'opacity-60 grayscale')}
    >
      <div className="flex flex-col gap-5 sm:flex-row sm:items-start">
        <span className={cx('grid size-16 shrink-0 place-items-center rounded-2xl shadow-sm', tone.icon)}>
          <Icon className="size-9" aria-hidden />
        </span>
        <div className="min-w-0 flex-1">
          <p className={cx('text-sm font-bold tracking-wider uppercase', tone.text)}>
            {draft ? 'Draft answer: not sent yet' : rejected ? 'Answer held back' : 'Our answer'}
          </p>
          <h1 id="verdict-headline" className="font-display mt-1 text-3xl leading-tight font-bold text-stone-900 sm:text-4xl">
            {report.headline}
          </h1>
          <p className="mt-3 text-xl leading-relaxed text-stone-800">{report.why}</p>

          {strongest && (
            <a
              href={strongest.evidence.url}
              target="_blank"
              rel="noreferrer noopener"
              className="mt-4 inline-flex max-w-full items-start gap-2 rounded-xl bg-white/80 px-3.5 py-2.5 text-indigo-800 ring-1 ring-stone-200 hover:bg-white hover:ring-indigo-300"
            >
              <ExternalLink className="mt-1 size-4 shrink-0" aria-hidden />
              <span className="min-w-0 [overflow-wrap:anywhere]">
                <span className="block text-xs font-semibold tracking-wide text-stone-500 uppercase">Best source</span>
                <span className="font-semibold">{strongest.evidence.title || domain(strongest.evidence.url)}</span>
                <span className="ml-1.5 text-stone-500">{domain(strongest.evidence.url)}</span>
              </span>
            </a>
          )}

          <div className="mt-5 flex flex-wrap items-center gap-x-4 gap-y-3">
            {!rejected && (
              <Button icon={copied ? Check : Copy} onClick={copy} disabled={draft} title={draft ? 'Available once a reviewer approves it' : undefined}>
                {copied ? 'Copied' : 'Copy answer to send back'}
              </Button>
            )}
            <p className="text-sm text-stone-600">
              {nClaims ? `Checked ${plural(nClaims, 'claim')} using ${plural(index.size, 'quote')}` : 'Nothing to fact-check'}
              {run.stats && ` · took ${formatDuration(run.stats.seconds)}`}
            </p>
          </div>
        </div>
      </div>
    </section>
  )
}
