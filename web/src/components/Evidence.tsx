import { ExternalLink, TriangleAlert } from 'lucide-react'
import { Fragment, useEffect, useRef, useState } from 'react'
import type { EvidenceReview } from '../api/types'
import { cx } from '../lib/cx'
import { splitRefs, type NumberedEvidence } from '../lib/evidence'
import { useEvidence } from '../lib/evidenceContext'
import { domain, formatDate } from '../lib/format'
import { BACKEND_LABEL, STANCE_INFO, sideInfo, toolInfo } from '../lib/labels'
import { Pill } from './ui'

/** Agent-written text with its evidence references turned into numbered chips. */
export function RichText({ text, className }: { text: string; className?: string }) {
  return (
    <span className={className}>
      {splitRefs(text).map((part, i) =>
        typeof part === 'string' ? (
          <Fragment key={i}>{part}</Fragment>
        ) : (
          <span key={i} className="whitespace-nowrap">
            {part.ids.map((id) => (
              <EvidenceChip key={id} id={id} />
            ))}
          </span>
        ),
      )}
    </span>
  )
}

/** [3]: click to see the quote and its source. */
export function EvidenceChip({ id }: { id: string }) {
  const item = useEvidence().get(id)
  const [open, setOpen] = useState(false)
  const [alignRight, setAlignRight] = useState(false)
  const wrapper = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    if (!open) return
    const onPointer = (e: PointerEvent) => {
      if (!wrapper.current?.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('pointerdown', onPointer)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('pointerdown', onPointer)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  if (!item)
    return (
      <span title={`Unknown evidence id ${id}`} className="mx-0.5 rounded bg-rose-50 px-1 text-xs font-semibold text-rose-700 ring-1 ring-rose-600/20 ring-inset">
        ?
      </span>
    )

  const toggle = () => {
    const rect = wrapper.current?.getBoundingClientRect()
    setAlignRight(!!rect && rect.left + 336 > window.innerWidth)
    setOpen(!open)
  }

  return (
    <span ref={wrapper} className="relative inline-block">
      <button
        type="button"
        onClick={toggle}
        aria-expanded={open}
        aria-label={`Source ${item.n}: ${item.evidence.title || domain(item.evidence.url)}`}
        className={cx(
          'mx-px inline-flex h-5 min-w-5 -translate-y-px items-center justify-center rounded-md px-1 align-middle text-[0.7rem] font-bold ring-1 ring-inset transition-colors',
          open ? 'bg-indigo-700 text-white ring-indigo-700' : 'bg-indigo-50 text-indigo-700 ring-indigo-600/20 hover:bg-indigo-100',
        )}
      >
        {item.n}
      </button>
      {open && (
        <span
          role="dialog"
          aria-label={`Source ${item.n}`}
          className={cx(
            'animate-fade-in absolute top-full z-30 mt-2 block w-[min(21rem,calc(100vw-2rem))] rounded-xl border border-stone-200 bg-white p-3.5 text-left text-sm font-normal whitespace-normal text-stone-700 shadow-xl',
            alignRight ? 'right-0' : 'left-0',
          )}
        >
          <EvidenceBody item={item} compact />
        </span>
      )}
    </span>
  )
}

function EvidenceBody({ item, compact }: { item: NumberedEvidence; compact?: boolean }) {
  const e = item.evidence
  const stance = STANCE_INFO[e.stance]
  return (
    <>
      <span className="mb-2 flex flex-wrap items-center gap-1.5">
        <span className="grid size-5 place-items-center rounded-md bg-indigo-700 text-[0.7rem] font-bold text-white">{item.n}</span>
        <Pill className={stance.className}>{stance.label}</Pill>
        {!e.verbatim && (
          <Pill className="bg-amber-50 text-amber-900 ring-amber-600/30" title="The Evidence Reader's quote was not found word for word in the page.">
            <TriangleAlert className="size-3" aria-hidden /> Not word for word
          </Pill>
        )}
      </span>
      <span className={cx('block border-l-3 border-stone-200 pl-3 text-stone-800', compact ? 'text-[0.95rem]' : 'text-[1.02rem]')}>
        “{e.quote}”
      </span>
      <a
        href={e.url}
        target="_blank"
        rel="noreferrer noopener"
        className="mt-2.5 flex items-start gap-1.5 font-medium text-indigo-700 hover:underline"
      >
        <ExternalLink className="mt-0.5 size-3.5 shrink-0" aria-hidden />
        <span className="min-w-0 [overflow-wrap:anywhere]">
          {e.title || domain(e.url)}
          <span className="ml-1 font-normal text-stone-500">
            {domain(e.url)}
            {e.published_date && ` · ${formatDate(e.published_date)}`}
          </span>
        </span>
      </a>
    </>
  )
}

/** A quote as a full card: source, who found it, and (optionally) the sub-judge's view. */
export function EvidenceCard({ id, review }: { id: string; review?: EvidenceReview }) {
  const item = useEvidence().get(id)
  if (!item) return null
  const e = item.evidence
  const side = sideInfo(e.found_by)
  const tool = toolInfo(e.source_tool)
  return (
    <div id={`evidence-${id}`} className="rounded-xl border border-stone-200 bg-stone-50/60 p-3.5 sm:p-4">
      <EvidenceBody item={item} />
      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-stone-500">
        <span className="inline-flex items-center gap-1.5">
          <span className={cx('size-2 rounded-full', side.dot)} aria-hidden />
          Found by the {side.label.toLowerCase()} in round {e.round}
        </span>
        <span className="inline-flex items-center gap-1" title={BACKEND_LABEL[e.backend] ?? e.backend}>
          <tool.icon className="size-3.5" aria-hidden />
          {tool.label}: “{e.query}”
        </span>
      </div>
      {e.note && <p className="mt-2 text-sm text-stone-600">Reader’s note: {e.note}</p>}
      {review && <ReviewLine review={review} readerStance={e.stance} />}
    </div>
  )
}

const RELEVANCE: Record<EvidenceReview['relevance'], string> = {
  direct: 'bg-emerald-50 text-emerald-800 ring-emerald-600/20',
  partial: 'bg-amber-50 text-amber-900 ring-amber-600/25',
  irrelevant: 'bg-stone-100 text-stone-600 ring-stone-500/20',
}
const RELIABILITY: Record<EvidenceReview['reliability'], string> = {
  reliable: 'bg-emerald-50 text-emerald-800 ring-emerald-600/20',
  unclear: 'bg-amber-50 text-amber-900 ring-amber-600/25',
  unreliable: 'bg-rose-50 text-rose-800 ring-rose-600/20',
}

export function ReviewLine({ review, readerStance }: { review: EvidenceReview; readerStance?: string }) {
  const stance = STANCE_INFO[review.stance]
  return (
    <div className="mt-3 rounded-lg border border-stone-200 bg-white px-3 py-2 text-sm">
      <div className="mb-1 flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-xs font-semibold tracking-wide text-stone-500 uppercase">Sub-judge</span>
        <Pill className={RELEVANCE[review.relevance]}>{review.relevance}</Pill>
        <Pill className={RELIABILITY[review.reliability]}>{review.reliability}</Pill>
        <Pill className={stance.className}>{stance.label}</Pill>
        {readerStance && readerStance !== review.stance && (
          <span className="text-xs text-stone-500">(the Reader said “{STANCE_INFO[readerStance as keyof typeof STANCE_INFO]?.label}”)</span>
        )}
      </div>
      <RichText text={review.note} className="text-stone-700" />
    </div>
  )
}
