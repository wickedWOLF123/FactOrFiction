import { CalendarDays, Database } from 'lucide-react'
import type { Claim, Label, Post } from '../api/types'
import { cx } from '../lib/cx'
import { formatDate } from '../lib/format'
import { LABEL_INFO, TONE } from '../lib/labels'

interface Span {
  start: number
  end: number
  n: number
  label?: Label
}

function findSpans(text: string, claims: Claim[], labels?: Map<string, Label>): Span[] {
  const lower = text.toLowerCase()
  const spans: Span[] = []
  claims.forEach((c, i) => {
    const candidates = [c.original_span, c.original_span.replace(/[.!?]+$/, '')]
    for (const cand of candidates) {
      const start = cand ? lower.indexOf(cand.toLowerCase()) : -1
      if (start >= 0) {
        spans.push({ start, end: start + cand.length, n: i + 1, label: labels?.get(c.claim_id) })
        break
      }
    }
  })
  spans.sort((a, b) => a.start - b.start)
  return spans.filter((s, i) => i === 0 || s.start >= spans[i - 1].end) // drop overlaps
}

/** The forwarded message, with each claim's words marked and numbered. */
export function PostText({ post, claims, labels }: { post: Post; claims: Claim[]; labels?: Map<string, Label> }) {
  const spans = findSpans(post.text, claims, labels)
  const parts: React.ReactNode[] = []
  let last = 0
  for (const s of spans) {
    if (s.start > last) parts.push(post.text.slice(last, s.start))
    const tone = s.label ? TONE[LABEL_INFO[s.label].tone] : null
    parts.push(
      <mark
        key={s.n}
        title={s.label ? `Claim ${s.n}: ${LABEL_INFO[s.label].short}` : `Claim ${s.n}`}
        className={cx(
          'rounded-sm px-0.5 text-inherit underline decoration-2 underline-offset-4',
          tone ? tone.mark : 'bg-indigo-50 decoration-indigo-300',
        )}
      >
        {post.text.slice(s.start, s.end)}
        <sup className="ml-0.5 text-[0.7em] font-bold text-stone-600 no-underline">{s.n}</sup>
      </mark>,
    )
    last = s.end
  }
  if (last < post.text.length) parts.push(post.text.slice(last))

  return (
    <figure className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm shadow-stone-200/50">
      <figcaption className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-stone-500">
        <span className="font-semibold text-stone-600">The message you checked</span>
        {post.claim_date && (
          <span className="inline-flex items-center gap-1">
            <CalendarDays className="size-4" aria-hidden /> Posted {formatDate(post.claim_date)}: only older sources used
          </span>
        )}
        {post.source === 'averitec' && (
          <span className="inline-flex items-center gap-1">
            <Database className="size-4" aria-hidden /> AVeriTeC claim{post.ks_claim_id !== null && ` #${post.ks_claim_id}`}
          </span>
        )}
      </figcaption>
      <blockquote className="text-lg leading-relaxed whitespace-pre-wrap text-stone-800">
        {post.text ? parts : <span className="text-stone-400 italic">No text: only an image or recording was sent.</span>}
      </blockquote>
    </figure>
  )
}
