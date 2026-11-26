import type { ClaimResult, EvidenceQuote } from '../api/types'

export interface NumberedEvidence {
  evidence: EvidenceQuote
  /** 1-based, in claim order then the order the debate found it: what the [3] chips show. */
  n: number
  /** 1-based claim number the quote was found for. */
  claimN: number
}

export type EvidenceIndex = Map<string, NumberedEvidence>

export function indexEvidence(results: ClaimResult[]): EvidenceIndex {
  const index: EvidenceIndex = new Map()
  const ordered = [...results].sort((a, b) => a.claim.rank - b.claim.rank)
  ordered.forEach((r, i) => {
    for (const evidence of r.debate.evidence) {
      if (!index.has(evidence.evidence_id))
        index.set(evidence.evidence_id, { evidence, n: index.size + 1, claimN: i + 1 })
    }
  })
  return index
}

/** `[ev_a, ev_b]`, `[ev_a][ev_b]` or a bare `ev_a` in agent-written text. */
const REF = /\[((?:\s*ev_[0-9a-f]{10}\s*,?)+)\]|ev_[0-9a-f]{10}/g
const ID = /ev_[0-9a-f]{10}/g

export type TextPart = string | { ids: string[] }

/** Splits text into plain strings and runs of evidence references. */
export function splitRefs(text: string): TextPart[] {
  const parts: TextPart[] = []
  let last = 0
  for (const match of text.matchAll(REF)) {
    const start = match.index ?? 0
    let before = text.slice(last, start)
    const ids = match[0].match(ID) ?? []
    const previous = parts.at(-1)
    if (!before && previous && typeof previous !== 'string') {
      previous.ids.push(...ids) // [ev_a][ev_b] -> one run
    } else {
      before = before.replace(/\s+$/, ' ')
      if (before) parts.push(before)
      parts.push({ ids: [...ids] })
    }
    last = start + match[0].length
  }
  if (last < text.length) parts.push(text.slice(last))
  return parts
}
