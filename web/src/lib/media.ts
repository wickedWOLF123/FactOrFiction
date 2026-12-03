/** Helpers for posts sent with images or recordings. */
import type { Claim, MediaNote, Post } from '../api/types'

export type ClaimSource = 'post' | 'image' | 'audio'

const norm = (text: string) => text.toLowerCase().replace(/\s+/g, ' ').trim()

/** Where a claim's words were found: the post text, an image's text, or a transcript. */
export function claimSource(claim: Claim, post: Post, notes: MediaNote[] = []): ClaimSource | null {
  const span = norm(claim.original_span.replace(/[.!?]+$/, ''))
  if (!span) return null
  if (norm(post.text).includes(span)) return 'post'
  if (notes.some((n) => norm(n.visible_text).includes(span))) return 'image'
  if (notes.some((n) => norm(n.transcript).includes(span))) return 'audio'
  return null
}

export const SOURCE_WORDS: Record<ClaimSource, string> = {
  post: 'the post',
  image: 'the text in the image',
  audio: 'the audio',
}
