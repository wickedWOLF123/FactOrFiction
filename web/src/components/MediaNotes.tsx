import { AudioLines, Image as ImageIcon, TriangleAlert, Video } from 'lucide-react'
import { mediaUrl } from '../api/http'
import { USE_MOCK } from '../api/client'
import type { Claim, MediaItem, MediaNote, Post } from '../api/types'
import { Card, SectionTitle } from './ui'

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

const ICON = { image: ImageIcon, audio: AudioLines, video: Video }

/** What the Media Agent read from each image and heard in each recording. */
export function MediaNotes({ runId, items, notes }: { runId: string; items: MediaItem[]; notes: MediaNote[] }) {
  if (!items.length) return null
  return (
    <section aria-labelledby="media">
      <SectionTitle>
        <span id="media">What we read and heard</span>
      </SectionTitle>
      <div className="grid gap-4 sm:grid-cols-2">
        {items.map((item, i) => {
          const note = notes[i]
          const Icon = ICON[item.kind]
          return (
            <Card key={i} className="p-4 sm:p-5">
              <p className="mb-3 flex items-center gap-2 font-semibold text-stone-700">
                <Icon className="size-4.5 text-indigo-600" aria-hidden />
                {item.kind === 'image' ? 'Image' : item.kind === 'video' ? 'Video (sound only)' : 'Audio'} {items.length > 1 && i + 1}
              </p>
              {!USE_MOCK &&
                (item.kind === 'image' ? (
                  <img src={mediaUrl(runId, i)} alt="The image sent with the message" className="mb-3 max-h-72 rounded-lg border border-stone-200 object-contain" />
                ) : (
                  <audio controls preload="none" src={mediaUrl(runId, i)} className="mb-3 w-full" />
                ))}
              {!note ? (
                <p className="text-sm text-stone-500">Not read yet.</p>
              ) : note.error ? (
                <p className="flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900">
                  <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden /> This file could not be read, so the check went on without it.
                </p>
              ) : (
                <dl className="space-y-2 text-[0.95rem]">
                  {item.kind === 'image' && (
                    <>
                      <dt className="text-sm font-semibold text-stone-500">Text in the image</dt>
                      <dd className="whitespace-pre-wrap text-stone-800">{note.visible_text || <span className="text-stone-400">No text found.</span>}</dd>
                      <dt className="text-sm font-semibold text-stone-500">What it shows</dt>
                      <dd className="text-stone-700">{note.description}</dd>
                    </>
                  )}
                  {item.kind !== 'image' && (
                    <>
                      <dt className="text-sm font-semibold text-stone-500">
                        What was said{note.seconds !== null && ` (${Math.round(note.seconds)} s${note.language ? `, ${note.language}` : ''})`}
                      </dt>
                      <dd className="whitespace-pre-wrap text-stone-800">{note.transcript || <span className="text-stone-400">No speech found.</span>}</dd>
                      {note.truncated && <dd className="text-sm text-amber-800">Only the first part of this recording was transcribed.</dd>}
                    </>
                  )}
                </dl>
              )}
            </Card>
          )
        })}
      </div>
      <p className="mt-2 text-sm text-stone-500">
        Read by AI (images) and by speech recognition (audio), so small mistakes are possible. We do not judge whether an image is real or edited.
      </p>
    </section>
  )
}
