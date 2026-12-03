import { CalendarDays, MessageCircle, Paperclip, Scale, SearchCheck, ShieldCheck, Swords, X } from 'lucide-react'
import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from 'react'
import { Link, useNavigate } from 'react-router'
import { api, USE_MOCK } from '../api/client'
import { EXAMPLES, findExample } from '../api/examples'
import { DEMO_NO_UPLOADS, DEMO_ONLY } from '../api/mock'
import type { Health, MediaLimits } from '../api/types'
import { RunListItem } from '../components/RunListItem'
import { Button, Card, ErrorNote, Pill } from '../components/ui'
import { useChecks } from '../hooks/useChecks'

const MAX_CHARS = 4000
const TODAY = new Date().toISOString().slice(0, 10)
// configs/budgets.yaml media: (the server sends its own values in /api/health)
const DEFAULT_LIMITS: MediaLimits = { max_images: 2, max_image_mb: 10, max_audio_files: 1, max_audio_mb: 25, max_audio_seconds: 180 }
const ACCEPT = 'image/png,image/jpeg,image/webp,audio/mpeg,audio/wav,audio/x-wav,audio/mp4,audio/x-m4a,video/mp4,.mp3,.wav,.m4a,.mp4'
const isImage = (f: File) => f.type.startsWith('image/')

/** Why these files cannot be sent, or null. The server checks again, by content. */
function filesProblem(files: File[], limits: MediaLimits, audio: boolean): string | null {
  const images = files.filter(isImage)
  const sounds = files.filter((f) => !isImage(f))
  if (images.length > limits.max_images) return `At most ${limits.max_images} images.`
  if (sounds.length > limits.max_audio_files) return `At most ${limits.max_audio_files} audio or video file.`
  if (sounds.length && !audio) return 'This server cannot listen to audio yet (faster-whisper is not installed).'
  if (images.some((f) => f.size > limits.max_image_mb * 1024 * 1024)) return `An image can be at most ${limits.max_image_mb} MB.`
  if (sounds.some((f) => f.size > limits.max_audio_mb * 1024 * 1024)) return `An audio or video file can be at most ${limits.max_audio_mb} MB.`
  return null
}

const HOW = [
  { icon: SearchCheck, title: 'Find the claims', text: 'We pull out each fact the message states and skip opinions.' },
  { icon: Swords, title: 'Argue both sides', text: 'Two AI agents search the web: one for the claim, one against it.' },
  { icon: Scale, title: 'Weigh the evidence', text: 'Judges read every quote and decide how sure we can be.' },
  { icon: ShieldCheck, title: 'Check the answer', text: 'We check the quotes it relies on; doubtful answers go to a person first.' },
]

export function HomePage() {
  const navigate = useNavigate()
  const { runs } = useChecks()
  const [health, setHealth] = useState<Health | null>(null)
  const [offline, setOffline] = useState<string | null>(null)
  const [text, setText] = useState('')
  const [date, setDate] = useState('')
  const [showDate, setShowDate] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [files, setFiles] = useState<File[]>([])
  const picker = useRef<HTMLInputElement>(null)
  const trimmed = text.trim()
  const notRecorded = USE_MOCK && trimmed !== '' && !findExample(trimmed)
  const limits = health?.media_limits ?? DEFAULT_LIMITS
  const fileProblem = files.length ? filesProblem(files, limits, health?.audio !== false) : null

  const addFiles = (e: ChangeEvent<HTMLInputElement>) => {
    setFiles((old) => [...old, ...Array.from(e.target.files ?? [])])
    e.target.value = '' // the same file can be picked again after removing it
  }

  useEffect(() => {
    let cancelled = false
    api
      .health()
      .then((h) => !cancelled && setHealth(h))
      .catch((e: unknown) => !cancelled && setOffline(e instanceof Error ? e.message : String(e)))
    return () => {
      cancelled = true
    }
  }, [])

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    if ((!trimmed && !files.length) || fileProblem) return
    setSubmitting(true)
    setError(null)
    try {
      const run = await api.createCheck({ text: trimmed, claim_date: date || null, files })
      navigate(`/checks/${run.id}`)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setSubmitting(false)
    }
  }

  return (
    <div className="space-y-12">
      <section>
        <h1 className="font-display text-4xl leading-tight font-bold text-balance text-stone-900 sm:text-5xl">
          Got a forwarded message? <span className="text-indigo-700">Find out if it’s real.</span>
        </h1>
        <p className="mt-4 max-w-2xl text-lg leading-relaxed text-stone-600">
          Paste the message below. You get a plain answer in one sentence, with links to the sources so you can see for yourself.
        </p>

        {USE_MOCK && (
          <p className="mt-6 rounded-2xl border border-amber-200 bg-amber-50 px-5 py-3 text-amber-950">
            <strong className="font-semibold">Demo mode.</strong> This cannot check new messages. It replays real checks of the four
            examples below.
          </p>
        )}
        {(offline ?? health?.problem) && (
          <div className="mt-6">
            <ErrorNote>{offline ?? `Checks cannot run yet: ${health?.problem}`}</ErrorNote>
          </div>
        )}

        <Card className="mt-7 p-5 sm:p-6">
          <form onSubmit={submit}>
            <label htmlFor="post" className="mb-2 block font-semibold text-stone-800">
              The message
            </label>
            <textarea
              id="post"
              value={text}
              onChange={(e) => setText(e.target.value.slice(0, MAX_CHARS))}
              rows={6}
              placeholder="Paste the message here… (or just add a screenshot or voice message below)"
              className="block w-full resize-y rounded-xl border border-stone-300 bg-stone-50/50 px-4 py-3 text-lg leading-relaxed placeholder:text-stone-400 focus:border-indigo-500 focus:bg-white"
            />
            <div className="mt-1 text-right text-xs text-stone-400">
              {text.length.toLocaleString()} / {MAX_CHARS.toLocaleString()}
            </div>

            {USE_MOCK ? null : showDate ? (
              <label className="mt-2 flex flex-wrap items-center gap-3">
                <span className="font-medium text-stone-700">When was it posted?</span>
                <input
                  type="date"
                  value={date}
                  max={TODAY}
                  onChange={(e) => setDate(e.target.value)}
                  className="rounded-lg border border-stone-300 px-3 py-1.5"
                />
                <span className="text-sm text-stone-500">We only use sources published before this date.</span>
              </label>
            ) : (
              <button type="button" onClick={() => setShowDate(true)} className="mt-2 inline-flex items-center gap-1.5 text-sm font-medium text-indigo-700 hover:underline">
                <CalendarDays className="size-4" aria-hidden /> Add the date it was posted (optional)
              </button>
            )}

            <div className="mt-3">
              <input ref={picker} type="file" accept={ACCEPT} multiple onChange={addFiles} className="hidden" disabled={USE_MOCK} />
              <button
                type="button"
                onClick={() => picker.current?.click()}
                disabled={USE_MOCK}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-indigo-700 hover:underline disabled:cursor-not-allowed disabled:text-stone-400 disabled:no-underline"
              >
                <Paperclip className="size-4" aria-hidden /> Add a screenshot or a voice message (optional)
              </button>
              <p className="mt-0.5 text-xs text-stone-500">
                {USE_MOCK
                  ? DEMO_NO_UPLOADS
                  : `Up to ${limits.max_images} images (PNG, JPEG, WebP, ${limits.max_image_mb} MB each) and ${limits.max_audio_files} audio or video clip (MP3, WAV, M4A, MP4, ${limits.max_audio_mb} MB; only the first ${Math.round(limits.max_audio_seconds / 60)} minutes are listened to). We read the text and describe the picture; we do not judge whether it is real or edited.`}
              </p>
              {files.length > 0 && (
                <ul className="mt-2 flex flex-wrap gap-2">
                  {files.map((f, i) => (
                    <li key={`${f.name}-${i}`} className="inline-flex items-center gap-1.5 rounded-full border border-stone-300 bg-stone-50 py-1 pr-1.5 pl-3 text-sm text-stone-700">
                      {f.name} <span className="text-stone-400">({(f.size / 1024 / 1024).toFixed(1)} MB)</span>
                      <button type="button" onClick={() => setFiles(files.filter((_, j) => j !== i))} className="rounded-full p-0.5 hover:bg-stone-200" aria-label={`Remove ${f.name}`}>
                        <X className="size-3.5" aria-hidden />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {fileProblem && <p className="mt-2 text-sm text-rose-800">{fileProblem}</p>}
            </div>

            {notRecorded && <p className="mt-2 text-sm text-amber-900">{DEMO_ONLY}</p>}
            {error && (
              <div className="mt-4">
                <ErrorNote>Could not start the check: {error}</ErrorNote>
              </div>
            )}

            <div className="mt-5 flex flex-col gap-4 sm:flex-row sm:items-center">
              <Button type="submit" variant="primary" size="lg" icon={SearchCheck} loading={submitting} disabled={(!trimmed && !files.length) || notRecorded || !!fileProblem}>
                {USE_MOCK ? 'Replay this check' : 'Check it'}
              </Button>
              <p className="text-sm text-stone-500">
                {USE_MOCK
                  ? 'Takes about 15 seconds.'
                  : `Takes one to three minutes. Your message is sent to the AI and search services that check it${health?.langsmith ? ', and to the team’s LangSmith log' : ''}, so leave out private details.`}
              </p>
            </div>
          </form>

          <div className="mt-6 border-t border-stone-100 pt-5">
            <p className="mb-2 text-sm font-semibold text-stone-600">Or try an example:</p>
            <div className="flex flex-wrap gap-2">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex.slug}
                  type="button"
                  onClick={() => {
                    setText(ex.text)
                    setDate('')
                    setShowDate(false)
                  }}
                  className="inline-flex items-center gap-1.5 rounded-full border border-stone-300 bg-white px-3 py-1.5 text-sm font-medium text-stone-700 hover:border-indigo-400 hover:text-indigo-800"
                >
                  <MessageCircle className="size-3.5" aria-hidden />
                  {ex.label}
                  {USE_MOCK && <Pill className="bg-amber-50 text-amber-900 ring-amber-600/30">recorded</Pill>}
                </button>
              ))}
            </div>
          </div>
        </Card>
      </section>

      <section aria-labelledby="how">
        <h2 id="how" className="font-display mb-4 text-xl font-semibold text-stone-900">
          How it works
        </h2>
        <ol className="grid gap-3 sm:grid-cols-2">
          {HOW.map((step, i) => (
            <li key={step.title} className="flex gap-3 rounded-2xl border border-stone-200 bg-white p-4">
              <span className="grid size-10 shrink-0 place-items-center rounded-xl bg-indigo-50 text-indigo-700">
                <step.icon className="size-5" aria-hidden />
              </span>
              <div>
                <p className="font-semibold text-stone-900">
                  {i + 1}. {step.title}
                </p>
                <p className="text-stone-600">{step.text}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      {runs && runs.length > 0 && (
        <section aria-labelledby="recent">
          <div className="mb-3 flex items-end justify-between">
            <h2 id="recent" className="font-display text-xl font-semibold text-stone-900">
              Recent checks
            </h2>
            <Link to="/history" className="text-sm font-semibold text-indigo-700 hover:underline">
              See all
            </Link>
          </div>
          <ul className="space-y-3">
            {runs.slice(0, 3).map((run) => (
              <RunListItem key={run.id} run={run} />
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}
