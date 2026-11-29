import { CalendarDays, MessageCircle, Scale, SearchCheck, ShieldCheck, Swords } from 'lucide-react'
import { useEffect, useState, type FormEvent } from 'react'
import { Link, useNavigate } from 'react-router'
import { api, USE_MOCK } from '../api/client'
import { EXAMPLES, findExample } from '../api/examples'
import { DEMO_ONLY } from '../api/mock'
import type { Health } from '../api/types'
import { RunListItem } from '../components/RunListItem'
import { Button, Card, ErrorNote, Pill } from '../components/ui'
import { useChecks } from '../hooks/useChecks'

const MAX_CHARS = 4000
const TODAY = new Date().toISOString().slice(0, 10)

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
  const trimmed = text.trim()
  const notRecorded = USE_MOCK && trimmed !== '' && !findExample(trimmed)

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
    if (!trimmed) return
    setSubmitting(true)
    setError(null)
    try {
      const run = await api.createCheck({ text: trimmed, claim_date: date || null })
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
              placeholder="Paste the message here…"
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

            {notRecorded && <p className="mt-2 text-sm text-amber-900">{DEMO_ONLY}</p>}
            {error && (
              <div className="mt-4">
                <ErrorNote>Could not start the check: {error}</ErrorNote>
              </div>
            )}

            <div className="mt-5 flex flex-col gap-4 sm:flex-row sm:items-center">
              <Button type="submit" variant="primary" size="lg" icon={SearchCheck} loading={submitting} disabled={!trimmed || notRecorded}>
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
