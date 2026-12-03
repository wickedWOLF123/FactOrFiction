import { useCallback, useEffect, useState } from 'react'
import { api } from '../api/client'
import type { CheckRun, ProgressEvent } from '../api/types'

/** One check, with live progress events while it runs. */
export function useCheck(id: string) {
  const [run, setRun] = useState<CheckRun | null>(null)
  const [events, setEvents] = useState<ProgressEvent[]>([])
  const [error, setError] = useState<string | null>(null)
  const [generation, setGeneration] = useState(0)

  useEffect(() => {
    let cancelled = false
    let stop = () => {}
    api
      .getCheck(id)
      .then((first) => {
        if (cancelled) return
        setError(null)
        setRun(first)
        if (first.status !== 'running') return
        setEvents([])
        stop = api.watchCheck(id, (event) => {
          if (cancelled) return
          setEvents((prev) => [...prev, event])
          if (event.event === 'claims')
            setRun((prev) => (prev ? { ...prev, claims: (event.data.claims as CheckRun['claims']) ?? prev.claims } : prev))
          if (event.event === 'run_status') {
            stop()
            api.getCheck(id).then((done) => !cancelled && setRun(done))
          }
        })
      })
      .catch((e: unknown) => !cancelled && setError(e instanceof Error ? e.message : String(e)))
    return () => {
      cancelled = true
      stop()
    }
  }, [id, generation])

  // A safety net for a lost event stream: ask now and then whether the run is over.
  const running = run?.status === 'running'
  useEffect(() => {
    if (!running) return
    const timer = setInterval(() => {
      api
        .getCheck(id)
        .then((now) => now.status !== 'running' && setRun(now))
        .catch(() => {}) // offline for a moment: try again next time
    }, 10_000)
    return () => clearInterval(timer)
  }, [id, running])

  // The single-agent comparison has no event stream: ask until it is done.
  const comparing = run?.baseline?.status === 'running'
  useEffect(() => {
    if (!comparing) return
    const timer = setInterval(() => {
      api
        .getCheck(id)
        .then((now) => now.baseline?.status !== 'running' && setRun(now))
        .catch(() => {})
    }, 2_000)
    return () => clearInterval(timer)
  }, [id, comparing])

  /** Use a run the API just returned (e.g. after a review); watch it again if it runs. */
  const update = useCallback((next: CheckRun) => {
    setRun(next)
    if (next.status === 'running') setGeneration((g) => g + 1)
  }, [])

  return { run, events, error, update }
}
