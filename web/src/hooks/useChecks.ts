import { useCallback, useEffect, useState } from 'react'
import { api, CHECKS_CHANGED } from '../api/client'
import type { CheckSummary } from '../api/types'

/** All checks, newest first. Refetches when `key` changes, and every few seconds while any run is still going. */
export function useChecks(key?: string) {
  const [runs, setRuns] = useState<CheckSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tick, setTick] = useState(0)
  const refresh = useCallback(() => setTick((t) => t + 1), [])

  useEffect(() => {
    let cancelled = false
    api
      .listChecks()
      .then((list) => {
        if (cancelled) return
        setRuns(list)
        setError(null)
      })
      .catch((e: unknown) => !cancelled && setError(e instanceof Error ? e.message : String(e)))
    return () => {
      cancelled = true
    }
  }, [key, tick])

  useEffect(() => {
    window.addEventListener(CHECKS_CHANGED, refresh)
    return () => window.removeEventListener(CHECKS_CHANGED, refresh)
  }, [refresh])

  const anyRunning = runs?.some((r) => r.status === 'running') ?? false
  useEffect(() => {
    if (!anyRunning) return
    const timer = setInterval(refresh, 3000)
    return () => clearInterval(timer)
  }, [anyRunning, refresh])

  return { runs, error, refresh }
}
