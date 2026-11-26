/**
 * Client for the Python web API (phase 6, not built yet). Endpoints:
 *
 *   GET  /api/checks                 -> CheckRun[]          newest first
 *   POST /api/checks   {text, claim_date}  -> CheckRun      starts run_post() in the background
 *   GET  /api/checks/{id}            -> CheckRun
 *   GET  /api/checks/{id}/trace      -> ProgressEvent[]
 *   GET  /api/checks/{id}/events     -> text/event-stream   one ProgressEvent per message
 *   POST /api/checks/{id}/review     {action, labels, note, reviewer}  -> CheckRun
 */
import type { Api } from './client'
import type { CheckRun, ProgressEvent } from './types'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!res.ok) {
    const detail = await res.text().catch(() => '')
    throw new Error(`The server answered ${res.status}${detail ? `: ${detail}` : ''}`)
  }
  return res.json() as Promise<T>
}

export const httpApi: Api = {
  listChecks: () => request<CheckRun[]>('/checks'),
  getCheck: (id) => request<CheckRun>(`/checks/${encodeURIComponent(id)}`),
  createCheck: (input) =>
    request<CheckRun>('/checks', { method: 'POST', body: JSON.stringify(input) }),
  submitReview: (id, review) =>
    request<CheckRun>(`/checks/${encodeURIComponent(id)}/review`, {
      method: 'POST',
      body: JSON.stringify(review),
    }),
  listEvents: (id) => request<ProgressEvent[]>(`/checks/${encodeURIComponent(id)}/trace`),

  watchCheck(id, onEvent) {
    const source = new EventSource(`/api/checks/${encodeURIComponent(id)}/events`)
    source.onmessage = (message) => {
      const event = JSON.parse(message.data) as ProgressEvent
      onEvent(event)
      if (event.event === 'run_status') source.close() // or EventSource reconnects
    }
    return () => source.close()
  },
}
