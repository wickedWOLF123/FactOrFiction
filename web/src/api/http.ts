/** Client for the Python web API (src/app/api.py lists the endpoints). */
import type { Api } from './client'
import type { CheckRun, CheckSummary, Health, ProgressEvent } from './types'

const OFFLINE =
  'The fact-checking server is not answering. Start it with "uv run python -m src.app.api" and try again.'

/** FastAPI sends {detail: "..."}, or {detail: [{msg}, ...]} when the input is not valid. */
async function errorMessage(res: Response): Promise<string> {
  const body = (await res.json().catch(() => null)) as { detail?: string | { msg: string }[] } | null
  if (typeof body?.detail === 'string') return body.detail
  if (Array.isArray(body?.detail)) return body.detail.map((d) => d.msg).join('; ')
  return res.status >= 500 ? OFFLINE : `The server answered with error ${res.status}.` // 5xx without a body: the proxy
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`/api${path}`, { ...init, headers: { 'Content-Type': 'application/json' } })
  } catch {
    throw new Error(OFFLINE)
  }
  if (!res.ok) throw new Error(await errorMessage(res))
  return res.json() as Promise<T>
}

const at = (id: string) => `/checks/${encodeURIComponent(id)}`

export const httpApi: Api = {
  health: () => request<Health>('/health'),
  listChecks: () => request<CheckSummary[]>('/checks'),
  getCheck: (id) => request<CheckRun>(at(id)),
  createCheck: (input) => request<CheckRun>('/checks', { method: 'POST', body: JSON.stringify(input) }),
  submitReview: (id, review) => request<CheckRun>(`${at(id)}/review`, { method: 'POST', body: JSON.stringify(review) }),
  listEvents: (id) => request<ProgressEvent[]>(`${at(id)}/trace`),

  watchCheck(id, onEvent) {
    const source = new EventSource(`/api${at(id)}/events`)
    source.onmessage = (message) => {
      const event = JSON.parse(message.data) as ProgressEvent
      if (event.event === 'run_status') source.close() // or EventSource reconnects
      onEvent(event)
    }
    return () => source.close()
  },
}
