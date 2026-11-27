import { httpApi } from './http'
import { mockApi } from './mock'
import type { CheckRun, HumanReview, NewCheck, ProgressEvent } from './types'

/** Everything the UI needs from the backend. The mock and the HTTP client both implement it. */
export interface Api {
  listChecks(): Promise<CheckRun[]>
  getCheck(id: string): Promise<CheckRun>
  createCheck(input: NewCheck): Promise<CheckRun>
  submitReview(id: string, review: HumanReview): Promise<CheckRun>
  /** All progress events of a run so far (for finished runs: the whole trace). */
  listEvents(id: string): Promise<ProgressEvent[]>
  /**
   * Live events of a running check. Replays the events so far, then streams new ones until a
   * `run_status` event. Returns a function that stops listening.
   */
  watchCheck(id: string, onEvent: (event: ProgressEvent) => void): () => void
}

export const USE_MOCK = import.meta.env.VITE_USE_MOCK !== 'false'

/** Fired on window after a check is created or reviewed, so lists (e.g. the nav badge) refresh. */
export const CHECKS_CHANGED = 'isthisreal:checks-changed'

function announcing(base: Api): Api {
  const changed = <T>(value: T) => {
    window.dispatchEvent(new Event(CHECKS_CHANGED))
    return value
  }
  return {
    ...base,
    createCheck: (input) => base.createCheck(input).then(changed),
    submitReview: (id, review) => base.submitReview(id, review).then(changed),
    watchCheck: (id, onEvent) =>
      base.watchCheck(id, (event) => {
        onEvent(event)
        if (event.event === 'run_status') changed(undefined)
      }),
  }
}

export const api: Api = announcing(USE_MOCK ? mockApi : httpApi)
