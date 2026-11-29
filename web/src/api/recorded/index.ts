/**
 * Real checks, recorded from the pipeline with scripts/export_demo_run.py and not edited:
 * the answers, quotes and sources are what the pipeline really produced (mistakes included).
 * Only loaded in demo mode.
 */
import type { CheckRun, ProgressEvent } from '../types'
import honey from './honey.json'
import opinion from './opinion.json'
import titanic from './titanic.json'
import vaccines from './vaccines.json'

export interface Recording {
  check: CheckRun
  events: ProgressEvent[]
}

export const RECORDINGS = { titanic, vaccines, honey, opinion } as unknown as Record<string, Recording>
