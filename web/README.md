# IsThisReal web app

React + TypeScript + Tailwind CSS front end for the fact-checking pipeline. A parent pastes a
forwarded message and gets a plain answer with sources; fact-checkers can open every step
(claims, the Supporter vs Skeptic debate, both judges, citation check, run stats) and work the
human-review queue.

## Run it

Needs Node 20+ (tested with Node 22).

```bash
cd web
npm install
npm run dev        # http://localhost:5173
```

It starts in **demo mode**: no Python backend, no API keys. Results come from recorded example
runs in `src/api/fixtures/`, played back as live progress (about 15 seconds per check). The
verdicts follow the team's smoke runs (`traces/smoke_*.md`); the quotes and debate text were
written for the demo and are not real fact-checks. Any other text gets a "Couldn't verify"
result. Demo checks are kept in the browser's localStorage; History has a "Reset demo data"
button.

Other scripts: `npm run build` (type-check + production build), `npm run lint` (oxlint),
`npm run preview` (serve the build).

## Settings

Copy `.env.example` to `.env.local` to change them. Nothing secret goes here: it all ends up in
the browser.

| Variable | Default | |
|---|---|---|
| `VITE_USE_MOCK` | `true` | `false` calls the Python API at `/api` (proxied to `localhost:8000`) |
| `VITE_MOCK_SPEED` | `1` | demo playback speed; `3` = three times faster |

## Screens

| Route | What |
|---|---|
| `/` | Paste a message (optional post date), try an example, recent checks |
| `/checks/:id` | Live progress while running; then the verdict, the message with each claim highlighted, claim cards (debate, judges, all quotes), links between claims, full report, quality checks, run stats, activity log. If the gate held it back: the review form (approve, change labels, reject) |
| `/review` | Checks waiting for a human reviewer, with the gate's reasons |
| `/history` | Every check, filter by status, search |

## Code layout

```
src/
  api/
    types.ts        TypeScript copies of src/schemas.py (+ the web API's CheckRun contract)
    client.ts       the Api interface; picks mock or HTTP from VITE_USE_MOCK
    http.ts         client for the Python API (phase 6; endpoints listed at the top)
    mock.ts         in-browser fake backend (localStorage)
    mockTimeline.ts turns a finished run back into the progress events the pipeline emits
    fixtures/       demo runs, built from short specs by build.ts
  lib/
    rules.ts        code rules copied from the pipeline (overall label, headlines, budgets)
    progress.ts     progress events -> steps, per-claim status, activity feed
    labels.ts       colours, icons and wording for labels, stances, sides, tools
    evidence.ts     numbering evidence and finding [ev_...] references in agent text
  components/       UI pieces (VerdictHero, ClaimCard, DebateView, JudgeView, ReviewPanel, ...)
  pages/            one file per route
  hooks/            useCheck (one run + live events), useChecks (the list)
```

## Connecting the real pipeline (phase 6)

The UI only talks to `src/api/client.ts`. The FastAPI wrapper has to serve the endpoints listed
in `src/api/http.ts` and return `CheckRun` objects as defined in `src/api/types.ts`. Progress
comes from the pipeline's own trace events (`node_start`/`node_end` from `@traced`,
`debate_turn`, `tool_call`, `sub_judge`, ...) streamed over server-sent events, plus two the API
adds: `claims` (after the Claim Finder) and `run_status` (last event). The human-review step maps
to `run_post(review=...)`: the API's reviewer callback waits until `POST /review` arrives.
