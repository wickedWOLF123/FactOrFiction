# Fact or Fiction web app

React + TypeScript + Tailwind CSS front end for the fact-checking pipeline. A parent pastes a
forwarded message and gets a plain answer with sources; fact-checkers can open every step
(claims, the Supporter vs Skeptic debate, both judges, citation check, run stats) and work the
human-review queue.

## Run it

Needs Node 20+ (tested with Node 22). Run `npm install` in `web/` once.

### Demo mode (no backend, no keys)

```bash
npm run dev        # http://localhost:5173
```

Replays four **real checks, recorded from the pipeline and not edited** (`src/api/recorded/`),
sped up to about 15 seconds. Answers, quotes and sources are what the pipeline produced, mistakes
included. It never checks anything itself: any other message is refused. Changing a label in a
demo review swaps the label but does not rewrite the explanation. Demo runs are kept in
localStorage; History has "Reset demo data".

### Real mode

Two terminals:

```bash
uv run python -m src.app.api     # from the repo root: the API on http://127.0.0.1:8000
npm run dev:api                  # from web/: the UI on http://localhost:5173
```

(Without uv on your PATH, use `.venv/Scripts/python -m src.app.api` on Windows or
`.venv/bin/python -m src.app.api` elsewhere.)

The API reads the root `.env`:

- `OPENAI_API_KEY`, `OPENAI_BASE_URL` and `REAL_MODEL`. With a gateway: its full `https://`
  address and the model name in the form the gateway expects. With OpenAI directly: leave
  `OPENAI_BASE_URL` out and set `REAL_MODEL=gpt-5-nano`. Do not write `None`; leave a setting
  out instead.
- `TAVILY_API_KEY` for web search (without it: Wikipedia only).
- `LOCAL_SEARCH` is ignored: the app always searches the live web.
- With `LANGSMITH_TRACING=true` every message people paste is also sent to LangSmith. Set it to
  `false` unless you want that; the home page says which one is on.

One check takes one to three minutes and, for a two-claim post, about 110-135k tokens and 16
searches with `gpt-5-nano` (Nov 2026).

**Images and recordings** (real mode only; demo mode refuses them): the home page takes up to 2
images (PNG, JPEG, WebP, 10 MB each) and 1 audio or video clip (MP3, WAV, M4A, MP4, 25 MB; the
first 3 minutes are listened to). They are sent as one multipart `POST /api/checks` with the
header `X-IsThisReal: 1`. Without that header a cross-site form could start checks, because
multipart forms need no CORS preflight. The server types each file by its content, saves it
under `data/web_uploads/<run id>/` with a generated name, and serves it back only to that check's
page (`GET /api/checks/{id}/media/{n}`). Audio needs `uv sync --extra audio` on the server; the
check page shows the text read from each image, its description and the transcript.

Other scripts: `npm run build` (type-check + production build), `npm run lint` (oxlint).

## Limits of the prototype

- **No login.** The API listens on localhost only, and anyone who can reach it can use the review
  form. Add authentication before putting it on a network.
- Finished checks are saved in `data/web_runs/` and survive a restart. A check that is running or
  waiting for review when the server stops is marked Failed (the graph's checkpoints are in
  memory).
- Two checks run at once; more wait in line, up to ten.

## Screens

| Route | What |
|---|---|
| `/` | Paste a message and/or add a screenshot or voice message (optional post date), try an example, recent checks |
| `/checks/:id` | Live progress; then the verdict, the message with each claim highlighted, what was read from images / heard in recordings, claim cards (debate, judges, all quotes; a "from the image" / "from the audio" tag when the claim came from media), links between claims, full report, quality checks, run stats, activity log. The review form if the gate held it back. In real mode, "Compare with a single agent": runs the single-agent baseline on the same claims and shows labels, sources, time, tokens and searches for both. If nothing could be checked (AI or search down): a "was not checked" page instead of an answer |
| `/review` | Checks waiting for a human reviewer, with the gate's reasons |
| `/history` | Every check, filter by status, search |

## Code layout

```
src/
  api/
    types.ts        TypeScript copies of src/schemas.py + the web API's own types
    client.ts       the Api interface; picks demo or HTTP from VITE_USE_MOCK
    http.ts         client for the Python API
    mock.ts         demo mode: replays recordings, keeps runs in localStorage
    recorded/       recorded checks, made with scripts/export_demo_run.py
    examples.ts     the example messages on the home page
  lib/
    rules.ts        code rules copied from the pipeline (overall label, headlines, budgets)
    progress.ts     progress events -> steps, per-claim status, activity feed
    labels.ts       colours, icons and wording for labels, stances, sides, tools
    evidence.ts     numbering evidence and finding [ev_...] references in agent text
  components/       UI pieces (VerdictHero, ClaimCard, DebateView, JudgeView, ReviewPanel, ...)
  pages/            one file per route
  hooks/            useCheck (one run + live events), useChecks (the list)
```

Change a model in `src/schemas.py`? Update `types.ts` too.

## The API

`src/app/api.py` lists the endpoints; `src/app/runs.py` runs the checks. Both only watch the
pipeline from outside, so the graph and agents are unchanged. Progress events are the pipeline's
own trace events over server-sent events (error texts removed), plus `claims` (after the Claim
Finder) and `run_status` (last event). Tests: `tests/test_web_api.py`.

`POST /api/checks/{id}/baseline` (JSON body, answers 202) starts the single-agent comparison for a
finished check (`src/app/compare.py`); the result is saved with the check under `baseline`.
Tests: `tests/test_web_compare.py`.

To record a new demo check, run it in real mode, then:

```bash
uv run python scripts/export_demo_run.py data/web_runs/run_<id>.json <name>
```

and add the name to `src/api/recorded/index.ts` and the message to `src/api/examples.ts`.
