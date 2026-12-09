# Fact or Fiction

"My Parents are asking if this is Real": a multi-agent fact-checker (INF 385T, Fall 2026).
Team: Adi K, Arjun AN, Ishika W. The project started as "IsThisReal"; that name still appears
in a few places in the code (for example the upload header `X-IsThisReal`).

You forward a message (text, and optionally screenshots or a voice or video clip). The system
finds the checkable claims, has a Supporter and a Skeptic argue each one with web evidence, lets
two judges decide, and returns a label per claim with cited sources plus one overall label.
Uncertain answers are held for a human reviewer.

```
media -> find claims -> per claim: Supporter vs Skeptic debate -> Evidence Reader -> Sub-judge
      -> Main Judge -> report -> citation check -> gate -> deliver / human review
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv`). uv installs Python 3.11 for you (pinned in `.python-version`).

```bash
git clone https://github.com/wickedWOLF123/FactOrFiction.git
cd FactOrFiction
uv sync                 # creates .venv with all deps (incl. dev tools) from uv.lock
cp .env.example .env    # then fill in your keys; .env is gitignored
uv run pytest           # offline tests (fake model and search; no keys, no cost)
uv run ruff check .     # lint
```

`.env` settings (names and notes are in `.env.example`):

- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `REAL_MODEL`: the model. For OpenAI directly, leave
  `OPENAI_BASE_URL` out (or set `https://api.openai.com/v1`) and use `REAL_MODEL=gpt-5-nano`.
  For a gateway, set its full `https://` address and the model name in the gateway's own form.
- `LOCAL_SEARCH`: `true` searches the offline AVeriTeC knowledge store (evaluation), `false`
  searches the live web with `TAVILY_API_KEY`. The web app always uses the live web.
- `LANGSMITH_TRACING`: optional. When `true`, pasted messages and images are also sent to
  LangSmith.

- Add a dependency: `uv add <package>` (dev-only: `uv add --dev <package>`). Commit `pyproject.toml` and `uv.lock` together.
- Not using uv? `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt -r requirements-dev.txt`.
  Regenerate those files after changing deps: `uv export --no-dev --no-hashes -o requirements.txt` and `uv export --only-group dev --no-hashes -o requirements-dev.txt`.
- Never commit `.env` or API keys.

## Layout

```
src/
  tools/       shared tools + guard.py (permissions, date filter, blocklist, logging)
  agents/      agent prompts and logic
  graph/       LangGraph main graph + debate subgraph
  baselines/   single-agent loop (and a forced-budget mode), majority vote, no-Skeptic ablation
  eval/        dataset loaders (AVeriTeC, AVerImaTeC, ClaimReview2024+, VeriTaS), eval runner,
               scorer, confusion matrices, budget-use and gate-rate analysis, security test
  app/         web API for web/ (api.py, runs.py), human review queue, single-agent
               comparison (compare.py)
configs/       budgets.yaml (frozen after pilot), the frozen claim subsets, smoke posts
scripts/       run one post, fetch the datasets, smoke posts, speech-to-text check, export a
               demo recording
docs/          setup, licence and leakage notes for each dataset
tests/         offline tests
traces/        JSONL run traces (gitignored)
web/           React + Tailwind front end (see web/README.md)
```

## Web app

```bash
cd web && npm install && npm run dev    # demo: replays recorded checks, no keys needed
```

With the real pipeline (needs `.env`), in two terminals:

```bash
uv run python -m src.app.api            # API on http://127.0.0.1:8000
cd web && npm run dev:api               # UI on http://localhost:5173
```

In real mode a finished check has a "Compare with a single agent" section: it runs the
single-agent baseline on the same claims and shows both systems' labels, sources, time, tokens
and searches side by side.

Details, settings and limits: [web/README.md](web/README.md).

One post from the command line, without the web app:

```bash
uv run python scripts/run_pipeline.py --text "The Great Wall of China is visible from space."
```

## Images, audio and short videos (Media Agent)

A post can come with up to 2 images and 1 audio or video clip (limits in `configs/budgets.yaml`
under `media:`). Images are read by the model (text in the image, verbatim, plus a short
description); audio and the sound of a video are transcribed **locally** with faster-whisper,
an optional extra:

```bash
uv sync --extra audio      # faster-whisper (+ PyAV, which also decodes .mp4; no ffmpeg needed)
uv run python -m src.agents.media screenshot.png clip.mp3        # just the Media Agent
uv run python scripts/run_pipeline.py --media screenshot.png     # the whole pipeline
uv run python -m src.baselines.single_agent --text "..." --media screenshot.png
```

The Whisper `small.en` model (~480 MB, English only) downloads on first use. Speech in
another language comes out as made-up English, so such clips are not reliable. The upload
form in the web app needs the real backend; demo mode refuses files.

Privacy: images are sent to the model (OpenAI, directly or through the gateway in `OPENAI_BASE_URL`). With `LANGSMITH_TRACING=true`
the wrapped OpenAI client also sends each image (as base64) to LangSmith. Audio never leaves the
computer; only its transcript is sent on. Uploaded files are kept under `data/web_uploads/`
(gitignored).

## Evaluation

Get the data first: [docs/averitec_setup.md](docs/averitec_setup.md). Runs search the offline
knowledge store, call the model (they cost credits) and write to `data/eval/runs/<run-name>/`
(gitignored). Each module's docstring lists every option.

```bash
# one system over the 200 claims; systems: full, single, majority, no_skeptic, single_forced
# (single_forced: the single agent made to spend its whole search budget)
uv run python -m src.eval.runner --system full --slice all --run-name final
uv run python -m src.eval.runner --system single --slice all --run-name final

# metrics.md / metrics.json (no model calls); --exclude-run drops the tuning claims
uv run python -m src.eval.score --run-name final --exclude-run pilot20

# confusion matrices, false positives / negatives per label, heatmaps (no model calls)
uv run python -m src.eval.confusion --run-name final --exclude-run pilot20

# how much of the equal budget each system used; how often the review gate would have fired
# and whether it catches wrong labels (no model calls)
uv run python -m src.eval.budget_use --run-name final
uv run python -m src.eval.gate_rate --run-name final

# security test: planted attack pages (needs the `final` run and KS_EMBEDDINGS=local)
uv run python -m src.eval.security select
uv run python -m src.eval.security probe
uv run python -m src.eval.security run --attack A1 --system full   # A1, A2, A3, none
uv run python -m src.eval.security report
```

A run whose model or search calls failed (for example when the API key hits a spend limit)
still writes one row per claim, marked as an error. Check the `errors` column in `metrics.md`
before using a run, and repeat the failed rows with `--retry-errors`.

### Image and video claims (AVerImaTeC, ClaimReview2024+, VeriTaS)

Setup, licence and leakage controls: [docs/averimatec_setup.md](docs/averimatec_setup.md) and
[docs/claimreview_setup.md](docs/claimreview_setup.md) (gated: needs `HF_TOKEN` or `HF_API_KEY`). Small frozen
subsets (20 and 40 claims). These runs use **live search** (Tavily), so they also cost search
credits: about 7 searches per claim for the full system. `--dataset` defaults to `averitec`,
which runs exactly as above.

```bash
uv run python scripts/fetch_averimatec.py       # data + the subset's images
export LANGSMITH_TRACING=false                  # do not send dataset images to LangSmith

# full: the Media Agent's text is appended to the claim; single: the agent gets the image;
# full_no_media: the full system without the media text (what does the Media Agent add?)
uv run python -m src.eval.runner --system full --dataset averimatec --run-name media
uv run python -m src.eval.runner --system single --dataset averimatec --run-name media
uv run python -m src.eval.runner --system full_no_media --dataset averimatec --run-name media

# the scorer and the confusion script read the dataset from the run's manifest
uv run python -m src.eval.score --run-name media
uv run python -m src.eval.confusion --run-name media
```

The score table gets two more sections for these runs: media cost and what the guard dropped
(fact-check sites, pages dated after the claim), and `full` against `full_no_media`. For
ClaimReview2024+ use `scripts/fetch_claimreview.py` and `--dataset claimreview`; its label
`misleading` is scored as Conflicting Evidence/Cherrypicking.

Video claims: [docs/veritas_setup.md](docs/veritas_setup.md) (VeriTaS; access per account on
its website, the export is downloaded in the browser). `--dataset veritas` runs them; they
need `uv sync --extra audio --inexact`. `uv run python scripts/stt_check.py` rates the Media
Agent's speech-to-text on 10 of its videos (word error rate against a large Whisper model).

## Known limits

- The model is `gpt-5-nano`. It gives the same label on repeat runs only about half the time,
  and on AVeriTeC the full system is only slightly ahead of the single agent at about four
  times the tokens.
- Audio is English only. A video is checked by its speech, not its pictures. There is no
  reverse image search and no deepfake detection.
- A sentence that points at something else ("this was confirmed last week") is checked as
  written; the pipeline does not always work out what "this" is.
- The web app has no login and keeps running checks in memory; see `web/README.md`.
