# IsThisReal

"My Parents are asking if this is Real": a multi-agent fact-checker (INF 385T, Fall 2026).
Team: Adi K, Arjun AN, Ishika W.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv`). uv installs Python 3.11 for you (pinned in `.python-version`).

```bash
git clone https://github.com/wickedWOLF123/IsThisReal.git
cd IsThisReal
uv sync                 # creates .venv with all deps (incl. dev tools) from uv.lock
cp .env.example .env    # then fill in your keys; .env is gitignored
uv run pytest           # run tests
```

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
  baselines/   single-agent loop, majority vote, no-Skeptic ablation
  eval/        AVeriTeC loader, eval runner, scorer, confusion matrices, security test
  app/         web API for web/ (api.py, runs.py), human review queue
configs/       budgets.yaml (frozen after pilot)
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

Details, settings and limits: [web/README.md](web/README.md).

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

Privacy: images are sent to the model through the course gateway. With `LANGSMITH_TRACING=true`
the wrapped OpenAI client also sends each image (as base64) to LangSmith. Audio never leaves the
computer; only its transcript is sent on. Uploaded files are kept under `data/web_uploads/`
(gitignored).

## Evaluation

Get the data first: [docs/averitec_setup.md](docs/averitec_setup.md). Runs search the offline
knowledge store, call the model (they cost credits) and write to `data/eval/runs/<run-name>/`
(gitignored). Each module's docstring lists every option.

```bash
# one system over the 200 claims; systems: full, single, majority, no_skeptic
uv run python -m src.eval.runner --system full --slice all --run-name final
uv run python -m src.eval.runner --system single --slice all --run-name final

# metrics.md / metrics.json (no model calls); --exclude-run drops the tuning claims
uv run python -m src.eval.score --run-name final --exclude-run pilot20

# confusion matrices, false positives / negatives per label, heatmaps (no model calls)
uv run python -m src.eval.confusion --run-name final --exclude-run pilot20

# security test: planted attack pages (needs the `final` run and KS_EMBEDDINGS=local)
uv run python -m src.eval.security select
uv run python -m src.eval.security probe
uv run python -m src.eval.security run --attack A1 --system full   # A1, A2, A3, none
uv run python -m src.eval.security report
```
