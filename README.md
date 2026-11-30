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
  baselines/   single-agent loop, majority vote
  eval/        dataset loaders, scorers, eval runner
  app/         web API for web/ (api.py, runs.py), human review queue; Telegram bot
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
