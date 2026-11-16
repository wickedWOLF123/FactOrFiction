# AVeriTeC eval data: setup

Written so a person or a coding agent can follow it step by step. The goal is for everyone to
end up with the **same 200 claims** and the **same search documents**.

## What you get

| Path | What | In git? |
|---|---|---|
| `configs/averitec_dev_subset.json` | the frozen 200-claim subset (indices into `dev.json`, seed 0) | yes |
| `data/averitec/dev.json` | AVeriTeC dev set, 500 claims (~2 MB) | no (gitignored) |
| `data/averitec/knowledge_store/<index>.json` | pre-scraped search documents per claim (~80 MB each, 15 GB for 200) | no (gitignored) |

## Steps

Run these from the repo root. Requires `uv` and about 16 GB of free disk.

```bash
git pull
uv sync

# 1. dev.json (does NOT touch the frozen subset)
uv run python scripts/fetch_averitec.py

# 2. knowledge-store files for the 200 subset claims only (~5 GB download, ~10 min on fast wifi)
#    Reads byte ranges out of the 11.5 GB zip on Hugging Face instead of downloading it all.
#    Safe to re-run: files already present are skipped.
uv run python scripts/fetch_averitec_ks.py

# 3. verify
uv run python -m src.eval.averitec
```

Step 3 should print:

```
200 claims  labels: {'Refuted': 122, 'Conflicting Evidence/Cherrypicking': 15, 'Not Enough Evidence': 14, 'Supported': 49}
example: [0] In a letter to Steve Jobs, Sean Connery refused to appear in an apple commercial.  (2020-10-31)
knowledge store: .../data/averitec/knowledge_store  missing files: 0/200
```

If the label counts differ, your `configs/averitec_dev_subset.json` is not the committed one.
If `missing files` is above 0, re-run step 2.

## Rules (do not break these)

- **Do not regenerate the subset.** Never pass `--force-subset` to `fetch_averitec.py` and do
  not edit `configs/averitec_dev_subset.json`. If the subset needs to change (for example,
  `--min-per-label 25` for more small-label examples), agree on it with the team first, then
  one person regenerates and commits it.
- **Indices are original `dev.json` positions.** Claim 300 always reads `knowledge_store/300.json`.
- **Gold stays out of the system.** `load_averitec()` returns `EvalItem(post, gold)`. The
  pipeline gets only `item.post`. `item.gold` (label, justification, gold QA, fact-check URL)
  is for scoring only.
- Search over these files runs when `.env` has `LOCAL_SEARCH=true` (and optionally
  `AVERITEC_KS_DIR` if you keep the files elsewhere).

## Options

- All 500 dev claims instead of 200: `uv run python scripts/fetch_averitec_ks.py --all`
  (~12 GB download, ~38 GB on disk).
- Store the files elsewhere: set `AVERITEC_KS_DIR=/path/to/folder` in `.env` before step 2.

## Usage

```python
from src.eval.averitec import load_averitec

items = load_averitec()          # 200 EvalItems, frozen subset
item = items[0]
item.post.text                   # claim text  -> give to the pipeline
item.post.claim_date             # date filter for search
item.post.ks_claim_id            # which knowledge_store file search reads
item.gold.label                  # scoring only
```
