# AVerImaTeC eval data: setup

Image-text claims (a claim plus 1 or 2 images), used to test the Media Agent on real posts.

## What you get

| Path | What | In git? |
|---|---|---|
| `configs/averimatec_subset.json` | the frozen 20-claim subset (seed 0) | yes |
| `data/averimatec/val.json`, `train.json` | 152 + 793 claims (~2.6 MB) | no (gitignored) |
| `data/averimatec/images/*.jpg` | only the images of the 20 subset claims (~2 MB) | no (gitignored) |

Source: [huggingface.co/datasets/Rui4416/AVerImaTeC](https://huggingface.co/datasets/Rui4416/AVerImaTeC)
(public, no login). Paper: Cao et al., NeurIPS 2025 Datasets and Benchmarks, arXiv 2505.17978.

## Licence and terms

CC-BY-NC-4.0: research and non-commercial use, with credit. The images come from social media
and fact-check articles and belong to their owners. **Never commit the images, and do not put
them in slides, the web demo or its recordings.** Run scored runs with `LANGSMITH_TRACING=false`
so the images are not sent to LangSmith.

## Steps

```bash
uv sync
uv run python scripts/fetch_averimatec.py     # JSON + the subset's images (~65 MB of range reads)
uv run python -m src.eval.averimatec          # verify
```

The verify step should print:

```
20 claims  labels: {'Supported': 5, 'Not Enough Evidence': 5, 'Refuted': 6, 'Conflicting Evidence/Cherrypicking': 4}
... claims with a missing image: 0/20
```

## How the subset was chosen

- The labels are the same four strings as AVeriTeC, so there is no label mapping.
- The dataset is very skewed: 897 of 945 claims are Refuted (17 Supported, 24 Not Enough
  Evidence, 7 Conflicting). A sample with the natural proportions would have almost no
  non-Refuted claims, so the subset takes 5 per label where it can. Conflicting has only 4
  usable claims; the missing one goes to Refuted. **Accuracy on this subset is therefore not
  comparable with numbers reported on the full dataset.**
- Claims come from val AND train. We train nothing on either, and val alone has 1 Conflicting
  and 4 Supported claims.
- Only claims with 1 or 2 images (the Media Agent's limit) and a date. 0 claims were skipped
  for a missing or unreadable image.
- A claim's id is one integer: its position in `val.json`, or 1000 + its position in
  `train.json`.
- **Do not regenerate the subset** (`--force-subset`) without agreeing with the team first.

## Search and leakage

There is no knowledge store in our setup (the shared-task store exists only for val/test), so
these claims run on **live search** (Tavily; Wikipedia when Tavily is unavailable). Every claim
comes from a fact-check article, so a live search could find the answer directly. Controls:

- The guard's fact-check blocklist, plus every site that published one of the dataset's
  fact-checks (61 entries, built by `fact_check_sites()` from all 945 claims). For a general
  news site only its fact-check section is blocked (`usatoday.com/story/news/factcheck`,
  `indiatoday.in/fact-check`); a dedicated fact-checker is blocked whole. Web archives
  (`archive.org` and others) are blocked too, because the dataset's article links are archive
  copies.
- The claim-date filter is on: every claim has a date, and results dated after it are dropped.
  Results with no date are kept (`unknown_date_policy: keep`, same as the live demo).
- Each record counts what the guard dropped; the score table reports it.

## Running it

```bash
export LANGSMITH_TRACING=false
uv run python -m src.eval.runner --system full --dataset averimatec --run-name NAME
uv run python -m src.eval.runner --system single --dataset averimatec --run-name NAME
uv run python -m src.eval.runner --system full_no_media --dataset averimatec --run-name NAME
uv run python -m src.eval.score --run-name NAME
uv run python -m src.eval.confusion --run-name NAME
```

`full` reads the image with the Media Agent and appends its text to the claim. `single` gets
the image itself. `full_no_media` is `full` without the Media Agent's text; the score table
compares the two. About 7 searches per claim for the full system and 5 for the single agent.

## Usage

```python
from src.eval.averimatec import load_averimatec

item = load_averimatec()[0]
item.post.text        # claim text       -> give to the pipeline
item.post.media       # the image(s)     -> give to the pipeline
item.post.claim_date  # date filter for search
item.gold.label       # scoring only; item.gold.article is the fact-check itself
```
