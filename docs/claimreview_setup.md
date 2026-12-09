# ClaimReview2024+ eval data: setup

300 claims from fact-check articles dated November 2023 or later; about 140 have an image.
A second source that is not AVeriTeC, with both image and text-only claims.

**Status (Dec 1): fetched and checked against the real file.** The subset is frozen and a
3-claim dry run was made.

## Access

The dataset is gated: [huggingface.co/datasets/MAI-Lab/ClaimReview2024plus](https://huggingface.co/datasets/MAI-Lab/ClaimReview2024plus).

1. Log in on Hugging Face, open the page and accept the terms. Wait for the approval.
2. Create a token (Settings, Access Tokens, type "Read").
3. Put it in `.env` as `HF_TOKEN=...` (`HF_API_KEY=...` works too). Never commit or print it.

## Licence and terms

The card says Apache-2.0 for the annotations, research and non-commercial use, and that the
images are copyrighted and must not be republished. **Never commit the images, and do not put
them in slides, the web demo or its recordings.** Run scored runs with `LANGSMITH_TRACING=false`.
The card also says the benchmark is superseded by VeriTaS (ACL 2026); we use it as planned and
say so in the report.

## What you get

| Path | What | In git? |
|---|---|---|
| `configs/claimreview_subset.json` | the frozen subset: 20 claims with an image + 20 text-only (seed 0) | yes, once created |
| `data/claimreview2024/test.json` | the 300 claims | no (gitignored) |
| `data/claimreview2024/...` | only the images of the subset claims | no (gitignored) |

## Steps

```bash
uv sync

# 1. check the token and the format (prints counts only, no claim text)
uv run python scripts/fetch_claimreview.py --inspect

# 2. test.json, the frozen subset and its images
uv run python scripts/fetch_claimreview.py

# 3. verify
uv run python -m src.eval.claimreview
```

Format (the real file, 300 rows): `{"id", "text", "image": "imgs/<name>" or null, "label",
"date": "2024-01-31T00:00:00Z" or null, "author", "review": [{"publisher", "url", ...}]}`.

| | Count |
|---|---|
| refuted / supported / misleading / not enough information | 134 / 91 / 55 / 20 |
| with an image / text only | 140 / 160 |
| with a date | 199 (the other 101 are left out of the subset) |
| with an image and a date | 88: refuted 72, misleading 9, supported 4, not enough information 3 |

The frozen subset (40 claims): Refuted 12, Conflicting 11, Supported 9, Not Enough Evidence 8.
The image group cannot be balanced: only 4 dated image claims are `supported` and 3 are
`not enough information`.

## Label mapping

| ClaimReview2024+ | Ours |
|---|---|
| supported | Supported |
| refuted | Refuted |
| not enough information | Not Enough Evidence |
| misleading | Conflicting Evidence/Cherrypicking |

`misleading` has no exact match among our four labels; Conflicting Evidence/Cherrypicking is the
closest (decided Nov 30; DEFAME's own loader maps it the same way). State this in the report
and show the confusion matrix so the effect is visible. The loader applies the mapping:
`item.gold.label` is our label, `item.gold.original_label` the dataset's.

## How the subset is chosen

20 claims with an image and 20 without, each group spread evenly over the four labels (a small
label gives what it has). Only claims with a label we can map and a date: the claim-date filter
must be on for live search, so **claims with no date are left out**. A claim whose image is
missing or unreadable is left out and another is drawn; the subset file lists them. Only the
first 2 images of a claim are used (the Media Agent's limit).

## Search and leakage

No knowledge store: live search (Tavily; Wikipedia when Tavily is unavailable), about 7
searches per claim for the full system. The guard's fact-check blocklist and the claim-date
filter are on; web archives are blocked too. Each claim's `review` field names its fact-check
articles, so every site that published one (89 sites, from all 300 claims) is added to the
blocklist; for a general news site only its fact-check section is blocked. `date` is the
claim's date: where a review date exists it is the same day or later in 168 of 173 cases, so
the date filter also keeps the fact-check out. Still read a few traces by hand after a run.

## Running it

```bash
export LANGSMITH_TRACING=false
uv run python -m src.eval.runner --system full --dataset claimreview --run-name NAME --limit 3
uv run python -m src.eval.runner --system single --dataset claimreview --run-name NAME --limit 3
uv run python -m src.eval.score --run-name NAME
uv run python -m src.eval.confusion --run-name NAME
```
