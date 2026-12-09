# VeriTaS eval data: setup

[VeriTaS](https://veritas.mai.informatik.tu-darmstadt.de/) (ACL 2026) is the successor of
ClaimReview2024+: about 118,000 claims from fact-check articles, many with an image or a
**video**. We use it for video claims, and for checking the speech-to-text step of the
Media Agent on real fact-check videos.

**Status (Dec 1):** loader, unpack script and speech-to-text check are built. One export
(2,480 English video claims, JSON only) and the 10 videos of the speech check are on Adi's
machine. No scored run was made.

## Access

Access is per account on the website (request access there; login is a link sent by e-mail).
There is no token, so a script cannot log in. The download starts in the browser:

1. Log in, open **Export**.
2. Choose filters. What we used: has videos, review language `en`, released quarterly split,
   claims.json + media.json, **no media files** (with media it is 26 GB).
3. Download the zip, or copy the download link (valid for one hour).

## Licence and terms

Research use under the terms you accepted on the website. The videos and images are
third-party social media posts and are copyrighted. **Never commit them, and do not put them
or their transcripts in slides, the web demo or its recordings.** Run with
`LANGSMITH_TRACING=false`.

## Steps

```bash
# 1. unpack the JSON export into data/veritas/ (gitignored)
uv run python scripts/fetch_veritas.py --zip ~/Downloads/veritas_export.zip
uv run python scripts/fetch_veritas.py --inspect            # counts only

# 2. freeze a subset (half Supported, half Refuted); it prints the claim ids
uv run python scripts/fetch_veritas.py --subset 20

# 3. on the website, export those claim ids WITH media files, then add the files
uv run python scripts/fetch_veritas.py --zip ~/Downloads/veritas_export.zip --media-only

# 4. verify
uv run python -m src.eval.veritas
```

| Path | What | In git? |
|---|---|---|
| `configs/veritas_subset.json` | frozen eval subset (not created yet) | yes, once created |
| `configs/veritas_stt_subset.json` | the 10 claims of the speech-to-text check | yes |
| `data/veritas/claims.json`, `media.json`, `readme.txt` | the export | no (gitignored) |
| `data/veritas/videos/`, `images/` | media of the subset claims only | no (gitignored) |

## Format and label mapping

`claims.json` is a list of claims: `claim_id`, `text`, `date`, `media` (`type` image or video,
`file_name`), `reviews` (the fact-checks), `verdict`. The export's `readme.txt` lists every field.

VeriTaS has no label strings. Every rating is a score from -1 to +1; the claim's overall
rating is `integrity` (+1 intact, -1 compromised). Our mapping (Adi's assistant chose it on
Dec 1; say so in the report):

| Integrity score | Ours |
|---|---|
| 1/3 or more | Supported |
| -1/3 or less | Refuted |
| in between | Not Enough Evidence |

Nothing maps to Conflicting Evidence/Cherrypicking. In our export: Refuted 1,311, Supported
1,036, no rating 133 (left out), Not Enough Evidence 0. So this is a two-label set for us.

Each video also has an `authenticity` rating with tags `AI-generated`, `Manipulated`, `Forged`
(`gold.authenticity_tags`). Our system does not detect fake media; use the tags to split results.

## Running it

```bash
export LANGSMITH_TRACING=false
uv sync --extra audio --inexact       # videos need the local speech-to-text model
uv run python -m src.eval.runner --system full --dataset veritas --run-name NAME --limit 3
uv run python -m src.eval.score --run-name NAME
```

The Media Agent takes one video of at most 25 MB and reads only its sound track, the first
180 seconds. Claims with more than one video or more than two images are left out of subsets.
Leakage controls are the same as for ClaimReview2024+: live search, claim-date filter, and a
blocklist of every site that published a review in the export, plus web archives.

## Speech-to-text check

```bash
uv sync --extra audio --inexact
uv run python scripts/stt_check.py        # writes data/eval/stt_check/report.md
```

10 claims about something a person said, each with one video that has no fake-media tag.
Each clip goes through the Media Agent's own transcription code with Whisper `base` (our
setting) and `small.en`. There are no human transcripts, so the score is the word error rate
against Whisper `large-v3`: how far our small model is from the best one we can run locally.
