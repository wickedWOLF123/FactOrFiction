"""Rate the Media Agent's speech-to-text on real fact-check videos (VeriTaS).

    uv sync --extra audio --inexact
    uv run python scripts/stt_check.py                       # base and small.en against large-v3
    uv run python scripts/stt_check.py --models base --reference small.en

The clips are the claims in configs/veritas_stt_subset.json: videos about something a person
said, with no AI-generated / manipulated tag. Each clip goes through the same code path as a
forwarded reel (src/agents/media.py: same decoding, same cut at max_audio_seconds), once per
Whisper model.

VeriTaS has no transcripts, so there is no true reference. The score is the word error rate
(WER) against the transcript of a much larger Whisper model (large-v3): "how far is our small
model from the best one we can run", not "how far from the truth". Read the transcripts too.

Output (data/ is gitignored; transcripts of dataset videos must not be committed):
    data/eval/stt_check/results.json, report.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.media import resolve, whisper_transcribe  # noqa: E402
from src.config import load_budgets  # noqa: E402
from src.eval.veritas import STT_SUBSET_PATH, load_veritas  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "eval" / "stt_check"


def words(text: str) -> list[str]:
    """Lower case, no punctuation, so 'U.S.' and 'us' or 'Okay,' and 'okay' count the same."""
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower().replace("-", " ")).replace("'", "").split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance (substitutions + insertions + deletions)."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def wer(reference: str, hypothesis: str) -> float | None:
    """Word error rate; None when the reference has no words."""
    ref = words(reference)
    return round(edit_distance(ref, words(hypothesis)) / len(ref), 3) if ref else None


def run_model(model: str, items: list) -> dict[int, dict]:
    limits = load_budgets().media.model_copy(update={"whisper_model": model})
    out = {}
    for it in items:
        video = next(m for m in it.post.media if m.kind != "image")
        t0 = time.perf_counter()
        try:
            t = whisper_transcribe(resolve(video.path), limits)
            out[it.ks_claim_id] = {"text": t.text, "language": t.language, "seconds": t.seconds,
                                   "truncated": t.truncated,
                                   "took": round(time.perf_counter() - t0, 1)}
        except Exception as e:  # one bad file must not stop the check
            out[it.ks_claim_id] = {"error": f"{type(e).__name__}: {e}",
                                   "took": round(time.perf_counter() - t0, 1)}
        print(f"  {model:9s} claim {it.ks_claim_id}: {out[it.ks_claim_id]['took']} s",
              flush=True)
    return out


def report(items: list, results: dict[str, dict], models: list[str], reference: str) -> str:
    lines = [f"# Speech-to-text check ({len(items)} VeriTaS videos)", "",
             f"WER = word error rate against the `{reference}` transcript (not a human one).", "",
             "| Claim | Clip (s) | Lang | Ref words | " + " | ".join(
                 f"{m} WER | {m} time (s)" for m in models) + " |",
             "|---|---|---|---|" + "---|---|" * len(models)]
    summary: dict[str, list[float]] = {m: [] for m in models}
    for it in items:
        cid = it.ks_claim_id
        ref = results[reference][cid]
        cells = []
        for m in models:
            r = results[m][cid]
            w = None if "error" in r or "error" in ref else wer(ref["text"], r["text"])
            r["wer"] = w
            if w is not None:
                summary[m].append(w)
            cells.append(f"{'-' if w is None else f'{w:.0%}'} | {r['took']}")
        lines.append(f"| {cid} | {ref.get('seconds', '-')}{'*' if ref.get('truncated') else ''} "
                     f"| {ref.get('language', '-')} | {len(words(ref.get('text', '')))} | "
                     + " | ".join(cells) + " |")
    lines += ["", "\\* longer than the limit: only the first part was transcribed.", ""]
    for m in models:
        if summary[m]:
            lines.append(f"- **{m}**: mean WER {mean(summary[m]):.0%}, median "
                         f"{median(summary[m]):.0%}, worst {max(summary[m]):.0%} "
                         f"({len(summary[m])} clips with speech in the reference)")
    lines += ["", "## Transcripts", ""]
    for it in items:
        lines += [f"### Claim {it.ks_claim_id}", "", f"Claim: {it.post.text}", ""]
        for m in [reference, *models]:
            r = results[m][it.ks_claim_id]
            lines += [f"**{m}**: {r.get('text') or r.get('error') or '(no speech found)'}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base", "small.en"])
    ap.add_argument("--reference", default="large-v3")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    items = load_veritas(STT_SUBSET_PATH)[: a.limit]
    results = {}
    for model in [a.reference, *a.models]:
        print(f"{model}:", flush=True)
        results[model] = run_model(model, items)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = report(items, results, a.models, a.reference)
    (OUT_DIR / "report.md").write_text(text)
    (OUT_DIR / "results.json").write_text(json.dumps(
        {"reference": a.reference, "configured_model": load_budgets().media.whisper_model,
         "results": results}, indent=1))
    print(text.split("## Transcripts")[0])
    print(f"wrote {OUT_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
