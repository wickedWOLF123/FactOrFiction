"""AVeriTeC loader: dev.json -> EvalItems, gold labels kept separate from what agents see.

    items = load_averitec()                       # uses configs/averitec_dev_subset.json
    for it in items:
        it.post          # Post(text=claim, claim_date, source="averitec", ks_claim_id=<index>)
        it.gold.label    # only for scoring; never put this in a prompt

Files (data/ is gitignored):
    data/averitec/dev.json                         (scripts/fetch_averitec.py downloads it)
    data/averitec/knowledge_store/<index>.json     (AVERITEC_KS_DIR overrides the folder)

The knowledge-store file for a claim is named by the claim's position in the FULL dev.json.
Subsetting must keep that original position: claim 300 always reads 300.json.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.schemas import Post

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_PATH = REPO_ROOT / "data" / "averitec" / "dev.json"
SUBSET_PATH = REPO_ROOT / "configs" / "averitec_dev_subset.json"  # committed: same claims for all
LABELS = ("Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking")


class AveritecGold(BaseModel):
    """Everything the system must NOT see. The URL fields point at the real fact-check."""

    model_config = ConfigDict(extra="ignore")

    label: str
    justification: str = ""
    questions: list[dict[str, Any]] = []  # gold QA evidence, for the AVeriTeC scorer
    original_claim_url: str | None = None
    fact_checking_article: str | None = None
    cached_original_claim_url: str | None = None
    speaker: str | None = None
    reporting_source: str | None = None
    claim_types: list[str] = []
    fact_checking_strategies: list[str] = []


class EvalItem(BaseModel):
    ks_claim_id: int  # original index in dev.json
    post: Post        # what the pipeline gets
    gold: AveritecGold


def parse_claim_date(value: str | None) -> date | None:
    """AVeriTeC dates are day-month-year, e.g. '31-10-2020'."""
    if not value:
        return None
    for fmt in ("%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            pass
    return None


def load_dev(path: Path | str = DEV_PATH) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: uv run python scripts/fetch_averitec.py")
    return json.loads(path.read_text(encoding="utf-8"))


def to_item(index: int, row: dict) -> EvalItem:
    post = Post(
        post_id=f"averitec-dev-{index}",
        text=row["claim"],  # claim text only: no speaker/source, so we score the claim alone
        claim_date=parse_claim_date(row.get("claim_date")),
        source="averitec",
        ks_claim_id=index,
    )
    return EvalItem(ks_claim_id=index, post=post, gold=AveritecGold.model_validate(row))


def stratified_subset(rows: list[dict], n: int, seed: int = 0,
                      min_per_label: int = 0) -> list[int]:
    """Pick n claim indices with the dev set's label proportions (largest-remainder rounding),
    optionally guaranteeing `min_per_label` of each label. Deterministic for a given seed.
    Returns ORIGINAL indices into dev.json, sorted."""
    by_label: dict[str, list[int]] = {lab: [] for lab in LABELS}
    for i, r in enumerate(rows):
        by_label.setdefault(r["label"], []).append(i)
    total = len(rows)
    quota = {lab: max(min_per_label, len(ix) * n / total) for lab, ix in by_label.items()}
    base = {lab: min(int(q), len(by_label[lab])) for lab, q in quota.items()}
    remainder = n - sum(base.values())
    for lab in sorted(quota, key=lambda lab: quota[lab] - int(quota[lab]), reverse=True):
        if remainder <= 0:
            break
        if base[lab] < len(by_label[lab]):
            base[lab] += 1
            remainder -= 1
    rng = random.Random(seed)
    chosen = [i for lab, ix in by_label.items() for i in rng.sample(ix, base[lab])]
    return sorted(chosen)


def save_subset(indices: list[int], rows: list[dict], *, seed: int, path: Path | str = SUBSET_PATH,
                min_per_label: int = 0) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(rows[i]["label"] for i in indices)
    path.write_text(json.dumps({
        "dataset": "AVeriTeC dev", "n": len(indices), "seed": seed,
        "min_per_label": min_per_label, "label_counts": dict(counts), "indices": indices,
    }, indent=1))
    return path


def load_subset(path: Path | str = SUBSET_PATH) -> list[int]:
    return json.loads(Path(path).read_text())["indices"]


def load_averitec(
    dev_path: Path | str = DEV_PATH,
    subset_path: Path | str | None = SUBSET_PATH,
    *,
    n: int = 200,
    seed: int = 0,
    min_per_label: int = 0,
) -> list[EvalItem]:
    """Load the frozen subset if it exists; otherwise create it (and save it)."""
    rows = load_dev(dev_path)
    if subset_path is not None and Path(subset_path).exists():
        indices = load_subset(subset_path)
    else:
        indices = stratified_subset(rows, n, seed, min_per_label)
        if subset_path is not None:
            save_subset(indices, rows, seed=seed, path=subset_path, min_per_label=min_per_label)
    return [to_item(i, rows[i]) for i in indices]


def missing_ks_files(items: list[EvalItem], ks_dir: Path | str) -> list[int]:
    ks_dir = Path(ks_dir)
    return [it.ks_claim_id for it in items if not (ks_dir / f"{it.ks_claim_id}.json").exists()]


if __name__ == "__main__":
    import os

    items = load_averitec()
    print(f"{len(items)} claims  labels: {dict(Counter(it.gold.label for it in items))}")
    print(f"example: [{items[0].ks_claim_id}] {items[0].post.text}  ({items[0].post.claim_date})")
    ks = Path(os.getenv("AVERITEC_KS_DIR") or REPO_ROOT / "data" / "averitec" / "knowledge_store")
    missing = missing_ks_files(items, ks)
    print(f"knowledge store: {ks}  missing files: {len(missing)}/{len(items)}")
