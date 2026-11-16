"""Download AVeriTeC dev.json and freeze the eval subset.

    uv run python scripts/fetch_averitec.py              # dev.json + 200-claim subset (seed 0)
    uv run python scripts/fetch_averitec.py --n 200 --seed 0 --min-per-label 0

The knowledge store (one 11.5 GB zip for all 500 dev claims) is NOT downloaded here. Get
data_store/knowledge_store/dev_knowledge_store.zip from huggingface.co/chenxwh/AVeriTeC,
unzip it, and point AVERITEC_KS_DIR at the folder holding 0.json ... 499.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.averitec import DEV_PATH, SUBSET_PATH, load_dev, save_subset, stratified_subset  # noqa: E402

DEV_URL = "https://huggingface.co/chenxwh/AVeriTeC/resolve/main/data/dev.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-per-label", type=int, default=0)
    ap.add_argument("--force-subset", action="store_true", help="overwrite the frozen subset")
    a = ap.parse_args()

    if not DEV_PATH.exists():
        DEV_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {DEV_URL}")
        with httpx.stream("GET", DEV_URL, follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            DEV_PATH.write_bytes(r.read())
    rows = load_dev()
    print(f"dev.json: {len(rows)} claims")

    if SUBSET_PATH.exists() and not a.force_subset:
        print(f"subset already frozen at {SUBSET_PATH} (use --force-subset to redo)")
        return
    idx = stratified_subset(rows, a.n, a.seed, a.min_per_label)
    path = save_subset(idx, rows, seed=a.seed, min_per_label=a.min_per_label)
    print(f"saved {len(idx)} indices to {path}")


if __name__ == "__main__":
    main()
