"""ClaimReview2024+ loader: claims with or without an image -> EvalItems, gold kept separate.

    items = load_claimreview()           # uses configs/claimreview_subset.json
    for it in items:
        it.post          # Post(text=claim, claim_date, source="claimreview2024", media=[...])
        it.gold.label    # OUR label (see LABEL_MAP); it.gold.original_label is the dataset's

The dataset is gated on Hugging Face (MAI-Lab/ClaimReview2024plus): accept the terms there, put
a token in .env as HF_TOKEN (or HF_API_KEY), then run scripts/fetch_claimreview.py.

Format (checked against the real file on Dec 1, 2026):
    test.json   300 rows: {"id" (= position), "text", "image": one path "imgs/<name>" or null,
                "label", "date", "author", "review": [the fact-checks: publisher, url, ...]}
    label       refuted 134 | supported 91 | misleading 55 | not enough information 20
    date        "2024-01-31T00:00:00Z", the claim's date; 101 rows have none (left out of the
                subset, so the date filter is always on)
    image       140 rows have one, 160 have none

Label mapping (decided Nov 30): `misleading` -> Conflicting Evidence/Cherrypicking. It is the
closest of our four labels, not an exact match; DEFAME's own loader maps it the same way.

A claim's id is its position in test.json. There is no knowledge store: live search.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from src.schemas import LABELS, MediaItem, Post

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "claimreview2024"  # the Hugging Face repo's files land here
TEST_FILE = "test.json"
SUBSET_PATH = REPO_ROOT / "configs" / "claimreview_subset.json"  # committed: same claims for all

LABEL_MAP = {
    "supported": "Supported",
    "refuted": "Refuted",
    "not enough information": "Not Enough Evidence",
    "misleading": "Conflicting Evidence/Cherrypicking",  # a judgement call: say so in reports
}
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


class ClaimReviewGold(BaseModel):
    """Everything the system must NOT see."""

    model_config = ConfigDict(extra="forbid")

    label: str  # one of OUR four labels
    original_label: str  # the dataset's own label string
    author: str | None = None
    review_urls: list[str] = []  # the fact-checks of this claim


class EvalItem(BaseModel):
    ks_claim_id: int  # position in test.json; no knowledge store
    post: Post
    gold: ClaimReviewGold


def map_label(value: str | None) -> str | None:
    return LABEL_MAP.get((value or "").strip().lower())


def parse_date(value: str | None) -> date | None:
    """'2024-01-31T00:00:00Z' (DEFAME's format) or a plain '2024-01-31'."""
    if not value:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).date()
    except ValueError:
        return None


def find_test_file(data_dir: Path | str = DATA_DIR) -> Path:
    data_dir = Path(data_dir)
    hits = [data_dir / TEST_FILE] if (data_dir / TEST_FILE).exists() else sorted(
        data_dir.rglob(TEST_FILE)) if data_dir.exists() else []
    if not hits:
        raise FileNotFoundError(
            f"{TEST_FILE} not found under {data_dir}. Run: "
            "uv run python scripts/fetch_claimreview.py  (needs HF_TOKEN or HF_API_KEY in .env)")
    return hits[0]


def load_rows(data_dir: Path | str = DATA_DIR) -> list[dict]:
    return json.loads(find_test_file(data_dir).read_text(encoding="utf-8"))


def image_names(row: dict) -> list[str]:
    """The row's image paths as the dataset writes them (a list, a string or nothing)."""
    value = row.get("image")
    if not value:
        return []
    return [value] if isinstance(value, str) else [v for v in value if v]


def image_path(name: str, data_dir: Path | str = DATA_DIR) -> Path:
    """Where a dataset image is on disk. DEFAME resolves the path against the folder ABOVE the
    dataset folder, so try that too, then fall back to the file name under an images/ folder."""
    data_dir = Path(data_dir)
    candidates = [data_dir / name, data_dir.parent / name, data_dir / "images" / Path(name).name]
    candidates.append(data_dir / Path(*Path(name).parts[1:]) if len(Path(name).parts) > 1
                      else data_dir / name)
    return next((p for p in candidates if p.is_file()), candidates[0])


def review_urls(row: dict) -> list[str]:
    return [v["url"] for v in row.get("review") or [] if isinstance(v, dict) and v.get("url")]


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def to_item(index: int, row: dict, data_dir: Path | str = DATA_DIR, *,
            max_images: int = 2) -> EvalItem:
    label = map_label(row.get("label"))
    if label is None:
        raise ValueError(f"claim {index}: unknown label {row.get('label')!r}")
    media = []
    for name in image_names(row)[:max_images]:
        path = image_path(name, data_dir)
        media.append(MediaItem(kind="image", path=_relative(path),
                               mime=MIME.get(path.suffix.lower(), "image/jpeg")))
    post = Post(
        post_id=f"claimreview-{index}",
        text=row["text"],  # claim text only: the author stays in the gold
        claim_date=parse_date(row.get("date")),
        source="claimreview2024",
        media=media,
    )
    return EvalItem(ks_claim_id=index, post=post, gold=ClaimReviewGold(
        label=label, original_label=str(row.get("label")), author=row.get("author"),
        review_urls=review_urls(row)))


def _spread(by_label: dict[str, list[int]], n: int, rng: random.Random) -> list[int]:
    """n ids, the same number per label where the data allows it (round-robin over the
    labels, so a small label gives what it has and the others fill the rest)."""
    pools = {lab: rng.sample(ids, len(ids)) for lab, ids in by_label.items()}
    chosen: list[int] = []
    while len(chosen) < n and any(pools.values()):
        for lab in LABELS:
            if pools.get(lab) and len(chosen) < n:
                chosen.append(pools[lab].pop())
    return chosen


def balanced_subset(rows: list[dict], n_image: int = 20, n_text: int = 20, seed: int = 0, *,
                    exclude: set[int] | frozenset[int] = frozenset()) -> list[int]:
    """Pick `n_image` claims with an image and `n_text` without, each spread across our four
    labels. Only claims with a known label and a date (the date filter must be on for live
    search), and not in `exclude`. Deterministic for a seed. Sorted positions in test.json."""
    groups: dict[bool, dict[str, list[int]]] = {
        True: {lab: [] for lab in LABELS}, False: {lab: [] for lab in LABELS}}
    for i, r in enumerate(rows):
        label = map_label(r.get("label"))
        if label and parse_date(r.get("date")) and i not in exclude and r.get("text"):
            groups[bool(image_names(r))][label].append(i)
    rng = random.Random(seed)
    return sorted(_spread(groups[True], n_image, rng) + _spread(groups[False], n_text, rng))


def save_subset(ids: list[int], rows: list[dict], *, seed: int, skipped: list[int],
                path: Path | str = SUBSET_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with_image = [i for i in ids if image_names(rows[i])]
    path.write_text(json.dumps({
        "dataset": "ClaimReview2024+ test", "n": len(ids), "seed": seed,
        "n_with_image": len(with_image), "n_text_only": len(ids) - len(with_image),
        "label_map": LABEL_MAP,
        "label_counts": dict(Counter(map_label(rows[i]["label"]) for i in ids)),
        "original_label_counts": dict(Counter(str(rows[i]["label"]) for i in ids)),
        "skipped_unreadable_image": sorted(skipped), "ids": ids,
    }, indent=1))
    return path


def load_subset(path: Path | str = SUBSET_PATH) -> list[int]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: uv run python scripts/fetch_claimreview.py")
    return json.loads(path.read_text())["ids"]


def load_claimreview(subset_path: Path | str = SUBSET_PATH,
                     data_dir: Path | str = DATA_DIR) -> list[EvalItem]:
    """The frozen subset as EvalItems (the fetch script creates the subset once)."""
    rows = load_rows(data_dir)
    return [to_item(i, rows[i], data_dir) for i in load_subset(subset_path)]


def missing_images(items: list[EvalItem]) -> list[int]:
    from src.agents.media import resolve

    return [it.ks_claim_id for it in items
            if not all(resolve(m.path).is_file() for m in it.post.media)]


def fact_check_sites(data_dir: Path | str = DATA_DIR) -> list[str]:
    """Extra entries for the guard's blocklist on live search: every site that published one
    of the dataset's fact-checks (all 300 claims, not only the subset), plus web archives. Same
    rule as AVerImaTeC: a general news site is blocked only under its fact-check section."""
    from src.eval.averimatec import ARCHIVE_SITES, _article, blocked_entry

    by_host: dict[str, list[str]] = {}
    try:
        rows = load_rows(data_dir)
    except FileNotFoundError:
        rows = []
    for r in rows:
        for url in review_urls(r):
            host, path = _article(url)
            if host:
                by_host.setdefault(host, []).append(path)
    return sorted(blocked_entry(h, ps) for h, ps in by_host.items()) + list(ARCHIVE_SITES)


if __name__ == "__main__":
    items = load_claimreview()
    print(f"{len(items)} claims  labels: {dict(Counter(it.gold.label for it in items))}")
    print(f"dataset labels: {dict(Counter(it.gold.original_label for it in items))}")
    print(f"with an image: {sum(bool(it.post.media) for it in items)}  "
          f"missing image files: {len(missing_images(items))}")
