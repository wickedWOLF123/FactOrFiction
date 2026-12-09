"""AVerImaTeC loader: image-text claims -> EvalItems, gold kept separate from what agents see.

    items = load_averimatec()            # uses configs/averimatec_subset.json
    for it in items:
        it.post          # Post(text=claim, claim_date, source="averimatec", media=[images])
        it.gold.label    # only for scoring; never put this in a prompt

Files (data/ is gitignored; scripts/fetch_averimatec.py downloads them):
    data/averimatec/val.json, train.json      152 + 793 claims, every one with 1+ images
    data/averimatec/images/<name>.jpg         only the images of the subset claims

Labels are the same four strings as AVeriTeC, so no mapping is needed. Every claim has a date.
The labels are very skewed (897 of 945 Refuted), so the subset takes the same number of claims
per label as far as the data allows, from val AND train (we train nothing on either).

A claim's id is one integer: its position in val.json, or 1000 + its position in train.json.
There is no knowledge store here: these claims run on live search (see src/eval/datasets.py).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict

from src.schemas import LABELS, MediaItem, Post

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "averimatec"
IMAGES_DIR = DATA_DIR / "images"
SUBSET_PATH = REPO_ROOT / "configs" / "averimatec_subset.json"  # committed: same claims for all
SPLITS = ("val", "train")
ID_OFFSET = {"val": 0, "train": 1000}
ARCHIVE_SITES = ("archive.org", "archive.ph", "archive.is", "archive.today")
# A path that contains one of these is a fact-check section of a general news site
SECTION_MARKERS = ("fact-check", "factcheck", "fact_check", "verify", "webqoof", "hoax",
                   "claimreview")
MAX_BEFORE_MARKER = 12  # "english-factcheck" is a section; a long article title is not


class AverimatecGold(BaseModel):
    """Everything the system must NOT see. `article` is the fact-check itself."""

    model_config = ConfigDict(extra="ignore")

    label: str
    justification: str = ""
    questions: list[dict[str, Any]] = []
    article: str | None = None
    location: str | None = None
    metadata: dict[str, Any] = {}


class EvalItem(BaseModel):
    ks_claim_id: int  # the claim's id in records (see module docstring); no knowledge store
    split: str
    index: int  # position in <split>.json
    post: Post  # what the pipeline gets
    gold: AverimatecGold


def claim_id(split: str, index: int) -> int:
    return ID_OFFSET[split] + index


def split_of(cid: int) -> tuple[str, int]:
    return ("train", cid - ID_OFFSET["train"]) if cid >= ID_OFFSET["train"] else ("val", cid)


def image_file_name(name: str) -> str:
    """Local file name of a dataset image ('<id>#CLAIM#0.jpg'): '#' would break URLs."""
    return Path(name).name.replace("#", "_")


def parse_date(value: str | None) -> date | None:
    """AVerImaTeC dates are year-month-day, e.g. '2023-07-04'."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


def load_split(split: str, data_dir: Path | str = DATA_DIR) -> list[dict]:
    path = Path(data_dir) / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: uv run python scripts/fetch_averimatec.py")
    return json.loads(path.read_text(encoding="utf-8"))


def image_paths(row: dict, images_dir: Path | str = IMAGES_DIR) -> list[Path]:
    return [Path(images_dir) / image_file_name(name) for name in row.get("claim_images") or []]


def _relative(path: Path) -> str:
    """Paths inside the repo are stored relative to it (MediaItem.path), so a Post reads the
    same on every machine."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def to_item(split: str, index: int, row: dict, images_dir: Path | str = IMAGES_DIR) -> EvalItem:
    post = Post(
        post_id=f"averimatec-{split}-{index}",
        text=row["claim_text"],  # claim text only: no speaker/source, as for AVeriTeC
        claim_date=parse_date(row.get("date")),
        source="averimatec",
        media=[MediaItem(kind="image", path=_relative(p), mime="image/jpeg")
               for p in image_paths(row, images_dir)],
    )
    return EvalItem(ks_claim_id=claim_id(split, index), split=split, index=index, post=post,
                    gold=AverimatecGold.model_validate(row))


def balanced_subset(rows: dict[str, list[dict]], n: int, seed: int = 0, *,
                    max_images: int = 2, exclude: set[int] | frozenset[int] = frozenset()
                    ) -> list[int]:
    """Pick n claim ids with the same number per label where the data allows it: n // 4 each,
    and what a small label cannot give goes to the largest label. Only claims with a date,
    1..max_images images and not in `exclude`. Deterministic for a seed. Sorted ids."""
    by_label: dict[str, list[int]] = {lab: [] for lab in LABELS}
    for split in SPLITS:
        for i, r in enumerate(rows.get(split, [])):
            cid = claim_id(split, i)
            n_images = len(r.get("claim_images") or [])
            if (r.get("label") in by_label and parse_date(r.get("date"))
                    and 1 <= n_images <= max_images and cid not in exclude):
                by_label[r["label"]].append(cid)
    take = {lab: min(n // len(LABELS), len(ids)) for lab, ids in by_label.items()}
    largest = max(by_label, key=lambda lab: len(by_label[lab]))
    take[largest] = min(len(by_label[largest]), take[largest] + n - sum(take.values()))
    rng = random.Random(seed)
    return sorted(cid for lab, ids in by_label.items() for cid in rng.sample(ids, take[lab]))


def save_subset(ids: list[int], rows: dict[str, list[dict]], *, seed: int, max_images: int,
                skipped: list[int], path: Path | str = SUBSET_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    label = {cid: rows[s][i]["label"] for cid in ids for s, i in [split_of(cid)]}
    path.write_text(json.dumps({
        "dataset": "AVerImaTeC val+train", "n": len(ids), "seed": seed,
        "max_images": max_images, "id_rule": "val: position in val.json; train: 1000 + position",
        "label_counts": dict(Counter(label.values())),
        "skipped_unreadable_image": sorted(skipped), "ids": ids,
    }, indent=1))
    return path


def load_subset(path: Path | str = SUBSET_PATH) -> list[int]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: uv run python scripts/fetch_averimatec.py")
    return json.loads(path.read_text())["ids"]


def load_averimatec(subset_path: Path | str = SUBSET_PATH, data_dir: Path | str = DATA_DIR,
                    images_dir: Path | str | None = None) -> list[EvalItem]:
    """The frozen subset as EvalItems (the fetch script creates the subset once)."""
    images_dir = Path(images_dir) if images_dir else Path(data_dir) / "images"
    ids = load_subset(subset_path)
    rows = {s: load_split(s, data_dir) for s in {split_of(cid)[0] for cid in ids}}
    return [to_item(s, i, rows[s][i], images_dir) for cid in ids for s, i in [split_of(cid)]]


def missing_images(items: list[EvalItem]) -> list[int]:
    """Ids of the claims with an image file that is not on disk."""
    from src.agents.media import resolve

    return [it.ks_claim_id for it in items
            if not all(resolve(m.path).is_file() for m in it.post.media)]


def _article(url: str) -> tuple[str, str]:
    """(host, path) of a fact-check article, looking through a web.archive.org wrapper."""
    inner = url.find("http", 8)
    if "archive.org" in (urlsplit(url).hostname or "") and inner > 0:
        url = url[inner:]
    parts = urlsplit(url)
    return ((parts.hostname or "").lower().removeprefix("www."),
            parts.path.lower().lstrip("/"))


def _common_prefix(paths: list[str]) -> str:
    first, last = min(paths), max(paths)
    n = next((i for i, (a, b) in enumerate(zip(first, last, strict=False)) if a != b),
             min(len(first), len(last)))
    return first[:n]


def blocked_entry(host: str, paths: list[str]) -> str:
    """One blocklist entry for a site that published fact-checks. If all its fact-checks sit
    under one section whose path names it (usatoday.com/story/news/factcheck,
    indiatoday.in/fact-check), only that section is blocked, so the site's ordinary news stays
    usable as evidence. Otherwise the whole site is blocked (also when the marker is deep
    inside one article's own title: that names an article, not a section)."""
    prefix = _common_prefix(paths)
    ends = []
    for marker in SECTION_MARKERS:
        at = prefix.find(marker)
        if at >= 0 and at - (prefix.rfind("/", 0, at) + 1) <= MAX_BEFORE_MARKER:
            ends.append(at + len(marker))
    return f"{host}/{prefix[:min(ends)]}" if ends else host


def fact_check_sites(data_dir: Path | str = DATA_DIR) -> list[str]:
    """Extra entries for the guard's blocklist on live search for this dataset: every site
    that published one of the dataset's fact-checks (all claims, not only the subset; a site
    or site section, never one claim's own URL), plus web archives, which hold copies of those
    pages. Same entry format as the guard's own list (a path blocks only that section)."""
    by_host: dict[str, list[str]] = {}
    for split in SPLITS:
        try:
            rows = load_split(split, data_dir)
        except FileNotFoundError:
            continue
        for r in rows:
            host, path = _article(r.get("article") or "")
            if host:
                by_host.setdefault(host, []).append(path)
    return sorted(blocked_entry(h, ps) for h, ps in by_host.items()) + list(ARCHIVE_SITES)


if __name__ == "__main__":
    items = load_averimatec()
    print(f"{len(items)} claims  labels: {dict(Counter(it.gold.label for it in items))}")
    first = items[0]
    print(f"example: [{first.ks_claim_id}] {first.post.text}  ({first.post.claim_date}, "
          f"{len(first.post.media)} image)")
    missing = missing_images(items)
    print(f"images: {IMAGES_DIR}  claims with a missing image: {len(missing)}/{len(items)}")
    print(f"extra blocked sites on live search: {len(fact_check_sites())}")
