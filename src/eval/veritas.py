"""VeriTaS loader: claims with images or videos -> EvalItems, gold kept separate.

    items = load_veritas()               # uses configs/veritas_subset.json
    for it in items:
        it.post          # Post(text=claim, claim_date, source="veritas", media=[video/images])
        it.gold.label    # OUR label (see label_of); it.gold.integrity is the dataset's score

VeriTaS (veritas.mai.informatik.tu-darmstadt.de, ACL 2026) is the successor of
ClaimReview2024+. Access is per account on its website (login by e-mail link), so there is no
token: make an export on the site and unpack it with scripts/fetch_veritas.py.

Format of an export (its readme.txt; checked on Dec 1, 2026):
    claims.json   a list of {"claim_id", "text", "date", "review_date", "claimants",
                  "media": [{"id", "type": image|video, "file_name", "reference"}],
                  "appearances", "reviews": [{"url", "publisher_url", ...}],
                  "verdict": {"veracity", "integrity", "context_coverage",
                              "media_verdicts": [{"authenticity", "contextualization"}]}}
    videos/<id>.mp4, images/<id>.jpg   only when the export includes media files

There are no label strings: every rating is a score from -1 to +1. The claim's overall rating
is `integrity` (+1 intact, -1 compromised). Our mapping (my choice, say so in reports):
    score >= 1/3   Supported
    score <= -1/3  Refuted
    in between     Not Enough Evidence      (the dataset calls this "unknown")
No claim maps to Conflicting Evidence/Cherrypicking.

A claim's id is the dataset's `claim_id`. There is no knowledge store: live search.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from src.schemas import MediaItem, Post

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "veritas"  # an unpacked export
CLAIMS_FILE = "claims.json"
SUBSET_PATH = REPO_ROOT / "configs" / "veritas_subset.json"  # committed: same claims for all
STT_SUBSET_PATH = REPO_ROOT / "configs" / "veritas_stt_subset.json"  # speech-to-text check
FOLDER = {"video": "videos", "image": "images"}
MIME = {".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".webp": "image/webp"}
THRESHOLD = 1 / 3  # the dataset's own line between "unknown" and "rather uncertain"
FAKE_TAGS = ("AI-generated", "Manipulated", "Forged")  # authenticity tags of a medium


class VeritasGold(BaseModel):
    """Everything the system must NOT see."""

    model_config = ConfigDict(extra="forbid")

    label: str  # one of OUR four labels
    integrity: float  # the dataset's score, -1 (compromised) .. +1 (intact)
    original_label: str  # e.g. "compromised (certain)"
    veracity: float | None = None
    authenticity: list[float | None] = []  # per medium: +1 pristine .. -1 fabricated
    authenticity_tags: list[str] = []
    claimants: list[str] = []
    review_urls: list[str] = []
    review_date: str | None = None


class EvalItem(BaseModel):
    ks_claim_id: int  # the dataset's claim_id; no knowledge store
    post: Post
    gold: VeritasGold


def parse_date(value: str | None) -> date | None:
    """'2023-06-10T00:00:00' -> date."""
    try:
        return datetime.fromisoformat(value.strip()).date() if value else None
    except ValueError:
        return None


def _rating(row: dict, name: str) -> dict[str, Any]:
    return (row.get("verdict") or {}).get(name) or {}


def integrity(row: dict) -> float | None:
    return _rating(row, "integrity").get("score")


def label_of(score: float | None) -> str | None:
    if score is None:
        return None
    if score >= THRESHOLD:
        return "Supported"
    return "Refuted" if score <= -THRESHOLD else "Not Enough Evidence"


def media_verdicts(row: dict) -> list[dict]:
    return (row.get("verdict") or {}).get("media_verdicts") or []


def fake_tags(row: dict) -> list[str]:
    """The AI-generated / Manipulated / Forged tags on any of the claim's media."""
    return sorted({t for mv in media_verdicts(row)
                   for t in (mv.get("authenticity") or {}).get("tags") or []})


def media_kinds(row: dict) -> list[str]:
    return [m.get("type") for m in row.get("media") or []]


def media_path(medium: dict, data_dir: Path | str = DATA_DIR) -> Path:
    return Path(data_dir) / FOLDER.get(medium["type"], "images") / Path(medium["file_name"]).name


def review_urls(row: dict) -> list[str]:
    return [v["url"] for v in row.get("reviews") or [] if v.get("url")]


def load_rows(data_dir: Path | str = DATA_DIR) -> dict[int, dict]:
    """claim_id -> row."""
    path = Path(data_dir) / CLAIMS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See docs/veritas_setup.md "
                                "(make an export on the website, then scripts/fetch_veritas.py).")
    return {r["claim_id"]: r for r in json.loads(path.read_text(encoding="utf-8"))}


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def to_item(row: dict, data_dir: Path | str = DATA_DIR) -> EvalItem:
    score = integrity(row)
    label = label_of(score)
    if label is None:
        raise ValueError(f"claim {row['claim_id']}: no integrity rating")
    media = []
    for m in row.get("media") or []:
        path = media_path(m, data_dir)
        media.append(MediaItem(kind=m["type"], path=_relative(path),
                               mime=MIME.get(path.suffix.lower(), "video/mp4")))
    post = Post(
        post_id=f"veritas-{row['claim_id']}",
        text=row["text"],  # claim text only: claimants and reviews stay in the gold
        claim_date=parse_date(row.get("date")),
        source="veritas",
        media=media,
    )
    return EvalItem(ks_claim_id=row["claim_id"], post=post, gold=VeritasGold(
        label=label, integrity=score, original_label=_rating(row, "integrity").get("label", ""),
        veracity=_rating(row, "veracity").get("score"),
        authenticity=[(mv.get("authenticity") or {}).get("score") for mv in media_verdicts(row)],
        authenticity_tags=fake_tags(row), claimants=row.get("claimants") or [],
        review_urls=review_urls(row), review_date=row.get("review_date")))


def usable(row: dict, *, max_images: int = 2, max_videos: int = 1) -> bool:
    """A claim the Media Agent can take: a label, a date, and media within its limits."""
    kinds = media_kinds(row)
    return (label_of(integrity(row)) is not None and parse_date(row.get("date")) is not None
            and bool(row.get("text")) and kinds.count("image") <= max_images
            and kinds.count("video") <= max_videos)


def balanced_subset(rows: dict[int, dict], n: int = 20, seed: int = 0, *, kind: str = "video",
                    exclude: set[int] | frozenset[int] = frozenset()) -> list[int]:
    """n claim ids that have a medium of `kind`, half Supported and half Refuted (Not Enough
    Evidence is almost empty in this dataset). Deterministic for a seed. Sorted ids."""
    by_label: dict[str, list[int]] = {"Supported": [], "Refuted": []}
    for cid, r in sorted(rows.items()):
        label = label_of(integrity(r))
        if usable(r) and kind in media_kinds(r) and cid not in exclude and label in by_label:
            by_label[label].append(cid)
    rng = random.Random(seed)
    take = {"Supported": min(n // 2, len(by_label["Supported"]))}
    take["Refuted"] = min(n - take["Supported"], len(by_label["Refuted"]))
    return sorted(cid for lab, ids in by_label.items() for cid in rng.sample(ids, take[lab]))


def save_subset(ids: list[int], rows: dict[int, dict], *, note: str,
                path: Path | str = SUBSET_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "dataset": "VeriTaS export", "n": len(ids), "note": note,
        "label_rule": "integrity score: >= 1/3 Supported, <= -1/3 Refuted, else NEE",
        "label_counts": dict(Counter(label_of(integrity(rows[i])) for i in ids)),
        "ids": ids,
    }, indent=1))
    return path


def load_subset(path: Path | str = SUBSET_PATH) -> list[int]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See docs/veritas_setup.md")
    return json.loads(path.read_text())["ids"]


def load_veritas(subset_path: Path | str = SUBSET_PATH,
                 data_dir: Path | str = DATA_DIR) -> list[EvalItem]:
    """The frozen subset as EvalItems."""
    rows = load_rows(data_dir)
    return [to_item(rows[i], data_dir) for i in load_subset(subset_path)]


def missing_media(items: list[EvalItem]) -> list[int]:
    from src.agents.media import resolve

    return [it.ks_claim_id for it in items
            if not all(resolve(m.path).is_file() for m in it.post.media)]


def fact_check_sites(data_dir: Path | str = DATA_DIR) -> list[str]:
    """Extra entries for the guard's blocklist on live search: every site that published a
    review of a claim in the export, plus web archives. Same rule as AVerImaTeC: a general
    news site is blocked only under its fact-check section."""
    from src.eval.averimatec import ARCHIVE_SITES, _article, blocked_entry

    by_host: dict[str, list[str]] = {}
    try:
        rows = load_rows(data_dir)
    except FileNotFoundError:
        rows = {}
    for r in rows.values():
        for url in review_urls(r):
            host, path = _article(url)
            if host:
                by_host.setdefault(host, []).append(path)
    return sorted(blocked_entry(h, ps) for h, ps in by_host.items()) + list(ARCHIVE_SITES)


if __name__ == "__main__":
    all_rows = load_rows()
    print(f"export: {len(all_rows)} claims, usable: {sum(usable(r) for r in all_rows.values())}")
    print(f"  labels: {dict(Counter(label_of(integrity(r)) for r in all_rows.values()))}")
    for name, subset in (("eval subset", SUBSET_PATH), ("speech subset", STT_SUBSET_PATH)):
        if subset.exists():
            items = load_veritas(subset)
            print(f"{name}: {len(items)} claims  "
                  f"labels: {dict(Counter(it.gold.label for it in items))}  "
                  f"missing media files: {len(missing_media(items))}")
