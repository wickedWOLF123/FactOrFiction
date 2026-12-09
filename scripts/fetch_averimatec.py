"""Download AVerImaTeC (val.json, train.json), freeze the eval subset and fetch its images.

    uv run python scripts/fetch_averimatec.py                 # 20 claims, seed 0
    uv run python scripts/fetch_averimatec.py --n 40 --force-subset

Source: huggingface.co/datasets/Rui4416/AVerImaTeC (public, CC-BY-NC-4.0). Only the images of
the subset claims are downloaded: they are read out of the 221 MB images.zip with HTTP Range
requests (same trick as scripts/fetch_averitec_ks.py). Files go to data/averimatec/ (gitignored).

The subset is frozen in configs/averimatec_subset.json: about the same number of claims per
label, from val and train, only claims with 1-2 images. A claim whose image is missing from
the zip or is not a readable image is left out and another one is drawn; the file lists them.
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from collections import Counter
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_averitec_ks import HttpRangeFile  # noqa: E402

from src.agents.media import MediaRejected, inspect_file  # noqa: E402
from src.eval.averimatec import (  # noqa: E402
    DATA_DIR,
    IMAGES_DIR,
    SPLITS,
    SUBSET_PATH,
    balanced_subset,
    image_file_name,
    load_split,
    load_subset,
    save_subset,
    split_of,
)

BASE_URL = "https://huggingface.co/datasets/Rui4416/AVerImaTeC/resolve/main"
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # never unpack more than this for one image


def download_json() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        path = DATA_DIR / f"{split}.json"
        if path.exists():
            continue
        print(f"downloading {BASE_URL}/{split}.json")
        r = httpx.get(f"{BASE_URL}/{split}.json", follow_redirects=True, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)


def wanted_images(rows: dict, ids: list[int]) -> dict[int, list[str]]:
    """claim id -> the dataset's image names."""
    return {cid: list(rows[s][i]["claim_images"]) for cid in ids for s, i in [split_of(cid)]}


def fetch_images(names: list[str], zf: zipfile.ZipFile, members: dict) -> None:
    """Write each image as data/averimatec/images/<safe name>. Present files are skipped."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        out = IMAGES_DIR / image_file_name(name)
        info = members.get(Path(name).name)
        if out.exists() or info is None or info.file_size > MAX_IMAGE_BYTES:
            continue
        tmp = out.with_suffix(out.suffix + ".part")
        with zf.open(info) as src:
            tmp.write_bytes(src.read(MAX_IMAGE_BYTES))
        tmp.rename(out)  # rename last, so a crash never leaves a half file


def unreadable(names: list[str]) -> bool:
    """True if any of a claim's images is missing or is not an image we accept."""
    for name in names:
        try:
            if inspect_file(IMAGES_DIR / image_file_name(name)).kind != "image":
                return True
        except MediaRejected:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=2,
                    help="skip claims with more images (the Media Agent's limit is 2)")
    ap.add_argument("--force-subset", action="store_true", help="overwrite the frozen subset")
    a = ap.parse_args()

    download_json()
    rows = {s: load_split(s) for s in SPLITS}
    print("claims: " + ", ".join(f"{s} {len(rows[s])}" for s in SPLITS))
    frozen = SUBSET_PATH.exists() and not a.force_subset

    with httpx.Client(timeout=120) as client:
        remote = HttpRangeFile(f"{BASE_URL}/images.zip", client)
        zf = zipfile.ZipFile(io.BufferedReader(remote, buffer_size=4 * 1024 * 1024))
        members = {Path(i.filename).name: i for i in zf.infolist() if not i.is_dir()}
        skipped: set[int] = set()
        while True:
            ids = load_subset() if frozen else balanced_subset(
                rows, a.n, a.seed, max_images=a.max_images, exclude=skipped)
            names = wanted_images(rows, ids)
            fetch_images([n for ns in names.values() for n in ns], zf, members)
            bad = {cid for cid, ns in names.items() if unreadable(ns)}
            if frozen or not bad:
                break
            skipped |= bad  # draw again without them
        print(f"downloaded {remote.bytes_read / 1e6:.1f} MB of images.zip")

    if frozen:
        print(f"subset already frozen at {SUBSET_PATH} (use --force-subset to redo)")
        if bad:
            print(f"WARNING: claims with a missing or unreadable image: {sorted(bad)}")
        return
    path = save_subset(ids, rows, seed=a.seed, max_images=a.max_images, skipped=sorted(skipped))
    labels = Counter(rows[s][i]["label"] for cid in ids for s, i in [split_of(cid)])
    print(f"saved {len(ids)} ids to {path}  labels: {dict(labels)}")
    print(f"skipped for a missing or unreadable image: {len(skipped)} {sorted(skipped)}")


if __name__ == "__main__":
    main()
