"""Download ClaimReview2024+ (gated), freeze the eval subset and fetch its images.

    uv run python scripts/fetch_claimreview.py --inspect     # what is in the repo and the file
    uv run python scripts/fetch_claimreview.py               # 20 image + 20 text claims, seed 0

Needs HF_TOKEN (or HF_API_KEY) in .env: a Hugging Face token of an account whose access request to
huggingface.co/datasets/MAI-Lab/ClaimReview2024plus was approved. The token is never printed.
Files go to data/claimreview2024/ (gitignored). Research and non-commercial use only; the
images are copyrighted: never commit them or put them in slides or recordings.

Only test.json and the images of the subset claims are downloaded. The subset is frozen in
configs/claimreview_subset.json. A claim whose image is missing or unreadable is left out and
another one is drawn; the file lists them.

This script was written before access was granted, from the DEFAME loader. Run --inspect first
and compare its output with the format in src/eval/claimreview.py.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import httpx
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.media import MediaRejected, inspect_file  # noqa: E402
from src.eval.claimreview import (  # noqa: E402
    DATA_DIR,
    REPO_ROOT,
    SUBSET_PATH,
    TEST_FILE,
    balanced_subset,
    image_names,
    image_path,
    load_rows,
    load_subset,
    map_label,
    parse_date,
    save_subset,
)

REPO = "MAI-Lab/ClaimReview2024plus"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
MAX_IMAGE_BYTES = 20 * 1024 * 1024


def client() -> httpx.Client:
    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("HF_TOKEN") or os.getenv("HF_API_KEY")  # either name works
    if not token:
        raise SystemExit("HF_TOKEN (or HF_API_KEY) is not set. Add it to .env "
                         "(see docs/claimreview_setup.md).")
    return httpx.Client(timeout=120, follow_redirects=True,
                        headers={"Authorization": f"Bearer {token}"})


def repo_files(http: httpx.Client) -> dict[str, int]:
    """path -> size for every file in the dataset repo."""
    files: dict[str, int] = {}
    url: str | None = f"{API}?recursive=true&limit=1000"
    while url:
        r = http.get(url)
        if r.status_code in (401, 403):
            raise SystemExit(
                f"Hugging Face answered {r.status_code}: the token has no access to {REPO} "
                "yet. Check that the access request was approved for this account.")
        r.raise_for_status()
        files |= {f["path"]: f.get("size", 0) for f in r.json() if f.get("type") == "file"}
        url = r.links.get("next", {}).get("url")
    return files


def local_path(repo_path: str) -> Path:
    """Where a repo file goes. Refuses a path that would leave the data folder."""
    out = (DATA_DIR / repo_path).resolve()
    if DATA_DIR.resolve() not in out.parents:
        raise SystemExit(f"refusing to write outside {DATA_DIR}: {repo_path!r}")
    return out


def download(http: httpx.Client, repo_path: str) -> Path:
    out = local_path(repo_path)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    r = http.get(f"{RESOLVE}/{repo_path}")
    r.raise_for_status()
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.rename(out)
    return out


def repo_image(name: str, files: dict[str, int]) -> str | None:
    """The repo path of a row's image: the name as written, with its first folder dropped, or
    any file with the same file name."""
    parts = Path(name).parts
    for candidate in (name, "/".join(parts[1:])):
        if candidate in files:
            return candidate
    same_name = [p for p in files if Path(p).name == Path(name).name]
    return same_name[0] if same_name else None


def inspect(files: dict[str, int], rows: list[dict]) -> None:
    """Counts only: no claim text, no file contents."""
    by_ext = Counter(Path(p).suffix.lower() or "(none)" for p in files)
    top = Counter(p.split("/")[0] if "/" in p else "(root)" for p in files)
    print(f"repo: {len(files)} files, {sum(files.values()) / 1e6:.1f} MB")
    print(f"  by type: {dict(by_ext)}")
    print(f"  top-level folders: {dict(top)}")
    print(f"{TEST_FILE}: {len(rows)} rows; keys of row 0: {sorted(rows[0])}")
    print(f"  labels: {dict(Counter(str(r.get('label')) for r in rows))}")
    print(f"  labels we cannot map: {sum(map_label(r.get('label')) is None for r in rows)}")
    print(f"  with a date we can parse: {sum(parse_date(r.get('date')) is not None for r in rows)}"
          f"  (example: {rows[0].get('date')!r})")
    n_images = Counter(len(image_names(r)) for r in rows)
    print(f"  images per claim: {dict(sorted(n_images.items()))}")
    example = next((image_names(r)[0] for r in rows if image_names(r)), None)
    print(f"  example image path: {example!r} -> in repo as {repo_image(example or '', files)!r}")


def unreadable(row: dict) -> bool:
    for name in image_names(row)[:2]:
        try:
            if inspect_file(image_path(name)).kind != "image":
                return True
        except MediaRejected:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true", help="print the format and stop")
    ap.add_argument("--n-image", type=int, default=20)
    ap.add_argument("--n-text", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force-subset", action="store_true", help="overwrite the frozen subset")
    a = ap.parse_args()

    with client() as http:
        files = repo_files(http)
        tests = [p for p in files if Path(p).name == TEST_FILE]
        if not tests:
            raise SystemExit(f"no {TEST_FILE} in the repo. Files: {sorted(files)[:40]}")
        download(http, tests[0])
        rows = load_rows()
        if a.inspect:
            inspect(files, rows)
            return

        frozen = SUBSET_PATH.exists() and not a.force_subset
        skipped: set[int] = set()
        while True:
            ids = load_subset() if frozen else balanced_subset(
                rows, a.n_image, a.n_text, a.seed, exclude=skipped)
            for i in ids:
                for name in image_names(rows[i])[:2]:
                    path = repo_image(name, files)
                    if path and files[path] <= MAX_IMAGE_BYTES:
                        download(http, path)
            bad = {i for i in ids if unreadable(rows[i])}
            if frozen or not bad:
                break
            skipped |= bad  # draw again without them

    if frozen:
        print(f"subset already frozen at {SUBSET_PATH} (use --force-subset to redo)")
        if bad:
            print(f"WARNING: claims with a missing or unreadable image: {sorted(bad)}")
        return
    path = save_subset(ids, rows, seed=a.seed, skipped=sorted(skipped))
    print(f"saved {len(ids)} ids to {path}")
    print(f"  with an image: {sum(bool(image_names(rows[i])) for i in ids)}  labels: "
          f"{dict(Counter(map_label(rows[i]['label']) for i in ids))}")
    print(f"skipped for a missing or unreadable image: {len(skipped)} {sorted(skipped)}")


if __name__ == "__main__":
    main()
