"""Unpack a VeriTaS export into data/veritas/ and (optionally) freeze an eval subset.

VeriTaS has no token: you log in on the website with an e-mail link. So the download starts
in the browser (see docs/veritas_setup.md):

    1. veritas.mai.informatik.tu-darmstadt.de -> Export -> choose filters -> either download
       the zip, or "copy link" (a one-hour download link).
    2. uv run python scripts/fetch_veritas.py --zip ~/Downloads/veritas_export.zip
       uv run python scripts/fetch_veritas.py --link "https://veritas.../api/export/download/link/..."

A second export with media files (videos/, images/) for only the subset's claim ids can be
unpacked the same way with --media-only: it adds the files and leaves claims.json alone.

    uv run python scripts/fetch_veritas.py --subset 20        # freeze configs/veritas_subset.json
    uv run python scripts/fetch_veritas.py --inspect          # counts only

Files go to data/veritas/ (gitignored). The media are copyrighted third-party posts: never
commit them or put them in slides or recordings.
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

from src.eval.veritas import (  # noqa: E402
    DATA_DIR,
    SUBSET_PATH,
    balanced_subset,
    fake_tags,
    integrity,
    label_of,
    load_rows,
    media_kinds,
    parse_date,
    save_subset,
    usable,
)

HOST = "veritas.mai.informatik.tu-darmstadt.de"
MAX_ZIP_BYTES = 2 * 1024**3
KEEP = ("claims.json", "media.json", "readme.txt")
MEDIA_FOLDERS = ("videos", "images")


def read_zip(a: argparse.Namespace) -> zipfile.ZipFile:
    if a.zip:
        return zipfile.ZipFile(Path(a.zip).expanduser())
    if httpx.URL(a.link).host != HOST:
        raise SystemExit(f"--link must be a {HOST} export link")
    r = httpx.get(a.link, timeout=900, follow_redirects=False)
    r.raise_for_status()
    if len(r.content) > MAX_ZIP_BYTES:
        raise SystemExit("export is larger than 2 GB: export fewer claims")
    return zipfile.ZipFile(io.BytesIO(r.content))


def unpack(zf: zipfile.ZipFile, media_only: bool) -> Counter:
    """Write only the files we know, by name: nothing in the zip can pick its own path."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    done: Counter = Counter()
    for info in zf.infolist():
        parts = Path(info.filename).parts
        if info.is_dir() or not parts:
            continue
        if len(parts) == 1 and parts[0] in KEEP:
            if media_only:
                continue
            out = DATA_DIR / parts[0]
        elif len(parts) == 2 and parts[0] in MEDIA_FOLDERS:
            out = DATA_DIR / parts[0] / Path(parts[1]).name
        else:
            done["skipped"] += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zf.read(info))
        done[parts[0] if len(parts) == 2 else "json"] += 1
    return done


def inspect() -> None:
    rows = load_rows()
    vals = list(rows.values())
    print(f"claims.json: {len(vals)} claims; usable by the Media Agent: {sum(map(usable, vals))}")
    print(f"  our labels: {dict(Counter(label_of(integrity(r)) for r in vals))}")
    print(f"  with a date: {sum(parse_date(r.get('date')) is not None for r in vals)}")
    print(f"  media per claim: {dict(Counter(tuple(sorted(media_kinds(r))) for r in vals))}")
    print(f"  claims with a fake-media tag: {dict(Counter(t for r in vals for t in fake_tags(r)))}")
    for folder in MEDIA_FOLDERS:
        n = len(list((DATA_DIR / folder).glob("*"))) if (DATA_DIR / folder).exists() else 0
        print(f"  {folder}/: {n} files on disk")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="an export zip downloaded from the website")
    ap.add_argument("--link", help="an export download link copied from the website")
    ap.add_argument("--media-only", action="store_true", help="add media files, keep claims.json")
    ap.add_argument("--inspect", action="store_true", help="print counts and stop")
    ap.add_argument("--subset", type=int, help="freeze N claims (half Supported, half Refuted)")
    ap.add_argument("--kind", default="video", choices=["video", "image"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force-subset", action="store_true", help="overwrite the frozen subset")
    a = ap.parse_args()

    if a.zip or a.link:
        print(f"unpacked into {DATA_DIR}: {dict(unpack(read_zip(a), a.media_only))}")
    if a.inspect:
        inspect()
    if a.subset:
        if SUBSET_PATH.exists() and not a.force_subset:
            raise SystemExit(f"subset already frozen at {SUBSET_PATH} (use --force-subset)")
        rows = load_rows()
        ids = balanced_subset(rows, a.subset, a.seed, kind=a.kind)
        save_subset(ids, rows, note=f"{a.kind} claims, seed {a.seed}")
        print(f"saved {len(ids)} ids to {SUBSET_PATH}. Now export these claim ids WITH media "
              "files on the website and unpack with --media-only:")
        print(",".join(map(str, ids)))


if __name__ == "__main__":
    main()
