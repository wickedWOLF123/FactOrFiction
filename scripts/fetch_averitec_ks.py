"""Download ONLY the knowledge-store files our eval subset needs, without the 11.5 GB zip.

    uv run python scripts/fetch_averitec_ks.py            # the 200 subset claims
    uv run python scripts/fetch_averitec_ks.py --all      # all 500 dev claims

A zip keeps a table of contents at its end. We read that table with HTTP Range requests,
then fetch just the byte ranges of the files we want. Files land in
data/averitec/knowledge_store/<index>.json (or AVERITEC_KS_DIR). Already-present files are skipped.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.averitec import REPO_ROOT, load_subset  # noqa: E402

KS_URL = ("https://huggingface.co/chenxwh/AVeriTeC/resolve/main/"
          "data_store/knowledge_store/dev_knowledge_store.zip")


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file backed by HTTP Range requests (enough for zipfile)."""

    def __init__(self, url: str, client: httpx.Client):
        self.client = client
        head = client.head(url, follow_redirects=True)
        head.raise_for_status()
        self.url = str(head.url)  # resolved CDN URL, so later requests skip the redirect
        self.size = int(head.headers["content-length"])
        self.pos = 0
        self.bytes_read = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        r = self.client.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        r.raise_for_status()
        self.pos += len(r.content)
        self.bytes_read += len(r.content)
        return r.content

    def readinto(self, b) -> int:  # what BufferedReader actually calls
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="fetch all 500 dev claims")
    a = ap.parse_args()

    out = Path(os.getenv("AVERITEC_KS_DIR") or REPO_ROOT / "data" / "averitec" / "knowledge_store")
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(range(500)) if a.all else set(load_subset())
    todo = sorted(i for i in wanted if not (out / f"{i}.json").exists())
    print(f"{len(wanted) - len(todo)} already present, {len(todo)} to fetch -> {out}")
    if not todo:
        return

    with httpx.Client(timeout=120) as client:
        remote = HttpRangeFile(KS_URL, client)
        # A big buffer turns zipfile's many small reads into few large Range requests.
        zf = zipfile.ZipFile(io.BufferedReader(remote, buffer_size=4 * 1024 * 1024))
        by_index = {}
        for info in zf.infolist():
            stem = Path(info.filename).stem
            if not info.is_dir() and info.filename.endswith(".json") and stem.isdigit():
                by_index[int(stem)] = info
        missing = [i for i in todo if i not in by_index]
        if missing:
            print(f"warning: not in zip: {missing}")
        for k, i in enumerate(i for i in todo if i in by_index):
            info = by_index[i]
            tmp = out / f"{i}.json.part"
            with zf.open(info) as src, tmp.open("wb") as dst:
                while chunk := src.read(1024 * 1024):
                    dst.write(chunk)
            tmp.rename(out / f"{i}.json")  # rename last, so a crash never leaves a half file
            print(f"[{k + 1}/{len(todo)}] {i}.json  {info.compress_size / 1e6:.1f} MB zipped  "
                  f"(downloaded so far {remote.bytes_read / 1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
