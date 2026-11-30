"""Save a finished web-API run as a recorded example for the front end's demo mode.

    uv run python scripts/export_demo_run.py data/web_runs/run_1a2b3c4d5e.json titanic

Writes web/src/api/recorded/<name>.json: the check exactly as the API served it, plus its
progress events. Nothing is edited, so a recording is always what the pipeline really answered.
List new names in web/src/api/recorded/index.ts. Refuses files that contain a value from .env.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "src" / "api" / "recorded"
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    name = sys.argv[2]
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise SystemExit("the name may only use a-z, 0-9 and _")
    if not record["result"]:
        raise SystemExit("this run has no result to show")
    check = {k: v for k, v in record.items() if k not in ("events", "skipped")}
    text = json.dumps({"check": check, "events": record["events"]}, ensure_ascii=False, indent=1)
    for key, value in dotenv_values(ROOT / ".env").items():
        if value and len(value) > 8 and SECRET.search(key) and value in text:
            raise SystemExit(f"stopped: the run contains the value of {key}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(f"{path.relative_to(ROOT)}  {len(text) // 1024} KB  {check['status']}")


if __name__ == "__main__":
    main()
