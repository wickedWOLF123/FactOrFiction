"""Append-only JSONL trace writer: one TraceEvent per line.

    tracer = Tracer.new("claim_finder_demo")      # -> traces/<timestamp>_claim_finder_demo.jsonl
    tracer.emit(TraceEvent(run_id=..., event="llm_call", ...))

    import pandas as pd
    df = pd.read_json(tracer.path, lines=True)
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from src.schemas import TraceEvent

TRACES_DIR = Path(__file__).resolve().parent.parent / "traces"


class Tracer:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # parallel LangGraph branches may write at once

    @classmethod
    def new(cls, name: str) -> Tracer:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return cls(TRACES_DIR / f"{stamp}_{name}.jsonl")

    def emit(self, event: TraceEvent) -> None:
        line = event.model_dump_json(exclude_none=True)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
