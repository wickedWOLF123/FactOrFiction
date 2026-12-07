"""One scored run = one ResultRecord line in data/eval/runs/<run_name>/<system>.jsonl.

A record holds what the system produced and what it cost. It never holds gold labels or any
other AVeriTeC gold field: the scorer joins records to the gold by `ks_claim_id`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import REPO_ROOT
from src.schemas import Label

RUNS_DIR = REPO_ROOT / "data" / "eval" / "runs"
System = Literal["full", "single", "majority", "no_skeptic", "single_forced"]
SYSTEMS: tuple[System, ...] = ("full", "single", "majority", "no_skeptic", "single_forced")


class RecordEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    url: str
    quote: str
    stance: str


class ResultRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_name: str
    system: System
    repeat: int = 0  # 0 = the main pass; 1..N = repeats on the repeat slice
    ks_claim_id: int
    post_id: str
    claim_id: str

    label: Label  # the system's verdict
    confidence: int
    decided_by: str  # llm | rule | fallback
    evidence_ids: list[str]  # key evidence the verdict rests on
    evidence: list[RecordEvidence]  # everything the system kept
    stop_reason: str
    votes: list[dict] = Field(default_factory=list)  # majority vote only

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    seconds: float = 0.0
    searches: int = 0
    over_budget_tokens: bool = False  # > the claim's token budget (60K)
    over_budget_seconds: bool = False  # > the claim's time budget (300 s)
    over_budget_searches: bool = False  # > 8 searches

    error: str | None = None
    trace_path: str | None = None  # relative to the run folder
    model: str = ""

    @property
    def over_budget(self) -> bool:
        return self.over_budget_tokens or self.over_budget_seconds or self.over_budget_searches

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.system, self.ks_claim_id, self.repeat)


def append_record(path: Path | str, record: ResultRecord) -> None:
    """Append one line and flush, so an interrupted run loses at most the claim in progress."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")
        f.flush()


def load_records(path: Path | str) -> dict[tuple[str, int, int], ResultRecord]:
    """The records in a file by (system, ks_claim_id, repeat). A rerun appends a new line, so
    the last line for a key wins. A missing file is an empty dict."""
    path = Path(path)
    out: dict[tuple[str, int, int], ResultRecord] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = ResultRecord.model_validate(json.loads(line))
            out[rec.key] = rec
    return out


def load_kept_records(path: Path | str) -> dict[tuple[str, int, int], ResultRecord]:
    """Like `load_records`, but an error line never replaces a successful one: per key the last
    line without an error is kept, and the last error line only when every line has an error.
    (A retry appends its line after the failed one, so this keeps what the scorer keeps.)"""
    path = Path(path)
    out: dict[tuple[str, int, int], ResultRecord] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = ResultRecord.model_validate(json.loads(line))
            if rec.error is None or rec.key not in out or out[rec.key].error is not None:
                out[rec.key] = rec
    return out


def load_kept_run(run_dir: Path | str, systems=SYSTEMS) -> dict[str, list[ResultRecord]]:
    """`load_kept_records` for each system file present in a run folder."""
    run_dir = Path(run_dir)
    return {s: list(load_kept_records(run_dir / f"{s}.jsonl").values()) for s in systems
            if (run_dir / f"{s}.jsonl").exists()}
