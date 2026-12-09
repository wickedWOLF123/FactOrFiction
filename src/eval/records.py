"""One scored run = one ResultRecord line in data/eval/runs/<run_name>/<system>.jsonl.

A record holds what the system produced and what it cost. It never holds gold labels or any
other AVeriTeC gold field: the scorer joins records to the gold by `ks_claim_id`.

Runs on the other datasets (src/eval/datasets.py) add the DATASET_FIELDS below. An AVeriTeC
record leaves them unset and they are not written, so its lines look exactly as before.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.config import REPO_ROOT
from src.schemas import Label

RUNS_DIR = REPO_ROOT / "data" / "eval" / "runs"
# full_no_media: the full system on the same claims without the Media Agent's text (what does
# the media text add?). On a claim with no media it is the same as `full`.
# single_forced: the single agent made to spend its whole search budget.
System = Literal["full", "single", "majority", "no_skeptic", "single_forced", "full_no_media"]
SYSTEMS: tuple[System, ...] = ("full", "single", "majority", "no_skeptic", "single_forced",
                              "full_no_media")
# Set only by runs on a dataset other than AVeriTeC; left out of the file when None.
DATASET_FIELDS = ("dataset", "search_backends", "guard_dropped", "n_media", "media_tokens",
                  "media_seconds", "media_failed")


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

    dataset: str | None = None  # averimatec | claimreview
    search_backends: dict[str, int] | None = None  # searches per backend that answered
    guard_dropped: dict[str, int] | None = None  # results the guard dropped, by reason
    n_media: int | None = None  # media files the claim came with
    # The Media Agent's own cost (already inside the totals above). None for the systems that
    # read the image inside their own calls (single, majority): it cannot be separated there.
    media_tokens: int | None = None
    media_seconds: float | None = None
    media_failed: int | None = None  # media files that could not be read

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
        unset = {name for name in DATASET_FIELDS if getattr(record, name) is None}
        f.write(record.model_dump_json(exclude=unset) + "\n")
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
