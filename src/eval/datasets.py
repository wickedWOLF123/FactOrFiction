"""The eval datasets the runner, the scorer and the confusion script know.

    averitec      text claims, offline knowledge store (the default; nothing changes for it)
    averimatec    image-text claims, live search
    claimreview   ClaimReview2024+: claims with or without an image, live search
    veritas       VeriTaS: claims with a video or images, live search

Every loader returns items with `ks_claim_id` (an integer id), `post` (what a system gets) and
`gold.label` (one of our four labels; for scoring only).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

DEFAULT = "averitec"


@dataclass(frozen=True)
class Dataset:
    name: str
    title: str
    live_search: bool  # False: the claim's own AVeriTeC knowledge store (LOCAL_SEARCH=true)
    load: Callable[[], list]
    extra_blocked_sites: Callable[[], list[str]]  # added to the guard's fact-check blocklist


def _averitec() -> list:
    from src.eval.averitec import load_averitec

    return load_averitec()


def _averimatec() -> list:
    from src.eval.averimatec import load_averimatec

    return load_averimatec()


def _averimatec_sites() -> list[str]:
    from src.eval.averimatec import fact_check_sites

    return fact_check_sites()


def _claimreview() -> list:
    from src.eval.claimreview import load_claimreview

    return load_claimreview()


def _claimreview_sites() -> list[str]:
    from src.eval.claimreview import fact_check_sites

    return fact_check_sites()


def _veritas() -> list:
    from src.eval.veritas import load_veritas

    return load_veritas()


def _veritas_sites() -> list[str]:
    from src.eval.veritas import fact_check_sites

    return fact_check_sites()


DATASETS: dict[str, Dataset] = {
    "averitec": Dataset("averitec", "AVeriTeC dev", False, _averitec, list),
    "averimatec": Dataset("averimatec", "AVerImaTeC", True, _averimatec, _averimatec_sites),
    "claimreview": Dataset("claimreview", "ClaimReview2024+", True, _claimreview,
                           _claimreview_sites),
    "veritas": Dataset("veritas", "VeriTaS", True, _veritas, _veritas_sites),
}


def dataset_of_run(run_dir: Path | str) -> str:
    """The dataset a run folder was made with (its manifest says so; old runs are AVeriTeC)."""
    path = Path(run_dir) / "manifest.json"
    if not path.exists():
        return DEFAULT
    return json.loads(path.read_text()).get("dataset", DEFAULT)
