"""Typed loader for configs/budgets.yaml. A typo in the YAML fails loudly at startup."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PostBudget(_Strict):
    max_claims: int = Field(ge=1)


class DebateBudget(_Strict):
    max_rounds: int = Field(ge=1)
    searches_per_agent_per_round: int = Field(ge=1)
    results_per_search: int = Field(ge=1)
    max_tokens_per_claim: int = Field(ge=1000)
    max_seconds_per_claim: float = Field(gt=0)


class LLMBudget(_Strict):
    max_concurrent_calls: int = Field(ge=1)


class GateSettings(_Strict):
    min_confidence: int = Field(ge=0, le=100)
    review_on_override: bool
    refetch_quotes: bool


class ToolBudget(_Strict):
    retries: int = Field(ge=0)
    timeout_seconds: float = Field(gt=0)
    web_fallback: Literal["wikipedia", "none"]
    allowed_search_tools: list[Literal["web_search", "wikipedia_search", "scholar_search"]] = (
        Field(min_length=1))


class ReaderBudget(_Strict):
    max_chars_per_source: int = Field(ge=200)
    max_quotes: int = Field(ge=1)


class GuardSettings(_Strict):
    unknown_date_policy: Literal["keep", "drop"]
    extra_blocked_sites: list[str] = Field(default_factory=list)


class MediaLimits(_Strict):
    max_images: int = Field(ge=0)
    max_image_mb: float = Field(gt=0)
    max_audio_files: int = Field(ge=0)
    max_audio_mb: float = Field(gt=0)
    max_audio_seconds: float = Field(gt=0)
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    image_effort: Literal["minimal", "low", "medium", "high"]

    @property
    def max_image_bytes(self) -> int:
        return int(self.max_image_mb * 1024 * 1024)

    @property
    def max_audio_bytes(self) -> int:
        return int(self.max_audio_mb * 1024 * 1024)


class Budgets(_Strict):
    version: int
    post: PostBudget
    debate: DebateBudget
    llm: LLMBudget
    gate: GateSettings
    tools: ToolBudget
    reader: ReaderBudget
    guard: GuardSettings
    media: MediaLimits


@lru_cache
def load_budgets(path: str | Path = CONFIG_DIR / "budgets.yaml") -> Budgets:
    with Path(path).open() as f:
        return Budgets.model_validate(yaml.safe_load(f))
