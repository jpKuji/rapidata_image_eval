"""State management for PromptELO runs."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class RoundStatus(str, Enum):
    PENDING = "pending"
    IMAGES_GENERATED = "images_generated"
    TOURNAMENT_COMPLETE = "tournament_complete"
    SCORED = "scored"


@dataclass
class PromptVariant:
    id: str
    text: str
    parent_id: str | None = None
    generation: int = 0

    @staticmethod
    def create(text: str, parent_id: str | None = None, generation: int = 0) -> PromptVariant:
        return PromptVariant(
            id=uuid.uuid4().hex[:8],
            text=text,
            parent_id=parent_id,
            generation=generation,
        )


@dataclass
class ImageResult:
    variant_id: str
    local_path: str


@dataclass
class MatchResult:
    winner_id: str
    loser_id: str
    win_margin: float
    raw_result: dict = field(default_factory=dict)


@dataclass
class LikertResult:
    variant_id: str
    weighted_score: float
    distribution: dict[str, float] = field(default_factory=dict)
    raw_result: dict = field(default_factory=dict)


@dataclass
class RoundState:
    round_num: int
    status: RoundStatus = RoundStatus.PENDING
    variant_ids: list[str] = field(default_factory=list)
    match_results: list[MatchResult] = field(default_factory=list)
    win_rates: dict[str, float] = field(default_factory=dict)
    survivor_ids: list[str] = field(default_factory=list)


@dataclass
class RunState:
    run_id: str
    config: dict
    concept: str
    rounds: list[RoundState] = field(default_factory=list)
    variants: dict[str, PromptVariant] = field(default_factory=dict)
    images: dict[str, ImageResult] = field(default_factory=dict)
    final_likert: dict[str, LikertResult] = field(default_factory=dict)
    free_text: dict[str, list[str]] = field(default_factory=dict)
    compare_validation_id: str | None = None
    classify_validation_id: str | None = None


def _to_serializable(obj: Any) -> Any:
    """Convert dataclass instances and enums to serializable dicts."""
    if isinstance(obj, Enum):
        return obj.value
    return obj


def save_state(state: RunState, run_dir: str) -> None:
    """Save run state to JSON file."""
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "state.json")
    with open(path, "w") as f:
        json.dump(asdict(state), f, indent=2, default=_to_serializable)


def _match_result_from_dict(d: dict) -> MatchResult:
    return MatchResult(**d)


def _likert_result_from_dict(d: dict) -> LikertResult:
    return LikertResult(**d)


def _round_state_from_dict(d: dict) -> RoundState:
    d["match_results"] = [_match_result_from_dict(m) for m in d.get("match_results", [])]
    # Convert status string back to RoundStatus enum
    status = d.get("status", "pending")
    if isinstance(status, str):
        d["status"] = RoundStatus(status)
    return RoundState(**d)


def _prompt_variant_from_dict(d: dict) -> PromptVariant:
    return PromptVariant(**d)


def _image_result_from_dict(d: dict) -> ImageResult:
    return ImageResult(**d)


def load_state(run_dir: str) -> RunState:
    """Load run state from JSON file."""
    path = os.path.join(run_dir, "state.json")
    with open(path) as f:
        data = json.load(f)

    data["rounds"] = [_round_state_from_dict(r) for r in data.get("rounds", [])]
    data["variants"] = {
        k: _prompt_variant_from_dict(v) for k, v in data.get("variants", {}).items()
    }
    data["images"] = {
        k: _image_result_from_dict(v) for k, v in data.get("images", {}).items()
    }
    data["final_likert"] = {
        k: _likert_result_from_dict(v) for k, v in data.get("final_likert", {}).items()
    }
    return RunState(**data)
