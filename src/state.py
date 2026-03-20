"""State management for PromptELO runs."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class RoundStatus(str, Enum):
    PENDING = "pending"
    IMAGES_GENERATED = "images_generated"
    TOURNAMENT_COMPLETE = "tournament_complete"
    SCORED = "scored"


class RunLifecycleStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING_FOR_RAPIDATA = "waiting_for_rapidata"
    COMPLETED = "completed"
    COMPLETED_DRY_RUN = "completed_dry_run"
    FAILED = "failed"
    BLOCKED_MANUAL_REVIEW = "blocked_manual_review"


@dataclass
class OrderRecord:
    stage: str
    order_type: str
    order_id: str | None = None
    name: str = ""
    status: str = "pending"
    creative_ids: list[str] = field(default_factory=list)
    raw_results_path: str | None = None
    validation_set_id: str | None = None


@dataclass
class CreativeRecord:
    id: str
    source: str = "generated"
    creative_type: str = "image"
    title: str = ""
    prompt_text: str = ""
    caption_text: str = ""
    asset_path: str | None = None
    parent_id: str | None = None
    generation: int = 0
    metadata: dict[str, str] = field(default_factory=dict)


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
    compare_order: OrderRecord | None = None


@dataclass
class RunState:
    run_id: str
    config: dict
    concept: str
    lifecycle_status: RunLifecycleStatus = RunLifecycleStatus.QUEUED
    current_stage: str = ""
    last_error: str | None = None
    requested_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    updated_at: str | None = None
    dry_run: bool = False
    rounds: list[RoundState] = field(default_factory=list)
    creatives: dict[str, CreativeRecord] = field(default_factory=dict)
    variants: dict[str, PromptVariant] = field(default_factory=dict)
    images: dict[str, ImageResult] = field(default_factory=dict)
    final_likert: dict[str, LikertResult] = field(default_factory=dict)
    free_text: dict[str, list[str]] = field(default_factory=dict)
    compare_validation_id: str | None = None
    classify_validation_id: str | None = None
    likert_order: OrderRecord | None = None
    feedback_order: OrderRecord | None = None


def _to_serializable(obj: Any) -> Any:
    """Convert dataclass instances and enums to serializable dicts."""
    if isinstance(obj, Enum):
        return obj.value
    return obj


def save_state(state: RunState, run_dir: str) -> None:
    """Save run state to JSON file."""
    os.makedirs(run_dir, exist_ok=True)
    state.updated_at = datetime.now(timezone.utc).isoformat()
    path = os.path.join(run_dir, "state.json")
    with open(path, "w") as f:
        json.dump(asdict(state), f, indent=2, default=_to_serializable)


def _match_result_from_dict(d: dict) -> MatchResult:
    return MatchResult(**d)


def _likert_result_from_dict(d: dict) -> LikertResult:
    return LikertResult(**d)


def _round_state_from_dict(d: dict) -> RoundState:
    d["match_results"] = [_match_result_from_dict(m) for m in d.get("match_results", [])]
    compare_order = d.get("compare_order")
    if compare_order:
        d["compare_order"] = _order_record_from_dict(compare_order)
    # Convert status string back to RoundStatus enum
    status = d.get("status", "pending")
    if isinstance(status, str):
        d["status"] = RoundStatus(status)
    return RoundState(**d)


def _prompt_variant_from_dict(d: dict) -> PromptVariant:
    return PromptVariant(**d)


def _image_result_from_dict(d: dict) -> ImageResult:
    return ImageResult(**d)


def _order_record_from_dict(d: dict) -> OrderRecord:
    return OrderRecord(**d)


def _creative_record_from_dict(d: dict) -> CreativeRecord:
    return CreativeRecord(**d)


def _has_pending_order(data: dict) -> bool:
    statuses = []
    for round_state in data.get("rounds", []):
        if isinstance(round_state, dict):
            compare_order = round_state.get("compare_order")
            if isinstance(compare_order, dict):
                statuses.append(str(compare_order.get("status", "")))
        elif getattr(round_state, "compare_order", None):
            statuses.append(str(round_state.compare_order.status))

    for key in ("likert_order", "feedback_order"):
        order = data.get(key)
        if isinstance(order, dict):
            statuses.append(str(order.get("status", "")))
        elif order is not None:
            statuses.append(str(order.status))

    return any(status in {"created", "preview", "submitted", "processing"} for status in statuses)


def _has_manual_review_block(data: dict) -> bool:
    statuses = []
    for round_state in data.get("rounds", []):
        if isinstance(round_state, dict):
            compare_order = round_state.get("compare_order")
            if isinstance(compare_order, dict):
                statuses.append(str(compare_order.get("status", "")))
        elif getattr(round_state, "compare_order", None):
            statuses.append(str(round_state.compare_order.status))

    for key in ("likert_order", "feedback_order"):
        order = data.get(key)
        if isinstance(order, dict):
            statuses.append(str(order.get("status", "")))
        elif order is not None:
            statuses.append(str(order.status))

    return any(status in {"manualreview", "paused"} for status in statuses)


def _derive_lifecycle_status(data: dict) -> RunLifecycleStatus:
    if _has_manual_review_block(data):
        return RunLifecycleStatus.BLOCKED_MANUAL_REVIEW
    if data.get("last_error"):
        return RunLifecycleStatus.FAILED

    if _has_pending_order(data):
        return RunLifecycleStatus.WAITING_FOR_RAPIDATA

    rounds = data.get("rounds", [])
    expected_rounds = data.get("config", {}).get("evolution", {}).get("num_rounds")
    completed_rounds = sum(
        1
        for round_state in rounds
        if (
            isinstance(round_state, dict) and round_state.get("status") == RoundStatus.SCORED.value
        ) or (
            isinstance(round_state, RoundState) and round_state.status == RoundStatus.SCORED
        )
    )
    dry_run = bool(data.get("dry_run"))
    has_likert = bool(data.get("final_likert"))
    has_feedback = bool(data.get("free_text"))

    if isinstance(expected_rounds, int) and completed_rounds >= expected_rounds:
        if dry_run or (not has_likert and not has_feedback):
            return RunLifecycleStatus.COMPLETED_DRY_RUN
        if has_feedback:
            return RunLifecycleStatus.COMPLETED

    if data.get("started_at"):
        return RunLifecycleStatus.RUNNING
    return RunLifecycleStatus.QUEUED


def _hydrate_creatives(data: dict) -> dict[str, CreativeRecord]:
    creatives = {
        k: _creative_record_from_dict(v) for k, v in data.get("creatives", {}).items()
    }

    if creatives:
        return creatives

    # Backwards compatibility for older state files that only stored variants/images.
    variants = data.get("variants", {})
    images = data.get("images", {})
    for creative_id, variant in variants.items():
        image = images.get(creative_id)
        creatives[creative_id] = CreativeRecord(
            id=creative_id,
            source="generated",
            creative_type="image",
            title=variant.text[:80],
            prompt_text=variant.text,
            asset_path=image.local_path if image else None,
            parent_id=variant.parent_id,
            generation=variant.generation,
        )

    for creative_id, image in images.items():
        if creative_id in creatives:
            continue
        creatives[creative_id] = CreativeRecord(
            id=creative_id,
            source="uploaded",
            creative_type="image",
            title=creative_id,
            asset_path=image.local_path,
        )

    return creatives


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
    data["creatives"] = _hydrate_creatives(data)
    data["final_likert"] = {
        k: _likert_result_from_dict(v) for k, v in data.get("final_likert", {}).items()
    }
    lifecycle_status = data.get("lifecycle_status")
    if isinstance(lifecycle_status, str):
        try:
            data["lifecycle_status"] = RunLifecycleStatus(lifecycle_status)
        except ValueError:
            data["lifecycle_status"] = _derive_lifecycle_status(data)
    else:
        data["lifecycle_status"] = _derive_lifecycle_status(data)
    if data.get("likert_order"):
        data["likert_order"] = _order_record_from_dict(data["likert_order"])
    if data.get("feedback_order"):
        data["feedback_order"] = _order_record_from_dict(data["feedback_order"])
    return RunState(**data)
