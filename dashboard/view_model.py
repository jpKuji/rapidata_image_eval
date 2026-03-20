"""Pure view-model helpers for the Streamlit dashboard."""

from __future__ import annotations

import math
import re
from collections import Counter

from src.ingest import infer_creative_type
from src.state import RunLifecycleStatus

WORKFLOW_LABELS = {
    "generate": "Start from a brief",
    "upload": "Review my own creatives",
    "hybrid": "Mix my creatives with generated options",
}

GOAL_LABELS = {
    "scroll_stop": "Stop the scroll",
    "clarity": "Explain the idea clearly",
    "install_intent": "Make people want to try it",
}

PRESET_DEFINITIONS = {
    "fast": {
        "label": "Fast",
        "description": "Cheaper and quicker. Best for checking direction.",
        "num_rounds": 1,
        "num_initial_variants": 4,
        "top_k": 2,
        "responses_per_matchup": 15,
        "responses_per_image": 15,
        "feedback_responses_per_image": 8,
        "feedback_top_n": 2,
    },
    "standard": {
        "label": "Standard",
        "description": "Balanced signal, speed, and cost.",
        "num_rounds": 3,
        "num_initial_variants": 6,
        "top_k": 3,
        "responses_per_matchup": 25,
        "responses_per_image": 25,
        "feedback_responses_per_image": 15,
        "feedback_top_n": 3,
    },
    "deep": {
        "label": "Deep dive",
        "description": "Slowest but strongest signal. Better for higher-stakes calls.",
        "num_rounds": 4,
        "num_initial_variants": 8,
        "top_k": 4,
        "responses_per_matchup": 40,
        "responses_per_image": 40,
        "feedback_responses_per_image": 20,
        "feedback_top_n": 4,
    },
}

STATUS_LABELS = {
    RunLifecycleStatus.QUEUED.value: "Queued",
    RunLifecycleStatus.RUNNING.value: "Running",
    RunLifecycleStatus.WAITING_FOR_RAPIDATA.value: "Waiting for people on Rapidata",
    RunLifecycleStatus.COMPLETED.value: "Completed",
    RunLifecycleStatus.COMPLETED_DRY_RUN.value: "Completed (dry run)",
    RunLifecycleStatus.FAILED.value: "Failed",
    RunLifecycleStatus.BLOCKED_MANUAL_REVIEW.value: "Needs Rapidata approval",
}

STATUS_DESCRIPTIONS = {
    RunLifecycleStatus.QUEUED.value: "The worker has not picked this run up yet.",
    RunLifecycleStatus.RUNNING.value: "The worker is actively preparing assets or processing results.",
    RunLifecycleStatus.WAITING_FOR_RAPIDATA.value: "The run is waiting for human responses or order completion on Rapidata.",
    RunLifecycleStatus.COMPLETED.value: "All scoring and feedback steps finished successfully.",
    RunLifecycleStatus.COMPLETED_DRY_RUN.value: "Creative generation finished, but human scoring was skipped on purpose.",
    RunLifecycleStatus.FAILED.value: "The run stopped because of an error.",
    RunLifecycleStatus.BLOCKED_MANUAL_REVIEW.value: "A Rapidata order needs approval or manual attention before the run can continue.",
}

_STOPWORDS = {
    "about", "after", "again", "also", "around", "because", "been", "being", "between",
    "both", "could", "does", "dont", "from", "gets", "have", "image", "into", "just",
    "like", "likely", "looks", "make", "more", "most", "much", "need", "really", "that",
    "their", "them", "then", "there", "they", "this", "very", "what", "when", "with",
    "would", "your", "scroll", "creative", "video", "ad", "app",
}


def default_new_run_draft(config: dict) -> dict:
    return {
        "workflow_choice": config["project"]["review_mode"],
        "evaluation_goal": config["project"]["evaluation_goal"],
        "generation_brief": config.get("seed", {}).get("concept", ""),
        "review_context": config.get("project", {}).get("review_context", ""),
        "uploaded_assets": [],
        "source_url_text": "",
        "creative_type_override": config["project"]["creative_type"],
        "depth_preset": "standard",
        "last_applied_preset": None,
        "language_codes": ",".join(config["project"]["audience"].get("language_filter", ["en"])),
        "country_codes": ",".join(config["project"]["audience"].get("country_filter", [])),
        "use_quality_filter": False,
        "min_user_score": 0.7,
        "preview_orders": config["project"]["rapidata"].get("preview_orders", True),
        "dry_run": False,
        "num_rounds": config.get("evolution", {}).get("num_rounds", 3),
        "num_initial_variants": config.get("seed", {}).get("num_initial_variants", 6),
        "top_k": config.get("evolution", {}).get("top_k", 3),
        "responses_per_matchup": config.get("tournament", {}).get("responses_per_matchup", 25),
        "responses_per_image": config.get("final_rating", {}).get("responses_per_image", 25),
        "feedback_responses_per_image": config.get("feedback", {}).get("responses_per_image", 15),
        "feedback_top_n": config.get("feedback", {}).get("top_n", 3),
    }


def apply_preset(draft: dict, preset_key: str) -> None:
    preset = PRESET_DEFINITIONS[preset_key]
    draft["depth_preset"] = preset_key
    draft["last_applied_preset"] = preset_key
    draft["num_rounds"] = preset["num_rounds"]
    draft["num_initial_variants"] = preset["num_initial_variants"]
    draft["top_k"] = preset["top_k"]
    draft["responses_per_matchup"] = preset["responses_per_matchup"]
    draft["responses_per_image"] = preset["responses_per_image"]
    draft["feedback_responses_per_image"] = preset["feedback_responses_per_image"]
    draft["feedback_top_n"] = preset["feedback_top_n"]


def workflow_label(workflow_choice: str) -> str:
    return WORKFLOW_LABELS[workflow_choice]


def goal_label(goal: str) -> str:
    return GOAL_LABELS[goal]


def humanize_status(status: str) -> str:
    return STATUS_LABELS.get(status, status.replace("_", " ").title())


def status_description(status: str) -> str:
    return STATUS_DESCRIPTIONS.get(status, "")


def infer_creative_type_from_inputs(
    uploaded_assets: list[dict],
    source_url_text: str,
    fallback: str = "image",
) -> str:
    references = [asset.get("name", "") for asset in uploaded_assets]
    references.extend(line.strip() for line in source_url_text.splitlines() if line.strip())
    if not references:
        return fallback

    inferred = [infer_creative_type(reference, fallback="video") for reference in references]
    if any(item.startswith("video") for item in inferred):
        return "video"
    return "image"


def external_input_count(draft: dict) -> int:
    url_count = len([line for line in draft.get("source_url_text", "").splitlines() if line.strip()])
    return len(draft.get("uploaded_assets", [])) + url_count


def initial_pool_size(draft: dict) -> int:
    workflow_choice = draft["workflow_choice"]
    uploads = external_input_count(draft)
    generated = draft["num_initial_variants"] if workflow_choice in {"generate", "hybrid"} and draft.get("generation_brief", "").strip() else 0
    if workflow_choice == "generate":
        return generated
    if workflow_choice == "upload":
        return uploads
    return uploads + generated


def generation_enabled(draft: dict) -> bool:
    if draft["workflow_choice"] == "generate":
        return True
    if draft["workflow_choice"] != "hybrid":
        return False
    return bool(draft.get("generation_brief", "").strip())


def draft_blockers(draft: dict) -> list[str]:
    blockers = []
    workflow_choice = draft["workflow_choice"]
    has_brief = bool(draft.get("generation_brief", "").strip())
    has_external_inputs = external_input_count(draft) > 0
    creative_type = draft.get("creative_type_override", "image")

    if workflow_choice == "generate" and not has_brief:
        blockers.append("Add a generation brief so PromptELO knows what to create.")
    if workflow_choice == "generate" and creative_type.startswith("video"):
        blockers.append("Video generation is not supported yet. Use image generation or switch to reviewing uploaded videos.")
    if workflow_choice == "upload" and not has_external_inputs:
        blockers.append("Upload at least one creative or paste a public video URL.")
    if workflow_choice == "hybrid":
        if not has_brief:
            blockers.append("Add a generation brief so PromptELO can create the extra comparison options.")
        if not has_external_inputs:
            blockers.append("Upload at least one creative or paste a public video URL to mix with generated options.")

    pool_size = initial_pool_size(draft)
    if pool_size and draft["top_k"] > pool_size:
        blockers.append("The shortlist is larger than the starting creative pool. Reduce the shortlist or add more inputs.")

    return blockers


def estimate_workload(draft: dict) -> dict[str, int]:
    pool_size = max(initial_pool_size(draft), 1)
    top_k = max(1, min(draft["top_k"], pool_size))
    num_rounds = draft["num_rounds"] if generation_enabled(draft) else 1

    compare_pairs = math.comb(pool_size, 2)
    compare_pairs += max(num_rounds - 1, 0) * math.comb(max(top_k * 2, 2), 2) if generation_enabled(draft) else 0

    compare_responses = compare_pairs * draft["responses_per_matchup"]
    rating_responses = top_k * draft["responses_per_image"]
    feedback_responses = min(top_k, draft["feedback_top_n"]) * draft["feedback_responses_per_image"]

    return {
        "pool_size": pool_size,
        "compare_pairs": compare_pairs,
        "compare_responses": compare_responses,
        "rating_responses": rating_responses,
        "feedback_responses": feedback_responses,
    }


def short_label(text: str, limit: int = 90) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def extract_feedback_themes(responses: list[str], limit: int = 5) -> list[str]:
    token_counter: Counter[str] = Counter()
    phrase_counter: Counter[str] = Counter()

    for response in responses:
        normalized = re.sub(r"[^a-z0-9\s]", " ", response.lower())
        words = [word for word in normalized.split() if len(word) >= 4 and word not in _STOPWORDS]
        token_counter.update(words)
        phrase_counter.update(
            " ".join(pair)
            for pair in zip(words, words[1:])
            if pair[0] != pair[1]
        )

    phrases = [phrase for phrase, count in phrase_counter.most_common(limit) if count >= 2]
    themes = phrases[:]
    for word, count in token_counter.most_common(limit * 2):
        if count < 2:
            continue
        if word not in themes:
            themes.append(word)
        if len(themes) >= limit:
            break
    return themes[:limit]


def quote_candidates(responses: list[str], limit: int = 3) -> list[str]:
    unique = []
    seen = set()
    for response in sorted(responses, key=len, reverse=True):
        cleaned = " ".join(response.split())
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        unique.append(cleaned)
        if len(unique) >= limit:
            break
    return unique
