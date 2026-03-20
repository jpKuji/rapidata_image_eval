"""Utility functions for PromptELO."""

from __future__ import annotations

import copy
import logging
import os
import time
from typing import Any, Callable, TypeVar

import httpx
import yaml
from dotenv import load_dotenv

BASE_LOGGER_NAME = "promptelo"
T = TypeVar("T")

_GOAL_TEMPLATES = {
    "scroll_stop": {
        "tournament_instruction": "Which creative is more likely to make someone stop scrolling on TikTok?",
        "rating_instruction": "How strong is this creative at making someone stop scrolling?",
        "feedback_instruction": (
            "What makes this creative likely or unlikely to stop someone while scrolling TikTok? "
            "Be specific about what catches attention or gets ignored."
        ),
    },
    "clarity": {
        "tournament_instruction": "Which creative makes it clearer what the app does and why it matters?",
        "rating_instruction": "How clearly does this creative explain what the app does?",
        "feedback_instruction": (
            "What is clear or confusing about this creative? Mention anything that makes the app feel easy "
            "or hard to understand."
        ),
    },
    "install_intent": {
        "tournament_instruction": "Which creative is more likely to make someone want to try or install the app?",
        "rating_instruction": "How likely is this creative to make someone want to try or install the app?",
        "feedback_instruction": (
            "What makes this creative more or less convincing as an app ad? Mention trust, curiosity, and why "
            "someone would or would not want to try it."
        ),
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "project": {
        "review_mode": "generate",
        "creative_type": "image",
        "evaluation_goal": "scroll_stop",
        "review_context": "",
        "audience": {
            "language_filter": ["en"],
            "country_filter": [],
            "user_score_min": None,
            "user_score_max": None,
        },
        "rapidata": {
            "preview_orders": True,
            "open_results_in_browser": False,
            "use_validation_selection": True,
        },
    },
    "inputs": {
        "uploaded_creatives": [],
        "source_urls": [],
    },
    "seed": {
        "concept": "a cozy coffee shop in winter",
        "num_initial_variants": 6,
    },
    "evolution": {
        "num_rounds": 3,
        "top_k": 3,
        "mutations_per_survivor": 1,
        "mutation_temperature": 0.9,
    },
    "tournament": {
        "responses_per_matchup": 25,
        "instruction": _GOAL_TEMPLATES["scroll_stop"]["tournament_instruction"],
    },
    "final_rating": {
        "responses_per_image": 25,
        "instruction": _GOAL_TEMPLATES["scroll_stop"]["rating_instruction"],
        "scale": ["1: Poor", "2: Below average", "3: Average", "4: Good", "5: Excellent"],
        "language_filter": ["en"],
    },
    "feedback": {
        "top_n": 3,
        "responses_per_image": 15,
        "instruction": _GOAL_TEMPLATES["scroll_stop"]["feedback_instruction"],
        "min_characters": 20,
        "language_filter": ["en"],
    },
    "image_generation": {
        "model": "grok-imagine-image",
        "base_url": "https://api.x.ai/v1",
    },
    "llm": {
        "provider": "xai",
        "model": "grok-4-1-fast-reasoning",
        "base_url": "https://api.x.ai/v1",
    },
}


def setup_logging(run_id: str, run_dir: str) -> logging.Logger:
    """Set up logging with shared parent handlers for the full promptelo namespace."""
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.abspath(os.path.join(run_dir, "run.log"))

    base_logger = logging.getLogger(BASE_LOGGER_NAME)
    base_logger.setLevel(logging.DEBUG)
    base_logger.propagate = False

    if not any(
        isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
        for handler in base_logger.handlers
    ):
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
        base_logger.addHandler(console)

    for handler in list(base_logger.handlers):
        if isinstance(handler, logging.FileHandler):
            base_logger.removeHandler(handler)
            handler.close()

    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    base_logger.addHandler(file_handler)

    logger = logging.getLogger(f"{BASE_LOGGER_NAME}.{run_id}")
    logger.setLevel(logging.DEBUG)
    return logger


def retry_call(
    operation_name: str,
    func: Callable[[], T],
    attempts: int = 3,
    delay_seconds: float = 1.0,
) -> T:
    """Retry a transient external operation a few times before failing."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001 - external SDKs raise many exception types
            last_error = exc
            if attempt >= attempts:
                break
            logging.getLogger(BASE_LOGGER_NAME).warning(
                "%s failed on attempt %s/%s: %s. Retrying in %.1fs...",
                operation_name,
                attempt,
                attempts,
                exc,
                delay_seconds,
            )
            time.sleep(delay_seconds)
    assert last_error is not None
    raise last_error


def download_image(url: str, dest_path: str) -> str:
    """Download an image from URL to local path. Returns dest_path."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    def _download() -> str:
        with httpx.Client(timeout=60) as client:
            resp = client.get(url)
            resp.raise_for_status()
            with open(dest_path, "wb") as f:
                f.write(resp.content)
        return dest_path

    return retry_call("Image download", _download, attempts=3, delay_seconds=1.5)


def load_config(path: str) -> dict:
    """Load YAML config file, merge defaults, and validate the result."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return normalize_config(raw)


def normalize_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Merge defaults, apply goal-specific templates, and validate config."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    raw = raw or {}
    _deep_merge(config, raw)

    goal = config["project"]["evaluation_goal"]
    if goal not in _GOAL_TEMPLATES:
        raise ValueError(f"Unsupported evaluation_goal: {goal}")

    template = _GOAL_TEMPLATES[goal]
    if _key_missing(raw, "tournament", "instruction"):
        config["tournament"]["instruction"] = template["tournament_instruction"]
    if _key_missing(raw, "final_rating", "instruction"):
        config["final_rating"]["instruction"] = template["rating_instruction"]
    if _key_missing(raw, "feedback", "instruction"):
        config["feedback"]["instruction"] = template["feedback_instruction"]

    audience_languages = config["project"]["audience"]["language_filter"]
    if _key_missing(raw, "final_rating", "language_filter"):
        config["final_rating"]["language_filter"] = list(audience_languages)
    if _key_missing(raw, "feedback", "language_filter"):
        config["feedback"]["language_filter"] = list(audience_languages)

    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Validate the normalized config so runtime failures are easier to understand."""
    project = config["project"]
    if project["review_mode"] not in {"generate", "upload", "hybrid"}:
        raise ValueError("project.review_mode must be one of: generate, upload, hybrid")
    if project["creative_type"] not in {"image", "image_with_text", "video", "video_with_text"}:
        raise ValueError("project.creative_type must be one of: image, image_with_text, video, video_with_text")
    if project["evaluation_goal"] not in _GOAL_TEMPLATES:
        raise ValueError("project.evaluation_goal must be one of: scroll_stop, clarity, install_intent")
    if not isinstance(project.get("review_context", ""), str):
        raise ValueError("project.review_context must be a string")

    uploaded = config["inputs"].get("uploaded_creatives", [])
    if not isinstance(uploaded, list):
        raise ValueError("inputs.uploaded_creatives must be a list")
    for creative in uploaded:
        if not isinstance(creative, dict):
            raise ValueError("Each uploaded creative must be a mapping")
        if "asset_path" not in creative or not creative["asset_path"]:
            raise ValueError("Each uploaded creative must include asset_path")

    source_urls = config["inputs"].get("source_urls", [])
    if not isinstance(source_urls, list):
        raise ValueError("inputs.source_urls must be a list")
    for source in source_urls:
        if isinstance(source, str):
            if not source.strip():
                raise ValueError("inputs.source_urls cannot contain empty strings")
            continue
        if not isinstance(source, dict):
            raise ValueError("Each source URL must be a string or mapping")
        if not source.get("url"):
            raise ValueError("Each source URL mapping must include url")

    if config["evolution"]["top_k"] < 1:
        raise ValueError("evolution.top_k must be at least 1")
    if config["seed"]["num_initial_variants"] < 1:
        raise ValueError("seed.num_initial_variants must be at least 1")

    language_filter = project["audience"]["language_filter"]
    if not isinstance(language_filter, list):
        raise ValueError("project.audience.language_filter must be a list")
    if project["audience"]["country_filter"] is None:
        raise ValueError("project.audience.country_filter must be a list, not null")

    min_score = project["audience"].get("user_score_min")
    max_score = project["audience"].get("user_score_max")
    if min_score is not None and max_score is not None and float(min_score) > float(max_score):
        raise ValueError("project.audience.user_score_min cannot be greater than user_score_max")


def _deep_merge(target: dict[str, Any], overrides: dict[str, Any]) -> None:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value


def _key_missing(raw: dict[str, Any], *path: str) -> bool:
    cursor: Any = raw
    for part in path:
        if not isinstance(cursor, dict) or part not in cursor:
            return True
        cursor = cursor[part]
    return False


def get_runs_dir() -> str:
    """Return the configured run storage directory."""
    return os.path.abspath(os.environ.get("PROMPTELO_RUNS_DIR", "runs"))


def ensure_env_vars(*keys: str) -> None:
    """Ensure required environment variables are set. Loads .env first."""
    load_dotenv()
    missing = [k for k in keys if not os.environ.get(k)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}. "
            f"Set them in .env or your shell environment."
        )
