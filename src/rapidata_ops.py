"""Shared Rapidata helpers for filters, order lifecycle, and result persistence."""

from __future__ import annotations

import logging
import os
from typing import Callable

from dotenv import load_dotenv
from rapidata import (
    CountryFilter,
    LabelingSelection,
    LanguageFilter,
    PlayVideoUntilTheEndSetting,
    RapidataClient,
    UserScoreFilter,
    ValidationSelection,
)

from src.state import OrderRecord
from src.ingest import is_video_reference

logger = logging.getLogger("promptelo")


def build_rapidata_client() -> RapidataClient:
    """Build a Rapidata client, preferring explicit env credentials for hosted deployments."""
    load_dotenv()

    client_id = os.environ.get("RAPIDATA_CLIENT_ID")
    client_secret = os.environ.get("RAPIDATA_CLIENT_SECRET")
    environment = os.environ.get("RAPIDATA_ENVIRONMENT", "rapidata.ai")
    oauth_scope = os.environ.get("RAPIDATA_OAUTH_SCOPE", "openid roles email")
    cert_path = os.environ.get("RAPIDATA_CERT_PATH") or None

    if bool(client_id) != bool(client_secret):
        raise EnvironmentError(
            "Set both RAPIDATA_CLIENT_ID and RAPIDATA_CLIENT_SECRET, or neither. "
            "A single credential value is not enough."
        )

    if client_id and client_secret:
        logger.info("Using Rapidata client credentials from environment variables")
        return RapidataClient(
            client_id=client_id,
            client_secret=client_secret,
            environment=environment,
            oauth_scope=oauth_scope,
            cert_path=cert_path,
        )

    logger.info("Using Rapidata saved credentials or interactive login flow")
    return RapidataClient(
        environment=environment,
        oauth_scope=oauth_scope,
        cert_path=cert_path,
    )


def build_project_filters(
    config: dict,
    extra_language_codes: list[str] | None = None,
) -> list:
    """Build Rapidata audience filters from project-level config."""
    audience = config["project"]["audience"]
    filters = []

    language_codes = audience.get("language_filter", []) + (extra_language_codes or [])
    deduped_language_codes = list(dict.fromkeys(code for code in language_codes if code))
    if deduped_language_codes:
        filters.append(LanguageFilter(deduped_language_codes))

    country_filter = audience.get("country_filter", [])
    if country_filter:
        filters.append(CountryFilter(country_filter))

    lower = audience.get("user_score_min")
    upper = audience.get("user_score_max")
    if lower is not None or upper is not None:
        filters.append(
            UserScoreFilter(
                lower_bound=0.0 if lower is None else float(lower),
                upper_bound=1.0 if upper is None else float(upper),
            )
        )

    return filters


def build_validation_selections(
    validation_set_id: str | None,
    responses_per_datapoint: int,
    config: dict,
) -> list | None:
    """Build explicit validation + labeling selections when enabled."""
    if not validation_set_id:
        return None
    if not config["project"]["rapidata"].get("use_validation_selection", True):
        return None
    return [
        ValidationSelection(validation_set_id=validation_set_id, amount=1),
        LabelingSelection(amount=responses_per_datapoint),
    ]


def build_video_settings(asset_refs: list[str]) -> list:
    """Force labelers to watch the clip when any asset is a video."""
    if any(is_video_reference(asset_ref) for asset_ref in asset_refs):
        return [PlayVideoUntilTheEndSetting()]
    return []


def ensure_order_results(
    rapi: RapidataClient,
    create_order: Callable[[], object],
    order_record: OrderRecord,
    run_dir: str,
    raw_results_filename: str,
    config: dict,
    save_checkpoint: Callable[[], None],
) -> dict:
    """Create or resume a Rapidata order and return its results."""
    if order_record.order_id:
        order = rapi.order.get_order_by_id(order_record.order_id)
        logger.info("Resuming Rapidata order %s for %s", order_record.order_id, order_record.stage)
    else:
        order = create_order()
        order_record.order_id = order.id
        order_record.name = getattr(order, "name", order_record.name)
        order_record.status = normalize_order_status(order.get_status())
        save_checkpoint()

    status = normalize_order_status(order.get_status())
    order_record.status = status
    save_checkpoint()

    if status == "created" and config["project"]["rapidata"].get("preview_orders", True):
        logger.info("Previewing Rapidata order %s", order_record.order_id)
        order.preview()
        status = normalize_order_status(order.get_status())
        order_record.status = status
        save_checkpoint()

    if status in {"created", "preview"}:
        logger.info("Submitting Rapidata order %s", order_record.order_id)
        order.run()
        status = normalize_order_status(order.get_status())
        order_record.status = status
        save_checkpoint()

    if status in {"submitted", "processing"}:
        try:
            order.display_progress_bar()
        finally:
            status = normalize_order_status(order.get_status())
            order_record.status = status
            save_checkpoint()

    if status == "manualreview":
        raise RuntimeError(
            f"Rapidata order {order_record.order_id} entered manual review. Resume this run after the order is approved."
        )
    if status == "paused":
        raise RuntimeError(
            f"Rapidata order {order_record.order_id} is paused. Resume this run after it continues."
        )
    if status == "failed":
        raise RuntimeError(f"Rapidata order {order_record.order_id} failed.")

    if config["project"]["rapidata"].get("open_results_in_browser", False):
        order.view()

    results = order.get_results()
    raw_results_path = os.path.join(run_dir, raw_results_filename)
    results.to_json(raw_results_path)

    order_record.raw_results_path = raw_results_path
    order_record.status = normalize_order_status(order.get_status())
    save_checkpoint()
    return results


def normalize_order_status(status: object) -> str:
    """Normalize Rapidata order state enums/strings to lowercase strings."""
    value = getattr(status, "value", status)
    return str(value).strip().lower().replace(" ", "")
