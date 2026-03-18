"""Free-text feedback collection using Rapidata."""

from __future__ import annotations

import logging

from rapidata import RapidataClient, FreeTextMinimumCharacters

from src.rapidata_ops import build_project_filters, ensure_order_results
from src.rapidata_ops import build_video_settings
from src.state import ImageResult
from src.state import OrderRecord

logger = logging.getLogger("promptelo")


def run_free_text(
    top_images: list[ImageResult],
    concept: str,
    config: dict,
    rapi: RapidataClient,
    order_record: OrderRecord,
    run_dir: str,
    save_checkpoint,
) -> dict[str, list[str]]:
    """Collect free-text feedback for top images via Rapidata."""
    logger.info(f"Collecting free-text feedback for {len(top_images)} images")

    combined_filters = build_project_filters(
        config,
        extra_language_codes=config["feedback"].get("language_filter", []),
    )

    results = ensure_order_results(
        rapi=rapi,
        create_order=lambda: rapi.order.create_free_text_order(
            name="PromptELO Qualitative Feedback",
            instruction=config["feedback"]["instruction"],
            datapoints=[img.local_path for img in top_images],
            contexts=[concept] * len(top_images),
            responses_per_datapoint=config["feedback"]["responses_per_image"],
            settings=[
                FreeTextMinimumCharacters(config["feedback"]["min_characters"]),
                *build_video_settings([img.local_path for img in top_images]),
            ],
            filters=combined_filters or None,
            private_metadata=[{"creative_id": img.variant_id} for img in top_images],
        ),
        order_record=order_record,
        run_dir=run_dir,
        raw_results_filename="free_text_raw_results.json",
        config=config,
        save_checkpoint=save_checkpoint,
    )
    logger.debug(f"Raw feedback results: {results}")

    return _parse_free_text_results(results, top_images)


def _parse_free_text_results(
    results: dict,
    top_images: list[ImageResult],
) -> dict[str, list[str]]:
    """Parse free-text results into dict of variant_id -> list of responses."""
    result_rows = results.get("results", [])
    feedback_by_id = {img.variant_id: [] for img in top_images}
    seen_ids = set()

    for idx, row in enumerate(result_rows):
        fallback_id = top_images[idx].variant_id if idx < len(top_images) else None
        metadata = row.get("privateMetadata") or row.get("private_metadata") or {}
        creative_id = metadata.get("creative_id") if isinstance(metadata, dict) else None
        if not creative_id:
            creative_id = fallback_id
        if not creative_id:
            continue
        responses = []

        # Try extracting from aggregatedResults (list of strings)
        aggregated = row.get("aggregatedResults", [])
        if aggregated:
            responses = [r for r in aggregated if isinstance(r, str) and r.strip()]

        # Fallback: try detailedResults (list of dicts with answerText)
        if not responses:
            detailed = row.get("detailedResults", [])
            for entry in detailed:
                text = entry.get("answerText", "") or entry.get("response", "")
                if text and text.strip():
                    responses.append(text)

        feedback_by_id[creative_id] = responses
        seen_ids.add(creative_id)
        logger.info(f"Variant {creative_id}: {len(responses)} feedback responses")

    for img in top_images:
        if img.variant_id not in seen_ids:
            logger.warning(f"Missing feedback result for {img.variant_id}")

    return feedback_by_id
