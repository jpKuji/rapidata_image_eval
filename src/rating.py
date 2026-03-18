"""Final Likert rating using Rapidata classification orders."""

from __future__ import annotations

import logging

from rapidata import RapidataClient, NoShuffle

from src.rapidata_ops import (
    build_project_filters,
    build_validation_selections,
    build_video_settings,
    ensure_order_results,
)
from src.state import ImageResult, LikertResult
from src.state import OrderRecord

logger = logging.getLogger("promptelo")


def run_likert(
    finalists: list[ImageResult],
    concept: str,
    validation_set_id: str | None,
    config: dict,
    rapi: RapidataClient,
    order_record: OrderRecord,
    run_dir: str,
    save_checkpoint,
) -> dict[str, LikertResult]:
    """Run Likert rating for finalist images via Rapidata classification order."""
    scale = config["final_rating"]["scale"]

    logger.info(f"Running Likert rating for {len(finalists)} finalists")

    combined_filters = build_project_filters(
        config,
        extra_language_codes=config["final_rating"].get("language_filter", []),
    )

    selections = build_validation_selections(
        validation_set_id=validation_set_id,
        responses_per_datapoint=config["final_rating"]["responses_per_image"],
        config=config,
    )
    settings = [NoShuffle(), *build_video_settings([finalist.local_path for finalist in finalists])]
    private_metadata = [{"creative_id": finalist.variant_id} for finalist in finalists]

    results = ensure_order_results(
        rapi=rapi,
        create_order=lambda: rapi.order.create_classification_order(
            name="PromptELO Final Rating",
            instruction=config["final_rating"]["instruction"],
            answer_options=scale,
            datapoints=[f.local_path for f in finalists],
            contexts=[concept] * len(finalists),
            responses_per_datapoint=config["final_rating"]["responses_per_image"],
            validation_set_id=None if selections else validation_set_id,
            settings=settings,
            filters=combined_filters or None,
            selections=selections,
            private_metadata=private_metadata,
        ),
        order_record=order_record,
        run_dir=run_dir,
        raw_results_filename="final_likert_raw_results.json",
        config=config,
        save_checkpoint=save_checkpoint,
    )
    logger.debug(f"Raw Likert results: {results}")

    return _parse_likert_results(results, finalists, scale)


def _parse_likert_results(
    results: dict,
    finalists: list[ImageResult],
    scale: list[str],
) -> dict[str, LikertResult]:
    """Parse classification results into LikertResult objects."""
    likert_results = {}
    result_rows = results.get("results", [])
    finalists_by_id = {finalist.variant_id: finalist for finalist in finalists}

    for idx, finalist in enumerate(finalists):
        if idx >= len(result_rows):
            logger.warning(f"Missing Likert result for {finalist.variant_id}")
            continue

        row = result_rows[idx]
        metadata = row.get("privateMetadata") or row.get("private_metadata") or {}
        creative_id = metadata.get("creative_id") if isinstance(metadata, dict) else None
        finalist = finalists_by_id.get(creative_id, finalist)
        scores = row.get("summedUserScoresRatios", row)

        # Build distribution and compute weighted score
        distribution = {}
        weighted_score = 0.0

        for option in scale:
            ratio = 0.0
            if option in scores:
                ratio = float(scores[option])
            elif isinstance(scores, dict):
                # Try matching by prefix number
                for key, val in scores.items():
                    if key.startswith(option[0]):
                        ratio = float(val)
                        break

            distribution[option] = ratio
            # Extract numeric value from option (e.g., "4" from "4: Good")
            numeric_val = int(option.split(":")[0])
            weighted_score += numeric_val * ratio

        likert_results[finalist.variant_id] = LikertResult(
            variant_id=finalist.variant_id,
            weighted_score=weighted_score,
            distribution=distribution,
            raw_result=row,
        )

        logger.info(f"Variant {finalist.variant_id}: Likert score = {weighted_score:.2f}")

    return likert_results
