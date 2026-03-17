"""Final Likert rating using Rapidata classification orders."""

from __future__ import annotations

import logging

from rapidata import RapidataClient, LanguageFilter, NoShuffle

from src.state import ImageResult, LikertResult

logger = logging.getLogger("promptelo")


def run_likert(
    finalists: list[ImageResult],
    concept: str,
    validation_set_id: str,
    config: dict,
    rapi: RapidataClient,
) -> dict[str, LikertResult]:
    """Run Likert rating for finalist images via Rapidata classification order."""
    scale = config["final_rating"]["scale"]

    logger.info(f"Running Likert rating for {len(finalists)} finalists")

    order = rapi.order.create_classification_order(
        name="PromptELO Final Rating",
        instruction=config["final_rating"]["instruction"],
        answer_options=scale,
        datapoints=[f.local_path for f in finalists],
        contexts=[concept] * len(finalists),
        responses_per_datapoint=config["final_rating"]["responses_per_image"],
        validation_set_id=validation_set_id,
        settings=[NoShuffle()],
        filters=[LanguageFilter(config["final_rating"]["language_filter"])],
    ).run()

    order.display_progress_bar()
    logger.info("Likert rating completed. Opening results view...")
    order.view()

    results = order.get_results()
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

    for idx, finalist in enumerate(finalists):
        if idx >= len(result_rows):
            logger.warning(f"Missing Likert result for {finalist.variant_id}")
            continue

        row = result_rows[idx]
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
