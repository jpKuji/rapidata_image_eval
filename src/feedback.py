"""Free-text feedback collection using Rapidata."""

from __future__ import annotations

import logging

from rapidata import RapidataClient, LanguageFilter, FreeTextMinimumCharacters

from src.state import ImageResult

logger = logging.getLogger("promptelo")


def run_free_text(
    top_images: list[ImageResult],
    concept: str,
    config: dict,
    rapi: RapidataClient,
) -> dict[str, list[str]]:
    """Collect free-text feedback for top images via Rapidata."""
    logger.info(f"Collecting free-text feedback for {len(top_images)} images")

    order = rapi.order.create_free_text_order(
        name="PromptELO Qualitative Feedback",
        instruction=config["feedback"]["instruction"],
        datapoints=[img.local_path for img in top_images],
        responses_per_datapoint=config["feedback"]["responses_per_image"],
        settings=[FreeTextMinimumCharacters(config["feedback"]["min_characters"])],
        filters=[LanguageFilter(config["feedback"]["language_filter"])],
    ).run()

    order.display_progress_bar()
    logger.info("Free-text feedback completed. Opening results view...")
    order.view()

    results = order.get_results()
    logger.debug(f"Raw feedback results: {results}")

    return _parse_free_text_results(results, top_images)


def _parse_free_text_results(
    results: dict,
    top_images: list[ImageResult],
) -> dict[str, list[str]]:
    """Parse free-text results into dict of variant_id -> list of responses."""
    feedback = {}
    result_rows = results.get("results", [])

    for idx, img in enumerate(top_images):
        if idx >= len(result_rows):
            logger.warning(f"Missing feedback result for {img.variant_id}")
            feedback[img.variant_id] = []
            continue

        row = result_rows[idx]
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

        feedback[img.variant_id] = responses
        logger.info(f"Variant {img.variant_id}: {len(responses)} feedback responses")

    return feedback
