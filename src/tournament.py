"""Tournament matchups using Rapidata compare orders."""

from __future__ import annotations

import logging
import os
from itertools import combinations

from rapidata import RapidataClient

from src.rapidata_ops import (
    build_project_filters,
    build_validation_selections,
    build_video_settings,
    ensure_order_results,
)
from src.state import ImageResult, MatchResult
from src.state import OrderRecord, RoundState

logger = logging.getLogger("promptelo")


def run_matchups(
    image_results: list[ImageResult],
    concept: str,
    validation_set_id: str | None,
    round_num: int,
    config: dict,
    rapi: RapidataClient,
    round_state: RoundState,
    run_dir: str,
    save_checkpoint,
) -> list[MatchResult]:
    """Run round-robin tournament matchups via Rapidata compare order.

    Returns MatchResult for each pair with winner/loser and margin.
    """
    # Build round-robin pairs
    pairs = list(combinations(range(len(image_results)), 2))
    pair_ids = [(image_results[i].variant_id, image_results[j].variant_id) for i, j in pairs]
    datapoints = [
        [image_results[i].local_path, image_results[j].local_path]
        for i, j in pairs
    ]
    private_metadata = [
        {"left_id": left_id, "right_id": right_id, "pair_index": str(idx)}
        for idx, (left_id, right_id) in enumerate(pair_ids)
    ]

    logger.info(f"Round {round_num + 1}: {len(pairs)} matchups from {len(image_results)} images")
    if not pairs:
        logger.info("Skipping compare order because fewer than 2 creatives are available")
        return []

    if round_state.compare_order is None:
        round_state.compare_order = OrderRecord(
            stage=f"tournament_round_{round_num + 1}",
            order_type="compare",
            name=f"PromptELO Round {round_num + 1}",
            creative_ids=list(round_state.variant_ids),
            validation_set_id=validation_set_id,
        )

    filters = build_project_filters(config)
    settings = build_video_settings([image.local_path for image in image_results])
    selections = build_validation_selections(
        validation_set_id=validation_set_id,
        responses_per_datapoint=config["tournament"]["responses_per_matchup"],
        config=config,
    )

    results = ensure_order_results(
        rapi=rapi,
        create_order=lambda: rapi.order.create_compare_order(
            name=f"PromptELO Round {round_num + 1}",
            instruction=config["tournament"]["instruction"],
            datapoints=datapoints,
            contexts=[concept] * len(pairs),
            responses_per_datapoint=config["tournament"]["responses_per_matchup"],
            validation_set_id=None if selections else validation_set_id,
            filters=filters or None,
            settings=settings or None,
            selections=selections,
            private_metadata=private_metadata,
        ),
        order_record=round_state.compare_order,
        run_dir=run_dir,
        raw_results_filename=f"round_{round_num + 1}_raw_results.json",
        config=config,
        save_checkpoint=save_checkpoint,
    )
    logger.debug(f"Raw results: {results}")

    # Parse results into MatchResult objects
    match_results = _parse_compare_results(results, pair_ids, image_results)
    return match_results


def _parse_compare_results(
    results: dict,
    pair_ids: list[tuple[str, str]],
    image_results: list[ImageResult],
) -> list[MatchResult]:
    """Parse Rapidata compare results into MatchResult objects.

    Compare results structure (per datapoint): each metric key maps to a dict
    with asset names as keys and vote counts/ratios as values.
    The SDK's to_pandas() normalizes these into A_<metric> and B_<metric> columns.
    """
    match_results = []
    result_rows = results.get("results", [])

    for idx, (fallback_vid_a, fallback_vid_b) in enumerate(pair_ids):
        if idx >= len(result_rows):
            logger.warning(f"Missing result for pair {fallback_vid_a} vs {fallback_vid_b}")
            continue

        row = result_rows[idx]
        metadata = _extract_private_metadata(row)
        vid_a = metadata.get("left_id", fallback_vid_a)
        vid_b = metadata.get("right_id", fallback_vid_b)

        score_a, score_b = _extract_pair_scores(row, vid_a, vid_b, image_results)

        if score_a >= score_b:
            winner_id, loser_id = vid_a, vid_b
            win_margin = score_a / (score_a + score_b) if (score_a + score_b) > 0 else 0.5
        else:
            winner_id, loser_id = vid_b, vid_a
            win_margin = score_b / (score_a + score_b) if (score_a + score_b) > 0 else 0.5

        match_results.append(MatchResult(
            winner_id=winner_id,
            loser_id=loser_id,
            win_margin=win_margin,
            raw_result=row,
        ))

    logger.info(f"Parsed {len(match_results)} match results")
    return match_results


def _extract_private_metadata(row: dict) -> dict[str, str]:
    metadata = row.get("privateMetadata") or row.get("private_metadata") or {}
    if isinstance(metadata, dict):
        return {str(k): str(v) for k, v in metadata.items()}
    return {}


def _extract_pair_scores(
    row: dict,
    vid_a: str,
    vid_b: str,
    image_results: list[ImageResult],
) -> tuple[float, float]:
    """Extract scores for a pair from a compare result row.

    The SDK compare result format has metric keys that map to dicts with
    asset names (typically filenames or paths) as keys. We try multiple
    strategies to match assets back to variant IDs.
    """
    # Build lookup: variant_id -> possible asset name fragments
    id_to_basename = {img.variant_id: os.path.basename(img.local_path) for img in image_results}

    # Strategy 1: Look for summedUserScoresRatios (common metric key)
    scores = row.get("summedUserScoresRatios", None)
    if scores is None:
        # Try to find any dict-valued metric in the row
        for key, value in row.items():
            if isinstance(value, dict) and len(value) >= 2:
                scores = value
                break

    if scores is None:
        logger.warning(f"No score dict found in result row for {vid_a} vs {vid_b}: {row}")
        return 0.5, 0.5

    # Strategy 2: If scores has exactly 2 numeric entries, take them in order
    # (The SDK orders them as asset A then asset B, matching datapoint order)
    numeric_entries = [(k, v) for k, v in scores.items()
                       if isinstance(v, (int, float)) and k not in ("Both", "Neither")]

    if len(numeric_entries) == 2:
        return float(numeric_entries[0][1]), float(numeric_entries[1][1])

    # Strategy 3: Match by variant ID or filename in the keys
    score_a = None
    score_b = None
    basename_a = id_to_basename.get(vid_a, "")
    basename_b = id_to_basename.get(vid_b, "")

    for key, value in scores.items():
        if not isinstance(value, (int, float)):
            continue
        if vid_a in key or basename_a in key:
            score_a = float(value)
        elif vid_b in key or basename_b in key:
            score_b = float(value)

    if score_a is not None and score_b is not None:
        return score_a, score_b

    # Strategy 4: Fallback — use first two numeric values
    if len(numeric_entries) >= 2:
        return float(numeric_entries[0][1]), float(numeric_entries[1][1])

    logger.warning(f"Could not parse scores for {vid_a} vs {vid_b}: {scores}")
    return 0.5, 0.5
