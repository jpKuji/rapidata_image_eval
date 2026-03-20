"""PromptELO — evolutionary and hybrid creative review with Rapidata."""

from __future__ import annotations

import argparse
import logging
import os
import uuid
from datetime import datetime, timezone

import yaml

from src.feedback import run_free_text
from src.imagegen import _PartialBatchError, generate_batch
from src.ingest import is_video_creative_type, resolve_source_url
from src.promptgen import expand_seed, mutate
from src.rapidata_ops import build_rapidata_client
from src.rating import run_likert
from src.scoring import compute_win_rates, select_survivors
from src.state import (
    CreativeRecord,
    OrderRecord,
    PromptVariant,
    RoundState,
    RoundStatus,
    RunLifecycleStatus,
    RunState,
    load_state,
    save_state,
)
from src.tournament import run_matchups
from src.utils import ensure_env_vars, get_runs_dir, load_config, setup_logging
from src.validation import create_classification_validation, create_compare_validation

logger = logging.getLogger("promptelo")
_UNSET = object()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PromptELO: evolve or review creatives with human feedback")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--resume", type=str, default=None, help="Run ID to resume")
    parser.add_argument("--run-id", type=str, default=None, help="Explicit run ID for a new run")
    parser.add_argument("--rounds", type=int, default=None, help="Override number of rounds")
    parser.add_argument("--dry-run", action="store_true", help="Skip Rapidata orders (LLM + image prep only)")
    return parser.parse_args()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_resume_config(args: argparse.Namespace, run_dir: str, state: RunState) -> dict:
    """Load config for a resumed run, preferring the run-specific snapshot."""
    if args.config != "config.yaml":
        return load_config(args.config)

    run_config_path = os.path.join(run_dir, "run_config.yaml")
    if os.path.exists(run_config_path):
        return load_config(run_config_path)
    return state.config


def _seed_concept(config: dict) -> str:
    return (config.get("seed", {}).get("concept") or "").strip()


def _default_concept(config: dict) -> str:
    review_context = (config.get("project", {}).get("review_context") or "").strip()
    if review_context:
        return review_context

    concept = _seed_concept(config)
    if concept:
        return concept

    goal = config["project"]["evaluation_goal"].replace("_", " ")
    return f"{goal} creative review"


def _review_context(config: dict) -> str:
    review_context = (config.get("project", {}).get("review_context") or "").strip()
    if review_context:
        return review_context
    return _default_concept(config)


def _validation_concept(config: dict) -> str:
    return _seed_concept(config) or _review_context(config)


def _display_text(state: RunState, creative_id: str) -> str:
    creative = state.creatives.get(creative_id)
    if creative:
        if creative.prompt_text:
            return creative.prompt_text
        if creative.caption_text:
            return creative.caption_text
        if creative.title:
            return creative.title
    variant = state.variants.get(creative_id)
    if variant:
        return variant.text
    return creative_id


def print_leaderboard(state: RunState) -> None:
    """Print final leaderboard to console."""
    print("\n" + "=" * 70)
    print("PROMPTELO LEADERBOARD")
    print("=" * 70)

    entries = []
    creative_ids = list(state.creatives.keys() or state.variants.keys())
    for creative_id in creative_ids:
        creative = state.creatives.get(creative_id)
        likert = state.final_likert.get(creative_id)
        win_rate = None
        for rnd in reversed(state.rounds):
            if creative_id in rnd.win_rates:
                win_rate = rnd.win_rates[creative_id]
                break

        entries.append({
            "id": creative_id,
            "label": _display_text(state, creative_id),
            "generation": creative.generation if creative else 0,
            "source": creative.source if creative else "generated",
            "win_rate": win_rate,
            "likert": likert.weighted_score if likert else None,
        })

    entries.sort(key=lambda e: (e["likert"] or 0, e["win_rate"] or 0), reverse=True)

    for rank, entry in enumerate(entries, 1):
        wr = f"{entry['win_rate']:.2f}" if entry["win_rate"] is not None else "N/A"
        lk = f"{entry['likert']:.2f}" if entry["likert"] is not None else "N/A"
        label = entry["label"][:60]
        print(
            f"#{rank:2d} | {entry['source']:<9} | Gen {entry['generation']} | "
            f"WR: {wr} | Likert: {lk} | {label}"
        )

    if state.free_text:
        print("\n" + "-" * 70)
        print("FREE-TEXT FEEDBACK HIGHLIGHTS")
        print("-" * 70)
        for creative_id, responses in state.free_text.items():
            print(f"\n[{creative_id}] {_display_text(state, creative_id)[:60]}...")
            for resp in responses[:3]:
                print(f"  -> {resp[:100]}")
            if len(responses) > 3:
                print(f"  ... and {len(responses) - 3} more responses")

    print("\n" + "=" * 70)


def _recover_active_ids(state: RunState) -> list[str]:
    """Recover active creative IDs from state on resume."""
    if not state.rounds:
        if state.creatives:
            return list(state.creatives.keys())
        return list(state.variants.keys())

    last_round = state.rounds[-1]
    if last_round.status != RoundStatus.SCORED:
        return list(last_round.variant_ids)

    active_ids = list(last_round.survivor_ids)

    all_round_variant_ids = set()
    for round_state in state.rounds:
        all_round_variant_ids.update(round_state.variant_ids)

    creative_records = state.creatives or {
        variant_id: CreativeRecord(
            id=variant_id,
            source="generated",
            creative_type="image",
            title=variant.text[:80],
            prompt_text=variant.text,
            parent_id=variant.parent_id,
            generation=variant.generation,
        )
        for variant_id, variant in state.variants.items()
    }

    for creative_id, creative in creative_records.items():
        if creative_id in all_round_variant_ids:
            continue
        if creative.parent_id in last_round.survivor_ids:
            active_ids.append(creative_id)

    return active_ids


def _completed_round_count(state: RunState) -> int:
    count = 0
    for round_state in state.rounds:
        if round_state.status == RoundStatus.SCORED:
            count += 1
        else:
            break
    return count


def _register_generated_variants(state: RunState, variants: list[PromptVariant], creative_type: str) -> None:
    for variant in variants:
        state.variants[variant.id] = variant
        image = state.images.get(variant.id)
        state.creatives[variant.id] = CreativeRecord(
            id=variant.id,
            source="generated",
            creative_type=creative_type,
            title=variant.text[:80],
            prompt_text=variant.text,
            asset_path=image.local_path if image else None,
            parent_id=variant.parent_id,
            generation=variant.generation,
        )


def _register_uploaded_creatives(state: RunState, config: dict) -> bool:
    changed = False
    creative_type = config["project"]["creative_type"]
    for entry in config["inputs"].get("uploaded_creatives", []):
        creative_id = entry.get("creative_id") or uuid.uuid4().hex[:8]
        if creative_id in state.creatives:
            continue

        asset_path = entry["asset_path"]
        title = entry.get("title") or os.path.basename(asset_path)
        caption_text = entry.get("caption_text", "")

        state.creatives[creative_id] = CreativeRecord(
            id=creative_id,
            source="uploaded",
            creative_type=entry.get("creative_type", creative_type),
            title=title,
            caption_text=caption_text,
            asset_path=asset_path,
            metadata={
                "original_filename": os.path.basename(asset_path),
            },
        )
        state.images[creative_id] = state.images.get(creative_id) or _image_result_for(creative_id, asset_path)
        changed = True
    return changed


def _register_source_url_creatives(state: RunState, run_dir: str, config: dict) -> bool:
    changed = False
    default_type = config["project"]["creative_type"]
    for source in config["inputs"].get("source_urls", []):
        if isinstance(source, str):
            source = {
                "creative_id": uuid.uuid4().hex[:8],
                "url": source,
                "creative_type": default_type,
            }

        creative_id = source.get("creative_id") or uuid.uuid4().hex[:8]
        if creative_id in state.creatives:
            continue

        resolved = resolve_source_url(
            {
                "creative_id": creative_id,
                "url": source["url"],
                "creative_type": source.get("creative_type", default_type),
                "title": source.get("title", ""),
            },
            run_dir=run_dir,
        )
        state.creatives[creative_id] = CreativeRecord(
            id=creative_id,
            source="linked",
            creative_type=resolved["creative_type"],
            title=resolved["title"],
            asset_path=resolved["asset_path"],
            metadata=resolved["metadata"],
        )
        state.images[creative_id] = state.images.get(creative_id) or _image_result_for(
            creative_id,
            resolved["asset_path"],
        )
        changed = True
    return changed


def _image_result_for(creative_id: str, asset_path: str):
    from src.state import ImageResult

    return ImageResult(variant_id=creative_id, local_path=asset_path)


def _sync_creatives_with_images(state: RunState) -> None:
    for creative_id, image in state.images.items():
        creative = state.creatives.get(creative_id)
        if creative:
            creative.asset_path = image.local_path


def _validate_top_k(active_ids: list[str], top_k: int) -> None:
    if len(active_ids) < top_k:
        raise ValueError(
            f"evolution.top_k is {top_k}, but only {len(active_ids)} creatives are available for comparison"
        )


def _save_run_config_snapshot(config: dict, run_dir: str) -> None:
    path = os.path.join(run_dir, "run_config.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def _stage_run(
    state: RunState,
    run_dir: str,
    *,
    lifecycle_status: RunLifecycleStatus | None = None,
    current_stage: str | None = None,
    last_error: str | object = _UNSET,
    clear_last_error: bool = False,
    started: bool = False,
    finished: bool = False,
    dry_run: bool | None = None,
) -> None:
    now = _utc_now()
    if not state.requested_at:
        state.requested_at = now
    if lifecycle_status is not None:
        state.lifecycle_status = lifecycle_status
    if current_stage is not None:
        state.current_stage = current_stage
    if clear_last_error:
        state.last_error = None
    elif last_error is not _UNSET:
        state.last_error = str(last_error) if last_error is not None else None
    if started and not state.started_at:
        state.started_at = now
    if finished:
        state.finished_at = now
    if dry_run is not None:
        state.dry_run = dry_run
    save_state(state, run_dir)


def _has_seed_concept(config: dict) -> bool:
    return bool(_seed_concept(config))


def _uses_video_assets(state: RunState, creative_ids: list[str]) -> bool:
    return any(
        is_video_creative_type(state.creatives.get(creative_id, CreativeRecord(id=creative_id)).creative_type)
        for creative_id in creative_ids
    )


def _needs_xai(config: dict) -> bool:
    review_mode = config["project"]["review_mode"]
    creative_type = config["project"]["creative_type"]
    if review_mode == "upload":
        return False
    if is_video_creative_type(creative_type):
        return False
    if review_mode == "generate":
        return True
    return _has_seed_concept(config)


def _is_manual_review_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "manual review" in text or "paused" in text


def run_with_args(args: argparse.Namespace) -> RunState:
    state: RunState | None = None
    run_dir: str | None = None
    log: logging.Logger | None = None

    try:
        runs_dir = get_runs_dir()
        if args.resume:
            run_dir = os.path.join(runs_dir, args.resume)
            state = load_state(run_dir)
            config = _load_resume_config(args, run_dir, state)
        else:
            config = load_config(args.config)
            run_id = args.run_id or uuid.uuid4().hex[:8]
            run_dir = os.path.join(runs_dir, run_id)
            state_path = os.path.join(run_dir, "state.json")
            if os.path.exists(state_path):
                raise FileExistsError(f"Run {run_id} already exists. Use --resume {run_id} instead.")
            state = RunState(
                run_id=run_id,
                config=config,
                concept=_default_concept(config),
                requested_at=_utc_now(),
                dry_run=args.dry_run,
                current_stage="Queued",
            )
            save_state(state, run_dir)

        if args.rounds is not None:
            config["evolution"]["num_rounds"] = args.rounds

        review_mode = config["project"]["review_mode"]
        creative_type = config["project"]["creative_type"]

        if review_mode == "generate" and is_video_creative_type(creative_type):
            raise ValueError("Video generation is not implemented yet. Use upload mode with video files or source URLs.")
        if review_mode == "generate" and not _has_seed_concept(config):
            raise ValueError("seed.concept is required for generate mode.")

        if _needs_xai(config) and not args.dry_run:
            ensure_env_vars("XAI_API_KEY")

        state.config = config
        state.concept = _default_concept(config)
        if args.dry_run:
            state.dry_run = True

        _save_run_config_snapshot(config, run_dir)
        log = setup_logging(state.run_id, run_dir)
        if args.resume:
            log.info("Resumed run %s", state.run_id)

        _stage_run(
            state,
            run_dir,
            lifecycle_status=RunLifecycleStatus.RUNNING,
            current_stage="Preparing run",
            clear_last_error=True,
            started=True,
            dry_run=args.dry_run,
        )

        _sync_creatives_with_images(state)
        if config["inputs"].get("uploaded_creatives"):
            _stage_run(state, run_dir, current_stage="Registering uploaded creatives")
        if _register_uploaded_creatives(state, config):
            save_state(state, run_dir)

        if config["inputs"].get("source_urls"):
            _stage_run(state, run_dir, current_stage="Importing public source links")
        if _register_source_url_creatives(state, run_dir, config):
            save_state(state, run_dir)

        log.info("PromptELO run %s — concept: %s", state.run_id, state.concept)
        log.info(
            "Config: %s rounds, top-%s, mode=%s, goal=%s",
            config["evolution"]["num_rounds"],
            config["evolution"]["top_k"],
            review_mode,
            config["project"]["evaluation_goal"],
        )

        if not args.dry_run:
            _stage_run(state, run_dir, current_stage="Connecting to Rapidata")
        rapi = None if args.dry_run else build_rapidata_client()

        if review_mode != "upload" and not is_video_creative_type(creative_type) and not state.variants and _has_seed_concept(config):
            _stage_run(state, run_dir, current_stage="Generating first creative batch")
            log.info("Generating seed prompts...")
            variants = expand_seed(_seed_concept(config), config)
            _register_generated_variants(state, variants, creative_type)
            save_state(state, run_dir)
            log.info("Created %s seed variants", len(variants))

        num_rounds = config["evolution"]["num_rounds"]
        top_k = config["evolution"]["top_k"]
        audience_context = _review_context(config)
        validation_context = _validation_concept(config)
        active_ids = _recover_active_ids(state)
        if not active_ids:
            raise ValueError("No creatives are available to review. Provide uploads or generate variants.")
        _validate_top_k(active_ids, top_k)

        completed_rounds = _completed_round_count(state)

        for round_num in range(completed_rounds, num_rounds):
            if round_num < len(state.rounds):
                round_state = state.rounds[round_num]
                active_ids = list(round_state.variant_ids)
            else:
                round_state = RoundState(
                    round_num=round_num,
                    status=RoundStatus.PENDING,
                    variant_ids=list(active_ids),
                )
                state.rounds.append(round_state)
                save_state(state, run_dir)

            round_label = f"Round {round_num + 1}/{num_rounds}"
            _stage_run(state, run_dir, current_stage=f"{round_label}: preparing assets")
            log.info("\n%s", "=" * 50)
            log.info("ROUND %s/%s", round_num + 1, num_rounds)
            log.info("%s", "=" * 50)

            active_variants = [state.variants[creative_id] for creative_id in active_ids if creative_id in state.variants]
            need_images = [variant for variant in active_variants if variant.id not in state.images]
            if need_images:
                _stage_run(state, run_dir, current_stage=f"{round_label}: generating creatives")
                log.info("Generating %s new images...", len(need_images))
                try:
                    new_images = generate_batch(need_images, run_dir, config, state.images)
                except _PartialBatchError as exc:
                    state.images.update({img.variant_id: img for img in exc.partial_results})
                    _sync_creatives_with_images(state)
                    save_state(state, run_dir)
                    log.error("Image generation failed after %s images. State saved.", len(exc.partial_results))
                    raise exc.original_error from exc
                state.images.update({img.variant_id: img for img in new_images})
                _sync_creatives_with_images(state)
                round_state.status = RoundStatus.IMAGES_GENERATED
                save_state(state, run_dir)
            else:
                round_state.status = RoundStatus.IMAGES_GENERATED
                save_state(state, run_dir)
                log.info("All assets already available")

            use_compare_validation = not _uses_video_assets(state, active_ids)
            if state.compare_validation_id is None and not args.dry_run and use_compare_validation:
                _stage_run(state, run_dir, current_stage=f"{round_label}: creating quality checks")
                log.info("Creating compare validation set...")
                state.compare_validation_id = create_compare_validation(
                    rapi, validation_context, run_dir, config
                )
                save_state(state, run_dir)

            if not args.dry_run:
                missing_assets = [creative_id for creative_id in active_ids if creative_id not in state.images]
                if missing_assets:
                    raise ValueError(f"Missing asset paths for creatives: {', '.join(missing_assets)}")

                active_images = [state.images[creative_id] for creative_id in active_ids]
                _stage_run(
                    state,
                    run_dir,
                    lifecycle_status=RunLifecycleStatus.WAITING_FOR_RAPIDATA,
                    current_stage=f"{round_label}: collecting human comparisons",
                )
                match_results = run_matchups(
                    active_images,
                    audience_context,
                    state.compare_validation_id if use_compare_validation else None,
                    round_num,
                    config,
                    rapi,
                    round_state,
                    run_dir,
                    lambda: save_state(state, run_dir),
                )
                round_state.match_results = match_results
                round_state.status = RoundStatus.TOURNAMENT_COMPLETE
                save_state(state, run_dir)
                _stage_run(
                    state,
                    run_dir,
                    lifecycle_status=RunLifecycleStatus.RUNNING,
                    current_stage=f"{round_label}: scoring results",
                )
            else:
                log.info("[DRY RUN] Skipping tournament")
                match_results = []

            if match_results:
                win_rates = compute_win_rates(match_results, active_ids)
                survivor_ids = select_survivors(win_rates, top_k)
            else:
                win_rates = {creative_id: 0.0 for creative_id in active_ids}
                survivor_ids = active_ids[:top_k]

            round_state.win_rates = win_rates
            round_state.survivor_ids = survivor_ids
            round_state.status = RoundStatus.SCORED
            save_state(state, run_dir)

            log.info("Survivors: %s", survivor_ids)
            for survivor_id in survivor_ids:
                wr = win_rates.get(survivor_id, 0.0)
                log.info("  %s (WR: %.2f): %s", survivor_id, wr, _display_text(state, survivor_id)[:60])

            if round_num < num_rounds - 1:
                generated_survivors = [state.variants[sid] for sid in survivor_ids if sid in state.variants]
                if generated_survivors and review_mode != "upload" and not is_video_creative_type(creative_type):
                    _stage_run(state, run_dir, current_stage=f"{round_label}: evolving top creatives")
                    log.info("Mutating generated survivors...")
                    mutations = mutate(
                        generated_survivors,
                        config["evolution"]["mutations_per_survivor"],
                        _seed_concept(config),
                        win_rates,
                        config,
                    )
                    _register_generated_variants(state, mutations, creative_type)
                    save_state(state, run_dir)
                    log.info("Created %s mutations", len(mutations))
                    mutation_ids = [mutation.id for mutation in mutations]
                else:
                    mutation_ids = []

                active_ids = list(survivor_ids) + mutation_ids
                _validate_top_k(active_ids, top_k)
            else:
                active_ids = list(survivor_ids)

        final_survivor_ids = state.rounds[-1].survivor_ids if state.rounds else active_ids[:top_k]

        if not state.final_likert and not args.dry_run:
            _stage_run(state, run_dir, current_stage="Preparing final scoring")
            log.info("\nRunning final rating...")
            use_classification_validation = not _uses_video_assets(state, final_survivor_ids)
            if state.classify_validation_id is None and use_classification_validation:
                log.info("Creating classification validation set...")
                state.classify_validation_id = create_classification_validation(
                    rapi, validation_context, run_dir, config
                )
                save_state(state, run_dir)

            if state.likert_order is None:
                state.likert_order = OrderRecord(
                    stage="final_rating",
                    order_type="classification",
                    name="PromptELO Final Rating",
                    creative_ids=list(final_survivor_ids),
                    validation_set_id=state.classify_validation_id,
                )
                save_state(state, run_dir)

            finalist_images = [state.images[survivor_id] for survivor_id in final_survivor_ids]
            _stage_run(
                state,
                run_dir,
                lifecycle_status=RunLifecycleStatus.WAITING_FOR_RAPIDATA,
                current_stage="Collecting final human ratings",
            )
            state.final_likert = run_likert(
                finalist_images,
                audience_context,
                state.classify_validation_id if use_classification_validation else None,
                config,
                rapi,
                state.likert_order,
                run_dir,
                lambda: save_state(state, run_dir),
            )
            save_state(state, run_dir)
            _stage_run(
                state,
                run_dir,
                lifecycle_status=RunLifecycleStatus.RUNNING,
                current_stage="Final ratings collected",
            )
        elif args.dry_run:
            log.info("[DRY RUN] Skipping final rating")

        if not state.free_text and not args.dry_run:
            _stage_run(
                state,
                run_dir,
                lifecycle_status=RunLifecycleStatus.WAITING_FOR_RAPIDATA,
                current_stage="Collecting written feedback",
            )
            log.info("\nCollecting free-text feedback...")

            top_n = config["feedback"]["top_n"]
            if state.final_likert:
                sorted_finalists = sorted(
                    final_survivor_ids,
                    key=lambda creative_id: state.final_likert.get(creative_id).weighted_score if creative_id in state.final_likert else 0,
                    reverse=True,
                )
            else:
                sorted_finalists = list(final_survivor_ids)
            top_ids = sorted_finalists[:top_n]
            top_images = [state.images[creative_id] for creative_id in top_ids]

            if state.feedback_order is None:
                state.feedback_order = OrderRecord(
                    stage="free_text_feedback",
                    order_type="free_text",
                    name="PromptELO Qualitative Feedback",
                    creative_ids=list(top_ids),
                )
                save_state(state, run_dir)

            state.free_text = run_free_text(
                top_images,
                audience_context,
                config,
                rapi,
                state.feedback_order,
                run_dir,
                lambda: save_state(state, run_dir),
            )
            save_state(state, run_dir)
            _stage_run(
                state,
                run_dir,
                lifecycle_status=RunLifecycleStatus.RUNNING,
                current_stage="Written feedback collected",
            )
        elif args.dry_run:
            log.info("[DRY RUN] Skipping free-text feedback")

        final_status = RunLifecycleStatus.COMPLETED_DRY_RUN if args.dry_run else RunLifecycleStatus.COMPLETED
        final_stage = "Dry run completed" if args.dry_run else "Run completed"
        _stage_run(
            state,
            run_dir,
            lifecycle_status=final_status,
            current_stage=final_stage,
            finished=True,
        )

        print_leaderboard(state)
        log.info("\nRun data saved to: %s/", run_dir)
        print(f"\nOpen the dashboard and view run `{state.run_id}` to explore results.")
        return state

    except Exception as exc:
        if state is not None and run_dir is not None:
            blocked = _is_manual_review_error(exc)
            _stage_run(
                state,
                run_dir,
                lifecycle_status=(
                    RunLifecycleStatus.BLOCKED_MANUAL_REVIEW
                    if blocked else RunLifecycleStatus.FAILED
                ),
                current_stage=(
                    "Waiting for Rapidata approval"
                    if blocked else "Run failed"
                ),
                last_error=str(exc),
                finished=not blocked,
            )
            if log is not None:
                log.exception("Run failed")
        raise


def main() -> None:
    args = parse_args()
    run_with_args(args)


if __name__ == "__main__":
    main()
