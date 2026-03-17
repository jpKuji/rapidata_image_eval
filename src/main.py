"""PromptELO — Evolutionary prompt optimization with human evaluation.

CLI entrypoint for running the full evolutionary loop.
"""

from __future__ import annotations

import argparse
import logging
import os
import uuid

from rapidata import RapidataClient

from src.feedback import run_free_text
from src.imagegen import generate_batch, _PartialBatchError
from src.promptgen import expand_seed, mutate
from src.rating import run_likert
from src.scoring import compute_win_rates, select_survivors
from src.state import RoundState, RoundStatus, RunState, save_state, load_state
from src.tournament import run_matchups
from src.utils import ensure_env_vars, load_config, setup_logging
from src.validation import create_classification_validation, create_compare_validation

logger = logging.getLogger("promptelo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PromptELO: Evolve image prompts with human feedback")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--resume", type=str, default=None, help="Run ID to resume")
    parser.add_argument("--rounds", type=int, default=None, help="Override number of rounds")
    parser.add_argument("--dry-run", action="store_true", help="Skip Rapidata orders (LLM + image gen only)")
    return parser.parse_args()


def print_leaderboard(state: RunState) -> None:
    """Print final leaderboard to console."""
    print("\n" + "=" * 70)
    print("PROMPTELO LEADERBOARD")
    print("=" * 70)

    # Collect all variants with their best scores
    entries = []
    for vid, variant in state.variants.items():
        likert = state.final_likert.get(vid)
        # Get win rate from last round this variant participated in
        win_rate = None
        for rnd in reversed(state.rounds):
            if vid in rnd.win_rates:
                win_rate = rnd.win_rates[vid]
                break

        entries.append({
            "id": vid,
            "prompt": variant.text,
            "generation": variant.generation,
            "win_rate": win_rate,
            "likert": likert.weighted_score if likert else None,
        })

    # Sort by Likert (if available) then win rate
    entries.sort(key=lambda e: (e["likert"] or 0, e["win_rate"] or 0), reverse=True)

    for rank, entry in enumerate(entries, 1):
        wr = f"{entry['win_rate']:.2f}" if entry['win_rate'] is not None else "N/A"
        lk = f"{entry['likert']:.2f}" if entry['likert'] is not None else "N/A"
        print(f"#{rank:2d} | Gen {entry['generation']} | WR: {wr} | Likert: {lk} | {entry['prompt'][:60]}")

    # Print feedback summary
    if state.free_text:
        print("\n" + "-" * 70)
        print("FREE-TEXT FEEDBACK HIGHLIGHTS")
        print("-" * 70)
        for vid, responses in state.free_text.items():
            variant = state.variants.get(vid)
            if not variant:
                continue
            print(f"\n[{vid}] {variant.text[:60]}...")
            for resp in responses[:3]:
                print(f"  → {resp[:100]}")
            if len(responses) > 3:
                print(f"  ... and {len(responses) - 3} more responses")

    print("\n" + "=" * 70)


def _recover_active_ids(state: RunState) -> list[str]:
    """Recover active variant IDs from state on resume.

    After the last completed round, active_ids = survivors + any mutations
    that were created for the next round but haven't been used yet.
    """
    if not state.rounds:
        return list(state.variants.keys())

    last_round = state.rounds[-1]
    active_ids = list(last_round.survivor_ids)

    # Find mutations created for the next round: variants whose parent is
    # a survivor and that haven't appeared in any round's variant_ids
    all_round_variant_ids = set()
    for r in state.rounds:
        all_round_variant_ids.update(r.variant_ids)

    for vid, v in state.variants.items():
        if vid not in all_round_variant_ids and v.parent_id in last_round.survivor_ids:
            active_ids.append(vid)

    return active_ids


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    ensure_env_vars("XAI_API_KEY")

    if args.rounds is not None:
        config["evolution"]["num_rounds"] = args.rounds

    # Initialize or resume state
    if args.resume:
        run_dir = os.path.join("runs", args.resume)
        state = load_state(run_dir)
        logger.info(f"Resumed run {state.run_id}")
    else:
        run_id = uuid.uuid4().hex[:8]
        state = RunState(
            run_id=run_id,
            config=config,
            concept=config["seed"]["concept"],
        )
        run_dir = os.path.join("runs", run_id)
        save_state(state, run_dir)

    log = setup_logging(state.run_id, run_dir)
    log.info(f"PromptELO run {state.run_id} — concept: {state.concept}")
    log.info(f"Config: {config['evolution']['num_rounds']} rounds, top-{config['evolution']['top_k']}")

    if not args.dry_run:
        rapi = RapidataClient()
    else:
        rapi = None

    # Step 1: Seed generation
    if not state.variants:
        log.info("Generating seed prompts...")
        variants = expand_seed(state.concept, config)
        state.variants = {v.id: v for v in variants}
        save_state(state, run_dir)
        log.info(f"Created {len(variants)} seed variants")

    num_rounds = config["evolution"]["num_rounds"]
    top_k = config["evolution"]["top_k"]

    # Recover active IDs (handles both fresh start and resume)
    active_ids = _recover_active_ids(state)

    # Step 2: Main evolution loop
    for round_num in range(len(state.rounds), num_rounds):
        log.info(f"\n{'='*50}")
        log.info(f"ROUND {round_num + 1}/{num_rounds}")
        log.info(f"{'='*50}")

        round_state = RoundState(
            round_num=round_num,
            status=RoundStatus.PENDING,
            variant_ids=list(active_ids),
        )

        # a. Generate images for variants that don't have them yet
        active_variants = [state.variants[vid] for vid in active_ids]
        need_images = [v for v in active_variants if v.id not in state.images]
        if need_images:
            log.info(f"Generating {len(need_images)} new images...")
            try:
                new_images = generate_batch(need_images, run_dir, config, state.images)
            except _PartialBatchError as e:
                # Save partial results before re-raising
                state.images.update({img.variant_id: img for img in e.partial_results})
                save_state(state, run_dir)
                log.error(f"Image generation failed after {len(e.partial_results)} images. State saved.")
                raise e.original_error from e
            state.images.update({img.variant_id: img for img in new_images})
            round_state.status = RoundStatus.IMAGES_GENERATED
            save_state(state, run_dir)
        else:
            log.info("All images already generated")
            round_state.status = RoundStatus.IMAGES_GENERATED

        # b. Create validation set (round 1 only)
        if state.compare_validation_id is None and not args.dry_run:
            log.info("Creating compare validation set...")
            state.compare_validation_id = create_compare_validation(
                rapi, state.concept, run_dir, config
            )
            save_state(state, run_dir)

        # c. Run tournament
        if not args.dry_run:
            active_images = [state.images[vid] for vid in active_ids]
            match_results = run_matchups(
                active_images, state.concept, state.compare_validation_id,
                round_num, config, rapi,
            )
            round_state.match_results = match_results
            round_state.status = RoundStatus.TOURNAMENT_COMPLETE
            save_state(state, run_dir)
        else:
            log.info("[DRY RUN] Skipping tournament")
            match_results = []

        # d. Score and select survivors
        if match_results:
            win_rates = compute_win_rates(match_results, active_ids)
            survivor_ids = select_survivors(win_rates, top_k)
        else:
            # Dry run: pick first top_k as "survivors"
            win_rates = {vid: 0.0 for vid in active_ids}
            survivor_ids = active_ids[:top_k]

        round_state.win_rates = win_rates
        round_state.survivor_ids = survivor_ids
        round_state.status = RoundStatus.SCORED

        log.info(f"Survivors: {survivor_ids}")
        for sid in survivor_ids:
            wr = win_rates.get(sid, 0)
            log.info(f"  {sid} (WR: {wr:.2f}): {state.variants[sid].text[:60]}")

        # Append round BEFORE mutations so state is consistent if we crash during mutation
        state.rounds.append(round_state)
        save_state(state, run_dir)
        log.info(f"Round {round_num + 1} complete")

        # e. Mutate (except final round)
        if round_num < num_rounds - 1:
            log.info("Mutating survivors...")
            survivors = [state.variants[sid] for sid in survivor_ids]
            mutations = mutate(
                survivors,
                config["evolution"]["mutations_per_survivor"],
                state.concept,
                win_rates,
                config,
            )
            state.variants.update({m.id: m for m in mutations})
            save_state(state, run_dir)
            log.info(f"Created {len(mutations)} mutations")

            # Next round: survivors + mutations
            active_ids = list(survivor_ids) + [m.id for m in mutations]
        else:
            active_ids = list(survivor_ids)

    # Step 3: Final Likert rating
    final_survivor_ids = state.rounds[-1].survivor_ids if state.rounds else list(state.variants.keys())[:top_k]

    if not state.final_likert and not args.dry_run:
        log.info("\nRunning final Likert rating...")
        if state.classify_validation_id is None:
            log.info("Creating classification validation set...")
            state.classify_validation_id = create_classification_validation(
                rapi, state.concept, run_dir, config
            )
            save_state(state, run_dir)

        finalist_images = [state.images[sid] for sid in final_survivor_ids]
        state.final_likert = run_likert(
            finalist_images, state.concept, state.classify_validation_id, config, rapi
        )
        save_state(state, run_dir)
    elif args.dry_run:
        log.info("[DRY RUN] Skipping Likert rating")

    # Step 4: Free-text feedback
    if not state.free_text and not args.dry_run:
        log.info("\nCollecting free-text feedback...")

        # Sort finalists by Likert score, take top N
        top_n = config["feedback"]["top_n"]
        if state.final_likert:
            sorted_finalists = sorted(
                final_survivor_ids,
                key=lambda vid: state.final_likert[vid].weighted_score if vid in state.final_likert else 0,
                reverse=True,
            )
        else:
            sorted_finalists = final_survivor_ids
        top_ids = sorted_finalists[:top_n]
        top_images = [state.images[vid] for vid in top_ids]

        state.free_text = run_free_text(top_images, state.concept, config, rapi)
        save_state(state, run_dir)
    elif args.dry_run:
        log.info("[DRY RUN] Skipping free-text feedback")

    # Step 5: Print results
    print_leaderboard(state)
    log.info(f"\nRun data saved to: {run_dir}/")
    print(f"\nRun `streamlit run dashboard/app.py -- --run-id {state.run_id}` to explore results")


if __name__ == "__main__":
    main()
