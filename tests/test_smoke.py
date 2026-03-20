"""Smoke tests — verify the system hangs together without external APIs."""

import json
import os
import subprocess
import sys
import tempfile

import pytest


# --- Import smoke tests ---


class TestImports:
    """Verify all modules import without error."""

    def test_import_state(self):
        from src.state import (
            RunLifecycleStatus,
            RunState,
            RoundState,
            PromptVariant,
            ImageResult,
            MatchResult,
            LikertResult,
            RoundStatus,
        )

    def test_import_scoring(self):
        from src.scoring import compute_win_rates, select_survivors

    def test_import_utils(self):
        from src.utils import load_config, ensure_env_vars, setup_logging, download_image

    def test_import_promptgen(self):
        from src.promptgen import expand_seed, mutate, _parse_json_array

    def test_import_imagegen(self):
        from src.imagegen import generate_batch, _PartialBatchError

    def test_import_tournament(self):
        from src.tournament import run_matchups, _parse_compare_results, _extract_pair_scores

    def test_import_rating(self):
        from src.rating import run_likert, _parse_likert_results

    def test_import_feedback(self):
        from src.feedback import run_free_text, _parse_free_text_results

    def test_import_ingest(self):
        from src.ingest import infer_creative_type, resolve_source_url, is_video_reference

    def test_import_main(self):
        from src.main import main, _recover_active_ids, print_leaderboard

    def test_import_worker(self):
        from src.worker import main, pick_next_run

    def test_import_dashboard_helpers(self):
        from dashboard.view_model import estimate_workload, extract_feedback_themes


# --- Config smoke tests ---


class TestConfigSmoke:
    """Verify config is valid and complete."""

    def test_config_loads(self):
        from src.utils import load_config
        config = load_config("config.yaml")
        assert config is not None

    def test_config_has_all_sections(self):
        from src.utils import load_config
        config = load_config("config.yaml")
        required = ["project", "inputs", "seed", "evolution", "tournament", "final_rating", "feedback", "image_generation", "llm"]
        for section in required:
            assert section in config, f"Missing config section: {section}"

    def test_evolution_params_consistent(self):
        """top_k <= num_initial_variants (can't select more survivors than variants)."""
        from src.utils import load_config
        config = load_config("config.yaml")
        assert config["evolution"]["top_k"] <= config["seed"]["num_initial_variants"]

    def test_likert_scale_is_ordered(self):
        """Likert scale options start with 1-5."""
        from src.utils import load_config
        config = load_config("config.yaml")
        scale = config["final_rating"]["scale"]
        for i, option in enumerate(scale, 1):
            assert option.startswith(str(i)), f"Scale option {option} should start with {i}"

    def test_feedback_min_chars_positive(self):
        from src.utils import load_config
        config = load_config("config.yaml")
        assert config["feedback"]["min_characters"] > 0


# --- CLI smoke tests ---


class TestCLISmoke:
    """Verify CLI entrypoint works."""

    def test_help_flag(self):
        """--help exits 0 and prints usage."""
        result = subprocess.run(
            [sys.executable, "-m", "src.main", "--help"],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0
        assert "PromptELO" in result.stdout
        assert "--dry-run" in result.stdout
        assert "--resume" in result.stdout


# --- End-to-end simulation (no external APIs) ---


class TestEndToEndSimulation:
    """Simulate a full run with mocked external services."""

    def _build_config(self) -> dict:
        """Config for a minimal 1-round, 4-variant run."""
        return {
            "project": {
                "review_mode": "generate",
                "creative_type": "image",
                "evaluation_goal": "scroll_stop",
                "audience": {
                    "language_filter": ["en"],
                    "country_filter": [],
                    "user_score_min": None,
                    "user_score_max": None,
                },
                "rapidata": {
                    "preview_orders": False,
                    "open_results_in_browser": False,
                    "use_validation_selection": True,
                },
            },
            "inputs": {"uploaded_creatives": [], "source_urls": []},
            "seed": {"concept": "test image", "num_initial_variants": 4},
            "evolution": {"num_rounds": 1, "top_k": 2, "mutations_per_survivor": 1, "mutation_temperature": 0.9},
            "tournament": {"responses_per_matchup": 5, "instruction": "Which is better?"},
            "final_rating": {
                "responses_per_image": 5,
                "instruction": "Rate this image",
                "scale": ["1: Poor", "2: Below average", "3: Average", "4: Good", "5: Excellent"],
                "language_filter": ["en"],
            },
            "feedback": {
                "top_n": 2,
                "responses_per_image": 5,
                "instruction": "Describe this image",
                "min_characters": 10,
                "language_filter": ["en"],
            },
            "image_generation": {"model": "test-model", "base_url": "http://fake"},
            "llm": {"provider": "anthropic", "model": "test-model"},
        }

    def test_state_lifecycle(self):
        """Create state, add variants, add round, save, load — full lifecycle."""
        from src.state import (
            RunState, RoundState, RoundStatus, PromptVariant,
            ImageResult, MatchResult, LikertResult, save_state, load_state,
        )
        from src.scoring import compute_win_rates, select_survivors

        config = self._build_config()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create initial state
            state = RunState(run_id="sim1", config=config, concept="test image")
            save_state(state, tmpdir)

            # Add seed variants
            variants = [PromptVariant.create(f"prompt {i}") for i in range(4)]
            state.variants = {v.id: v for v in variants}
            save_state(state, tmpdir)

            # Add images
            for v in variants:
                state.images[v.id] = ImageResult(
                    variant_id=v.id,
                    local_path=os.path.join(tmpdir, f"{v.id}.jpg"),
                )
            save_state(state, tmpdir)

            # Simulate round 1 matchups (4 variants = 6 pairs)
            from itertools import combinations
            vids = [v.id for v in variants]
            match_results = []
            for va, vb in combinations(vids, 2):
                # Simulate: first variant always wins 60-40
                match_results.append(MatchResult(
                    winner_id=va, loser_id=vb, win_margin=0.6,
                ))

            win_rates = compute_win_rates(match_results, vids)
            survivor_ids = select_survivors(win_rates, config["evolution"]["top_k"])

            round_state = RoundState(
                round_num=0,
                status=RoundStatus.SCORED,
                variant_ids=vids,
                match_results=match_results,
                win_rates=win_rates,
                survivor_ids=survivor_ids,
            )
            state.rounds.append(round_state)
            save_state(state, tmpdir)

            # Add Likert results for survivors
            for sid in survivor_ids:
                state.final_likert[sid] = LikertResult(
                    variant_id=sid,
                    weighted_score=4.0,
                    distribution={"4: Good": 0.5, "5: Excellent": 0.5},
                )

            # Add free text
            for sid in survivor_ids:
                state.free_text[sid] = ["Great image!", "Love it"]

            save_state(state, tmpdir)

            # Reload and verify everything
            loaded = load_state(tmpdir)
            assert loaded.run_id == "sim1"
            assert len(loaded.variants) == 4
            assert len(loaded.images) == 4
            assert len(loaded.rounds) == 1
            assert len(loaded.rounds[0].match_results) == 6
            assert len(loaded.final_likert) == 2
            assert len(loaded.free_text) == 2

            # Verify scoring logic
            assert len(survivor_ids) == 2
            # First variant wins all 3 matches, so it should have highest rate
            assert survivor_ids[0] == vids[0]

    def test_recover_active_ids_after_simulated_crash(self):
        """Simulate crash after round + mutation, verify recovery."""
        from src.main import _recover_active_ids
        from src.state import RunState, RoundState, RoundStatus, PromptVariant

        state = RunState(
            run_id="crash_sim", config=self._build_config(), concept="test",
            variants={
                "s1": PromptVariant(id="s1", text="seed 1", generation=0),
                "s2": PromptVariant(id="s2", text="seed 2", generation=0),
                "s3": PromptVariant(id="s3", text="seed 3", generation=0),
                "s4": PromptVariant(id="s4", text="seed 4", generation=0),
                # Mutations created after round 0 (crash happened before round 1)
                "m1": PromptVariant(id="m1", text="mutant 1", parent_id="s1", generation=1),
                "m2": PromptVariant(id="m2", text="mutant 2", parent_id="s2", generation=1),
            },
            rounds=[
                RoundState(
                    round_num=0,
                    status=RoundStatus.SCORED,
                    variant_ids=["s1", "s2", "s3", "s4"],
                    survivor_ids=["s1", "s2"],
                )
            ],
        )

        active = _recover_active_ids(state)
        assert set(active) == {"s1", "s2", "m1", "m2"}

    def test_leaderboard_with_simulated_data(self, capsys):
        """Print leaderboard with simulated data — no crash."""
        from src.main import print_leaderboard
        from src.state import RunState, RoundState, RoundStatus, PromptVariant, LikertResult

        state = RunState(
            run_id="lb_sim", config={}, concept="test",
            variants={
                "v1": PromptVariant(id="v1", text="best prompt", generation=1),
                "v2": PromptVariant(id="v2", text="worst prompt", generation=0),
            },
            rounds=[
                RoundState(
                    round_num=0,
                    status=RoundStatus.SCORED,
                    variant_ids=["v1", "v2"],
                    win_rates={"v1": 0.9, "v2": 0.1},
                    survivor_ids=["v1"],
                ),
            ],
            final_likert={
                "v1": LikertResult(variant_id="v1", weighted_score=4.8),
            },
            free_text={"v1": ["Amazing!", "Beautiful"]},
        )

        print_leaderboard(state)
        out = capsys.readouterr().out
        assert "best prompt" in out
        assert "4.80" in out
        assert "Amazing!" in out


# --- Round-robin pair count verification ---


class TestRoundRobinMath:
    """Verify the combinatorial math used in tournament pairing."""

    def test_six_variants_fifteen_pairs(self):
        """6 choose 2 = 15 pairs (the number used in each full round)."""
        from itertools import combinations
        pairs = list(combinations(range(6), 2))
        assert len(pairs) == 15

    def test_three_variants_three_pairs(self):
        from itertools import combinations
        pairs = list(combinations(range(3), 2))
        assert len(pairs) == 3

    def test_two_variants_one_pair(self):
        from itertools import combinations
        pairs = list(combinations(range(2), 2))
        assert len(pairs) == 1
