"""Tests for main module logic."""

import argparse
import tempfile

import yaml

from src.main import _load_resume_config, _needs_xai, _recover_active_ids, print_leaderboard, run_with_args
from src.state import (
    ImageResult,
    LikertResult,
    MatchResult,
    PromptVariant,
    RoundState,
    RunLifecycleStatus,
    RoundStatus,
    RunState,
    load_state,
    save_state,
)


# --- _recover_active_ids ---


class TestRecoverActiveIds:
    """Tests for active variant ID recovery on resume."""

    def test_no_rounds_returns_all_variants(self):
        """With no completed rounds, all variant IDs are active."""
        state = RunState(
            run_id="test", config={}, concept="c",
            variants={
                "a": PromptVariant(id="a", text="a"),
                "b": PromptVariant(id="b", text="b"),
                "c": PromptVariant(id="c", text="c"),
            },
        )
        active = _recover_active_ids(state)
        assert set(active) == {"a", "b", "c"}

    def test_after_round_returns_survivors(self):
        """After a round, active IDs = last round's survivors."""
        state = RunState(
            run_id="test", config={}, concept="c",
            variants={
                "a": PromptVariant(id="a", text="a"),
                "b": PromptVariant(id="b", text="b"),
                "c": PromptVariant(id="c", text="c"),
            },
            rounds=[
                RoundState(
                    round_num=0,
                    status=RoundStatus.SCORED,
                    variant_ids=["a", "b", "c"],
                    survivor_ids=["a", "b"],
                )
            ],
        )
        active = _recover_active_ids(state)
        assert set(active) == {"a", "b"}

    def test_survivors_plus_orphan_mutations(self):
        """Mutations whose parent is a survivor but not yet in any round are included."""
        state = RunState(
            run_id="test", config={}, concept="c",
            variants={
                "a": PromptVariant(id="a", text="a", generation=0),
                "b": PromptVariant(id="b", text="b", generation=0),
                "c": PromptVariant(id="c", text="c", generation=0),
                # Mutations created after round 0
                "m1": PromptVariant(id="m1", text="m1", parent_id="a", generation=1),
                "m2": PromptVariant(id="m2", text="m2", parent_id="b", generation=1),
            },
            rounds=[
                RoundState(
                    round_num=0,
                    status=RoundStatus.SCORED,
                    variant_ids=["a", "b", "c"],
                    survivor_ids=["a", "b"],
                )
            ],
        )
        active = _recover_active_ids(state)
        assert set(active) == {"a", "b", "m1", "m2"}

    def test_mutations_in_previous_rounds_excluded(self):
        """Mutations already used in a round are not re-added."""
        state = RunState(
            run_id="test", config={}, concept="c",
            variants={
                "a": PromptVariant(id="a", text="a", generation=0),
                "m1": PromptVariant(id="m1", text="m1", parent_id="a", generation=1),
            },
            rounds=[
                RoundState(
                    round_num=0,
                    status=RoundStatus.SCORED,
                    variant_ids=["a", "m1"],
                    survivor_ids=["a"],
                ),
            ],
        )
        active = _recover_active_ids(state)
        # m1 was already in round 0's variant_ids, and is not a survivor
        assert active == ["a"]

    def test_mutation_of_non_survivor_excluded(self):
        """Mutations whose parent is NOT a survivor are excluded."""
        state = RunState(
            run_id="test", config={}, concept="c",
            variants={
                "a": PromptVariant(id="a", text="a", generation=0),
                "b": PromptVariant(id="b", text="b", generation=0),
                # m_b's parent is "b" which did NOT survive
                "m_b": PromptVariant(id="m_b", text="m_b", parent_id="b", generation=1),
            },
            rounds=[
                RoundState(
                    round_num=0,
                    status=RoundStatus.SCORED,
                    variant_ids=["a", "b"],
                    survivor_ids=["a"],  # only "a" survived
                )
            ],
        )
        active = _recover_active_ids(state)
        assert "m_b" not in active
        assert active == ["a"]

    def test_two_rounds_completed(self):
        """After two rounds, recovery uses the last round's survivors."""
        state = RunState(
            run_id="test", config={}, concept="c",
            variants={
                "a": PromptVariant(id="a", text="a", generation=0),
                "b": PromptVariant(id="b", text="b", generation=0),
                "m1": PromptVariant(id="m1", text="m1", parent_id="a", generation=1),
            },
            rounds=[
                RoundState(round_num=0, status=RoundStatus.SCORED,
                           variant_ids=["a", "b"], survivor_ids=["a"]),
                RoundState(round_num=1, status=RoundStatus.SCORED,
                           variant_ids=["a", "m1"], survivor_ids=["m1"]),
            ],
        )
        active = _recover_active_ids(state)
        assert active == ["m1"]


# --- print_leaderboard ---


class TestPrintLeaderboard:
    """Tests for leaderboard printing (verifies no crashes)."""

    def test_empty_state(self, capsys):
        """Printing leaderboard with empty state doesn't crash."""
        state = RunState(run_id="test", config={}, concept="c")
        print_leaderboard(state)
        captured = capsys.readouterr()
        assert "LEADERBOARD" in captured.out


class TestRuntimeRequirements:
    """Tests for simple runtime requirement helpers."""

    def test_upload_mode_never_needs_xai(self):
        config = {"project": {"review_mode": "upload", "creative_type": "image"}, "seed": {"concept": ""}}
        assert _needs_xai(config) is False

    def test_hybrid_video_mode_does_not_need_xai(self):
        config = {"project": {"review_mode": "hybrid", "creative_type": "video"}, "seed": {"concept": "brief"}}
        assert _needs_xai(config) is False

    def test_hybrid_image_mode_needs_xai_only_with_concept(self):
        config_with_concept = {
            "project": {"review_mode": "hybrid", "creative_type": "image"},
            "seed": {"concept": "founder clip"},
        }
        config_without_concept = {
            "project": {"review_mode": "hybrid", "creative_type": "image"},
            "seed": {"concept": ""},
        }
        assert _needs_xai(config_with_concept) is True
        assert _needs_xai(config_without_concept) is False


class TestResumeConfigLoading:
    """Tests for safe config loading on resume."""

    def test_resume_prefers_saved_run_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state = RunState(
                run_id="resume1",
                config={"project": {"review_mode": "upload", "creative_type": "video"}},
                concept="review",
            )
            save_state(state, tmpdir)
            with open(f"{tmpdir}/run_config.yaml", "w") as handle:
                handle.write("project:\n  review_mode: upload\n  creative_type: video\n")

            args = argparse.Namespace(config="config.yaml")
            config = _load_resume_config(args, tmpdir, state)
            assert config["project"]["review_mode"] == "upload"
            assert config["project"]["creative_type"] == "video"

    def test_resume_uses_explicit_config_override(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state = RunState(
                run_id="resume2",
                config={"project": {"review_mode": "upload", "creative_type": "video"}},
                concept="review",
            )
            save_state(state, tmpdir)
            override_path = f"{tmpdir}/override.yaml"
            with open(override_path, "w") as handle:
                handle.write("project:\n  review_mode: generate\n  creative_type: image\nseed:\n  concept: hello\n")

            args = argparse.Namespace(config=override_path)
            config = _load_resume_config(args, tmpdir, state)
            assert config["project"]["review_mode"] == "generate"
            assert config["project"]["creative_type"] == "image"


class TestPrintLeaderboardAdditional:
    """Additional leaderboard printing checks."""

    def test_with_variants_no_rounds(self, capsys):
        """Variants without rounds still print."""
        state = RunState(
            run_id="test", config={}, concept="c",
            variants={"v1": PromptVariant(id="v1", text="test prompt", generation=0)},
        )
        print_leaderboard(state)
        captured = capsys.readouterr()
        assert "test prompt" in captured.out

    def test_full_state(self, capsys):
        """Full state with all data prints without error."""
        state = RunState(
            run_id="test", config={}, concept="c",
            variants={
                "v1": PromptVariant(id="v1", text="winner prompt", generation=1),
                "v2": PromptVariant(id="v2", text="loser prompt", generation=0),
            },
            rounds=[
                RoundState(
                    round_num=0,
                    status=RoundStatus.SCORED,
                    variant_ids=["v1", "v2"],
                    win_rates={"v1": 0.8, "v2": 0.2},
                    survivor_ids=["v1"],
                )
            ],
            final_likert={
                "v1": LikertResult(variant_id="v1", weighted_score=4.5),
            },
            free_text={
                "v1": ["Great image!", "Love it", "Nice colors", "Amazing"],
            },
        )
        print_leaderboard(state)
        captured = capsys.readouterr()
        assert "winner prompt" in captured.out
        assert "4.50" in captured.out
        assert "Great image!" in captured.out
        assert "FEEDBACK" in captured.out

    def test_free_text_with_missing_variant(self, capsys):
        """Free text referencing a nonexistent variant doesn't crash."""
        state = RunState(
            run_id="test", config={}, concept="c",
            variants={},
            free_text={"gone": ["response for deleted variant"]},
        )
        print_leaderboard(state)
        captured = capsys.readouterr()
        assert "LEADERBOARD" in captured.out


class TestRunLifecycle:
    """End-to-end lifecycle checks for the runner."""

    def test_dry_run_finishes_with_completed_dry_run_status(self, monkeypatch, tmp_path):
        asset_path = tmp_path / "creative.jpg"
        asset_path.write_bytes(b"fake-image")

        config = {
            "project": {
                "review_mode": "upload",
                "creative_type": "image",
                "evaluation_goal": "scroll_stop",
                "review_context": "Judge this like a finance ad",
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
            "inputs": {
                "uploaded_creatives": [
                    {
                        "creative_id": "u1",
                        "asset_path": str(asset_path),
                        "title": "creative.jpg",
                        "creative_type": "image",
                    }
                ],
                "source_urls": [],
            },
            "seed": {"concept": "", "num_initial_variants": 1},
            "evolution": {"num_rounds": 1, "top_k": 1, "mutations_per_survivor": 1, "mutation_temperature": 0.9},
            "tournament": {"responses_per_matchup": 5, "instruction": "Which is better?"},
            "final_rating": {
                "responses_per_image": 5,
                "instruction": "Rate this image",
                "scale": ["1: Poor", "2: Below average", "3: Average", "4: Good", "5: Excellent"],
                "language_filter": ["en"],
            },
            "feedback": {
                "top_n": 1,
                "responses_per_image": 5,
                "instruction": "Describe this image",
                "min_characters": 10,
                "language_filter": ["en"],
            },
            "image_generation": {"model": "test-model", "base_url": "http://fake"},
            "llm": {"provider": "anthropic", "model": "test-model"},
        }
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))

        runs_dir = tmp_path / "runs"
        monkeypatch.setenv("PROMPTELO_RUNS_DIR", str(runs_dir))

        args = argparse.Namespace(
            config=str(config_path),
            resume=None,
            run_id="dryrun1",
            rounds=None,
            dry_run=True,
        )

        state = run_with_args(args)
        assert state.lifecycle_status == RunLifecycleStatus.COMPLETED_DRY_RUN

        loaded = load_state(str(runs_dir / "dryrun1"))
        assert loaded.lifecycle_status == RunLifecycleStatus.COMPLETED_DRY_RUN
        assert loaded.current_stage == "Dry run completed"
        assert loaded.finished_at is not None
