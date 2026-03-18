"""Tests for main module logic."""

import tempfile

from src.main import _needs_xai, _recover_active_ids, print_leaderboard
from src.state import (
    ImageResult,
    LikertResult,
    MatchResult,
    PromptVariant,
    RoundState,
    RoundStatus,
    RunState,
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
        # Should not crash
        captured = capsys.readouterr()
        assert "LEADERBOARD" in captured.out
