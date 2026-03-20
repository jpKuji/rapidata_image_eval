"""Tests for state serialization/deserialization."""

import json
import os
import tempfile

import pytest

from src.state import (
    CreativeRecord,
    ImageResult,
    LikertResult,
    MatchResult,
    OrderRecord,
    PromptVariant,
    RoundState,
    RunLifecycleStatus,
    RoundStatus,
    RunState,
    load_state,
    save_state,
)


# --- PromptVariant ---


def test_prompt_variant_create():
    """Test PromptVariant factory method generates unique IDs."""
    v = PromptVariant.create("test prompt", parent_id="abc", generation=2)
    assert len(v.id) == 8
    assert v.text == "test prompt"
    assert v.parent_id == "abc"
    assert v.generation == 2


def test_prompt_variant_create_unique_ids():
    """Two creates produce different IDs."""
    v1 = PromptVariant.create("same text")
    v2 = PromptVariant.create("same text")
    assert v1.id != v2.id


def test_prompt_variant_create_defaults():
    """Default parent_id is None, generation is 0."""
    v = PromptVariant.create("hello")
    assert v.parent_id is None
    assert v.generation == 0


# --- RoundStatus enum ---


def test_round_status_values():
    """All expected status values exist."""
    assert RoundStatus.PENDING.value == "pending"
    assert RoundStatus.IMAGES_GENERATED.value == "images_generated"
    assert RoundStatus.TOURNAMENT_COMPLETE.value == "tournament_complete"
    assert RoundStatus.SCORED.value == "scored"


def test_round_status_from_string():
    """RoundStatus can be constructed from its string value."""
    assert RoundStatus("pending") == RoundStatus.PENDING
    assert RoundStatus("scored") == RoundStatus.SCORED


def test_round_status_is_str():
    """RoundStatus inherits from str, so equality with strings works."""
    assert RoundStatus.PENDING == "pending"
    assert RoundStatus.SCORED == "scored"


# --- Full state round-trip ---


def test_save_and_load_state():
    """Test round-trip serialization of a full RunState."""
    with tempfile.TemporaryDirectory() as tmpdir:
        variant = PromptVariant(id="v1", text="a prompt", generation=0)
        image = ImageResult(variant_id="v1", local_path="/tmp/v1.jpg")
        match = MatchResult(winner_id="v1", loser_id="v2", win_margin=0.7, raw_result={"test": True})
        likert = LikertResult(
            variant_id="v1", weighted_score=4.2,
            distribution={"5: Excellent": 0.4, "4: Good": 0.6},
        )
        round_state = RoundState(
            round_num=0,
            status=RoundStatus.SCORED,
            variant_ids=["v1", "v2"],
            match_results=[match],
            win_rates={"v1": 0.7, "v2": 0.3},
            survivor_ids=["v1"],
            compare_order=OrderRecord(
                stage="tournament_round_1",
                order_type="compare",
                order_id="order_123",
                status="completed",
                creative_ids=["v1", "v2"],
            ),
        )

        state = RunState(
            run_id="test123",
            config={"seed": {"concept": "test"}},
            concept="test concept",
            lifecycle_status=RunLifecycleStatus.RUNNING,
            current_stage="Collecting comparisons",
            requested_at="2026-03-20T10:00:00+00:00",
            started_at="2026-03-20T10:01:00+00:00",
            rounds=[round_state],
            creatives={
                "v1": CreativeRecord(
                    id="v1",
                    source="generated",
                    creative_type="image",
                    title="a prompt",
                    prompt_text="a prompt",
                    asset_path="/tmp/v1.jpg",
                )
            },
            variants={"v1": variant},
            images={"v1": image},
            final_likert={"v1": likert},
            free_text={"v1": ["great image", "love it"]},
            compare_validation_id="val_123",
            likert_order=OrderRecord(stage="final_rating", order_type="classification", order_id="rate_1"),
            feedback_order=OrderRecord(stage="feedback", order_type="free_text", order_id="fb_1"),
        )

        save_state(state, tmpdir)

        assert os.path.exists(os.path.join(tmpdir, "state.json"))

        loaded = load_state(tmpdir)
        assert loaded.run_id == "test123"
        assert loaded.concept == "test concept"
        assert loaded.lifecycle_status == RunLifecycleStatus.RUNNING
        assert loaded.current_stage == "Collecting comparisons"
        assert loaded.compare_validation_id == "val_123"
        assert loaded.creatives["v1"].asset_path == "/tmp/v1.jpg"
        assert loaded.likert_order.order_id == "rate_1"
        assert loaded.feedback_order.order_id == "fb_1"

        assert loaded.variants["v1"].text == "a prompt"
        assert loaded.images["v1"].local_path == "/tmp/v1.jpg"
        assert loaded.final_likert["v1"].weighted_score == 4.2
        assert loaded.free_text["v1"] == ["great image", "love it"]

        rnd = loaded.rounds[0]
        assert rnd.round_num == 0
        assert rnd.status == RoundStatus.SCORED
        assert len(rnd.match_results) == 1
        assert rnd.match_results[0].winner_id == "v1"
        assert rnd.match_results[0].win_margin == 0.7
        assert rnd.survivor_ids == ["v1"]
        assert rnd.compare_order.order_id == "order_123"


def test_empty_state_roundtrip():
    """Test saving/loading a minimal empty state."""
    with tempfile.TemporaryDirectory() as tmpdir:
        state = RunState(run_id="empty", config={}, concept="test")
        save_state(state, tmpdir)
        loaded = load_state(tmpdir)
        assert loaded.run_id == "empty"
        assert loaded.variants == {}
        assert loaded.rounds == []
        assert loaded.images == {}
        assert loaded.creatives == {}
        assert loaded.final_likert == {}
        assert loaded.free_text == {}
        assert loaded.compare_validation_id is None
        assert loaded.classify_validation_id is None
        assert loaded.likert_order is None
        assert loaded.feedback_order is None


def test_legacy_state_derives_completed_dry_run_status(tmp_path):
    legacy = {
        "run_id": "legacy",
        "config": {"evolution": {"num_rounds": 1}},
        "concept": "legacy run",
        "rounds": [
            {
                "round_num": 0,
                "status": "scored",
                "variant_ids": ["v1"],
                "match_results": [],
                "win_rates": {"v1": 0.0},
                "survivor_ids": ["v1"],
            }
        ],
        "variants": {
            "v1": {"id": "v1", "text": "prompt", "parent_id": None, "generation": 0}
        },
        "images": {
            "v1": {"variant_id": "v1", "local_path": "/tmp/v1.jpg"}
        },
        "final_likert": {},
        "free_text": {},
    }
    path = tmp_path / "state.json"
    path.write_text(json.dumps(legacy))

    loaded = load_state(str(tmp_path))
    assert loaded.lifecycle_status == RunLifecycleStatus.COMPLETED_DRY_RUN


def test_status_enum_survives_roundtrip():
    """RoundStatus enum is preserved through save/load (not downgraded to plain str)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        state = RunState(
            run_id="enumtest",
            config={},
            concept="test",
            rounds=[
                RoundState(round_num=0, status=RoundStatus.PENDING),
                RoundState(round_num=1, status=RoundStatus.IMAGES_GENERATED),
                RoundState(round_num=2, status=RoundStatus.TOURNAMENT_COMPLETE),
                RoundState(round_num=3, status=RoundStatus.SCORED),
            ],
        )
        save_state(state, tmpdir)
        loaded = load_state(tmpdir)

        assert loaded.rounds[0].status == RoundStatus.PENDING
        assert loaded.rounds[1].status == RoundStatus.IMAGES_GENERATED
        assert loaded.rounds[2].status == RoundStatus.TOURNAMENT_COMPLETE
        assert loaded.rounds[3].status == RoundStatus.SCORED
        # Verify they're actual RoundStatus instances, not plain strings
        assert isinstance(loaded.rounds[0].status, RoundStatus)


def test_multiple_rounds_with_match_results():
    """Multiple rounds each with their own match results survive serialization."""
    with tempfile.TemporaryDirectory() as tmpdir:
        rounds = []
        for i in range(3):
            matches = [
                MatchResult(winner_id=f"w{i}", loser_id=f"l{i}", win_margin=0.5 + i * 0.1)
            ]
            rounds.append(RoundState(
                round_num=i,
                status=RoundStatus.SCORED,
                variant_ids=[f"w{i}", f"l{i}"],
                match_results=matches,
                win_rates={f"w{i}": 0.5 + i * 0.1, f"l{i}": 0.5 - i * 0.1},
                survivor_ids=[f"w{i}"],
            ))

        state = RunState(run_id="multi", config={}, concept="c", rounds=rounds)
        save_state(state, tmpdir)
        loaded = load_state(tmpdir)

        assert len(loaded.rounds) == 3
        for i, rnd in enumerate(loaded.rounds):
            assert rnd.round_num == i
            assert len(rnd.match_results) == 1
            assert rnd.match_results[0].winner_id == f"w{i}"
            assert abs(rnd.match_results[0].win_margin - (0.5 + i * 0.1)) < 1e-6


def test_state_json_is_valid():
    """The saved JSON is valid and human-readable."""
    with tempfile.TemporaryDirectory() as tmpdir:
        state = RunState(
            run_id="jsoncheck",
            config={"key": "value"},
            concept="test",
            variants={"v1": PromptVariant(id="v1", text="hello", generation=0)},
        )
        save_state(state, tmpdir)

        path = os.path.join(tmpdir, "state.json")
        with open(path) as f:
            data = json.load(f)

        assert data["run_id"] == "jsoncheck"
        assert data["variants"]["v1"]["text"] == "hello"
        # Verify it's indented (human-readable)
        with open(path) as f:
            raw = f.read()
        assert "\n" in raw  # indented JSON has newlines


def test_save_creates_directory():
    """save_state creates the run directory if it doesn't exist."""
    with tempfile.TemporaryDirectory() as tmpdir:
        nested = os.path.join(tmpdir, "deep", "nested", "dir")
        state = RunState(run_id="mkdir", config={}, concept="test")
        save_state(state, nested)
        assert os.path.exists(os.path.join(nested, "state.json"))


def test_load_nonexistent_raises():
    """Loading from a nonexistent directory raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_state("/nonexistent/path/that/does/not/exist")


def test_variant_with_none_parent():
    """Variant with parent_id=None round-trips correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        v = PromptVariant(id="root1", text="seed prompt", parent_id=None, generation=0)
        state = RunState(run_id="nullparent", config={}, concept="c", variants={"root1": v})
        save_state(state, tmpdir)
        loaded = load_state(tmpdir)
        assert loaded.variants["root1"].parent_id is None


def test_legacy_state_hydrates_creatives():
    """Older state files without creatives should still load with creative records."""
    with tempfile.TemporaryDirectory() as tmpdir:
        state = RunState(
            run_id="legacy",
            config={},
            concept="legacy",
            variants={"v1": PromptVariant(id="v1", text="hello", generation=0)},
            images={"v1": ImageResult(variant_id="v1", local_path="/tmp/legacy.jpg")},
        )
        save_state(state, tmpdir)

        path = os.path.join(tmpdir, "state.json")
        with open(path) as f:
            data = json.load(f)
        data.pop("creatives", None)
        with open(path, "w") as f:
            json.dump(data, f)

        loaded = load_state(tmpdir)
        assert loaded.creatives["v1"].prompt_text == "hello"
        assert loaded.creatives["v1"].asset_path == "/tmp/legacy.jpg"
