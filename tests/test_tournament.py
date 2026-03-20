"""Tests for tournament result parsing."""

from src.state import ImageResult, MatchResult, RoundState
from src.tournament import _extract_pair_scores, _parse_compare_results, run_matchups


def _make_images(*variant_ids: str) -> list[ImageResult]:
    """Helper to create ImageResult objects for testing."""
    return [ImageResult(variant_id=vid, local_path=f"/tmp/images/{vid}.jpg") for vid in variant_ids]


# --- _extract_pair_scores ---


class TestExtractPairScores:
    """Tests for score extraction from various result formats."""

    def test_summed_user_scores_ratios_two_entries(self):
        """Standard format: summedUserScoresRatios with exactly 2 numeric entries."""
        row = {
            "summedUserScoresRatios": {
                "/tmp/images/abc.jpg": 0.7,
                "/tmp/images/def.jpg": 0.3,
            }
        }
        images = _make_images("abc", "def")
        a, b = _extract_pair_scores(row, "abc", "def", images)
        assert a == 0.7
        assert b == 0.3

    def test_scores_with_both_neither(self):
        """Scores with Both/Neither keys — these should be filtered out."""
        row = {
            "summedUserScoresRatios": {
                "image_a.jpg": 0.6,
                "image_b.jpg": 0.35,
                "Both": 0.03,
                "Neither": 0.02,
            }
        }
        images = _make_images("aa", "bb")
        a, b = _extract_pair_scores(row, "aa", "bb", images)
        assert a == 0.6
        assert b == 0.35

    def test_filename_matching_with_variant_id(self):
        """When keys contain variant IDs, match by ID substring."""
        row = {
            "summedUserScoresRatios": {
                "uploads/abc123_v1.jpg": 0.8,
                "uploads/abc123_v2.jpg": 0.2,
                "extra_key": "not_a_number",
            }
        }
        images = _make_images("v1", "v2")
        a, b = _extract_pair_scores(row, "v1", "v2", images)
        assert a == 0.8
        assert b == 0.2

    def test_fallback_to_first_dict_in_row(self):
        """If no summedUserScoresRatios, find first dict with >=2 entries."""
        row = {
            "someOtherMetric": {
                "left.jpg": 0.55,
                "right.jpg": 0.45,
            }
        }
        images = _make_images("left", "right")
        a, b = _extract_pair_scores(row, "left", "right", images)
        assert a == 0.55
        assert b == 0.45

    def test_no_scores_returns_default(self):
        """When no parseable scores exist, returns (0.5, 0.5)."""
        row = {"status": "complete", "id": "123"}
        images = _make_images("a", "b")
        a, b = _extract_pair_scores(row, "a", "b", images)
        assert a == 0.5
        assert b == 0.5

    def test_empty_row(self):
        """Empty row returns default."""
        images = _make_images("a", "b")
        a, b = _extract_pair_scores({}, "a", "b", images)
        assert a == 0.5
        assert b == 0.5


# --- _parse_compare_results ---


class TestParseCompareResults:
    """Tests for full result parsing pipeline."""

    def test_basic_parsing(self):
        """Parse a simple 3-pair result set."""
        images = _make_images("v1", "v2", "v3")
        pair_ids = [("v1", "v2"), ("v1", "v3"), ("v2", "v3")]
        results = {
            "results": [
                {"summedUserScoresRatios": {"a": 0.7, "b": 0.3}},
                {"summedUserScoresRatios": {"a": 0.6, "b": 0.4}},
                {"summedUserScoresRatios": {"a": 0.4, "b": 0.6}},
            ]
        }

        matches = _parse_compare_results(results, pair_ids, images)
        assert len(matches) == 3

        # First pair: v1 wins (0.7 > 0.3)
        assert matches[0].winner_id == "v1"
        assert matches[0].loser_id == "v2"
        assert abs(matches[0].win_margin - 0.7) < 1e-6

        # Third pair: v3 wins (0.6 > 0.4)
        assert matches[2].winner_id == "v3"
        assert matches[2].loser_id == "v2"

    def test_missing_results_skipped(self):
        """If there are fewer results than pairs, missing ones are skipped."""
        images = _make_images("v1", "v2", "v3")
        pair_ids = [("v1", "v2"), ("v1", "v3"), ("v2", "v3")]
        results = {
            "results": [
                {"summedUserScoresRatios": {"a": 0.7, "b": 0.3}},
                # Only 1 result for 3 pairs
            ]
        }

        matches = _parse_compare_results(results, pair_ids, images)
        assert len(matches) == 1

    def test_empty_results(self):
        """Empty results list produces empty match list."""
        images = _make_images("v1", "v2")
        matches = _parse_compare_results({"results": []}, [("v1", "v2")], images)
        assert matches == []

    def test_no_results_key(self):
        """Missing 'results' key produces empty match list."""
        images = _make_images("v1", "v2")
        matches = _parse_compare_results({}, [("v1", "v2")], images)
        assert matches == []

    def test_tie_goes_to_first(self):
        """When scores are equal, first variant (A) is winner."""
        images = _make_images("v1", "v2")
        results = {
            "results": [
                {"summedUserScoresRatios": {"a": 0.5, "b": 0.5}},
            ]
        }
        matches = _parse_compare_results(results, [("v1", "v2")], images)
        assert matches[0].winner_id == "v1"
        assert matches[0].win_margin == 0.5

    def test_raw_result_preserved(self):
        """The raw result dict is preserved in MatchResult."""
        images = _make_images("v1", "v2")
        row = {"summedUserScoresRatios": {"a": 0.7, "b": 0.3}, "extra": "data"}
        results = {"results": [row]}
        matches = _parse_compare_results(results, [("v1", "v2")], images)
        assert matches[0].raw_result == row

    def test_private_metadata_overrides_pair_order(self):
        """privateMetadata is used when present so result mapping is explicit."""
        images = _make_images("v1", "v2")
        results = {
            "results": [
                {
                    "privateMetadata": {"left_id": "v2", "right_id": "v1"},
                    "summedUserScoresRatios": {"left": 0.8, "right": 0.2},
                }
            ]
        }
        matches = _parse_compare_results(results, [("v1", "v2")], images)
        assert matches[0].winner_id == "v2"
        assert matches[0].loser_id == "v1"


def test_run_matchups_skips_compare_order_for_single_creative():
    image = ImageResult(variant_id="v1", local_path="/tmp/v1.mp4")
    round_state = RoundState(round_num=0, variant_ids=["v1"])
    config = {
        "project": {
            "audience": {
                "language_filter": ["en"],
                "country_filter": [],
                "user_score_min": None,
                "user_score_max": None,
            }
        },
        "tournament": {
            "responses_per_matchup": 5,
            "instruction": "Which creative is more likely to stop the scroll?",
        },
    }

    matches = run_matchups(
        image_results=[image],
        concept="review this founder video",
        validation_set_id=None,
        round_num=0,
        config=config,
        rapi=None,
        round_state=round_state,
        run_dir="/tmp",
        save_checkpoint=lambda: None,
    )

    assert matches == []
    assert round_state.compare_order is None
