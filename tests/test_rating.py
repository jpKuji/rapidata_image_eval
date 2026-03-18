"""Tests for Likert rating result parsing."""

from src.rating import _parse_likert_results
from src.state import ImageResult


SCALE = ["1: Poor", "2: Below average", "3: Average", "4: Good", "5: Excellent"]


def _make_finalist(variant_id: str) -> ImageResult:
    return ImageResult(variant_id=variant_id, local_path=f"/tmp/{variant_id}.jpg")


class TestParseLikertResults:
    """Tests for classification result parsing into LikertResult objects."""

    def test_basic_distribution(self):
        """Parse a standard distribution from summedUserScoresRatios."""
        results = {
            "results": [
                {
                    "summedUserScoresRatios": {
                        "1: Poor": 0.0,
                        "2: Below average": 0.1,
                        "3: Average": 0.2,
                        "4: Good": 0.4,
                        "5: Excellent": 0.3,
                    }
                }
            ]
        }
        finalists = [_make_finalist("v1")]
        parsed = _parse_likert_results(results, finalists, SCALE)

        assert "v1" in parsed
        lr = parsed["v1"]
        assert lr.variant_id == "v1"
        # weighted: 1*0 + 2*0.1 + 3*0.2 + 4*0.4 + 5*0.3 = 0 + 0.2 + 0.6 + 1.6 + 1.5 = 3.9
        assert abs(lr.weighted_score - 3.9) < 1e-6
        assert lr.distribution["4: Good"] == 0.4

    def test_perfect_score(self):
        """All votes on 5: Excellent gives weighted score of 5.0."""
        results = {
            "results": [
                {
                    "summedUserScoresRatios": {
                        "1: Poor": 0.0,
                        "2: Below average": 0.0,
                        "3: Average": 0.0,
                        "4: Good": 0.0,
                        "5: Excellent": 1.0,
                    }
                }
            ]
        }
        parsed = _parse_likert_results(results, [_make_finalist("v1")], SCALE)
        assert abs(parsed["v1"].weighted_score - 5.0) < 1e-6

    def test_worst_score(self):
        """All votes on 1: Poor gives weighted score of 1.0."""
        results = {
            "results": [
                {
                    "summedUserScoresRatios": {
                        "1: Poor": 1.0,
                        "2: Below average": 0.0,
                        "3: Average": 0.0,
                        "4: Good": 0.0,
                        "5: Excellent": 0.0,
                    }
                }
            ]
        }
        parsed = _parse_likert_results(results, [_make_finalist("v1")], SCALE)
        assert abs(parsed["v1"].weighted_score - 1.0) < 1e-6

    def test_multiple_finalists(self):
        """Parse results for multiple finalists."""
        results = {
            "results": [
                {"summedUserScoresRatios": {"1: Poor": 0.0, "2: Below average": 0.0, "3: Average": 0.0, "4: Good": 0.5, "5: Excellent": 0.5}},
                {"summedUserScoresRatios": {"1: Poor": 0.5, "2: Below average": 0.5, "3: Average": 0.0, "4: Good": 0.0, "5: Excellent": 0.0}},
            ]
        }
        finalists = [_make_finalist("good"), _make_finalist("bad")]
        parsed = _parse_likert_results(results, finalists, SCALE)

        assert parsed["good"].weighted_score > parsed["bad"].weighted_score
        # good: 4*0.5 + 5*0.5 = 4.5
        assert abs(parsed["good"].weighted_score - 4.5) < 1e-6
        # bad: 1*0.5 + 2*0.5 = 1.5
        assert abs(parsed["bad"].weighted_score - 1.5) < 1e-6

    def test_missing_results(self):
        """Fewer results than finalists — missing ones are skipped."""
        results = {"results": []}
        parsed = _parse_likert_results(results, [_make_finalist("v1")], SCALE)
        assert parsed == {}

    def test_missing_options_treated_as_zero(self):
        """If a scale option is missing from scores, its ratio is 0."""
        results = {
            "results": [
                {
                    "summedUserScoresRatios": {
                        "3: Average": 1.0,
                        # All other options missing
                    }
                }
            ]
        }
        parsed = _parse_likert_results(results, [_make_finalist("v1")], SCALE)
        assert abs(parsed["v1"].weighted_score - 3.0) < 1e-6

    def test_raw_result_preserved(self):
        """The raw result dict is preserved."""
        row = {"summedUserScoresRatios": {"1: Poor": 1.0, "2: Below average": 0.0, "3: Average": 0.0, "4: Good": 0.0, "5: Excellent": 0.0}, "extra": "data"}
        results = {"results": [row]}
        parsed = _parse_likert_results(results, [_make_finalist("v1")], SCALE)
        assert parsed["v1"].raw_result == row

    def test_private_metadata_maps_result_to_creative(self):
        results = {
            "results": [
                {
                    "privateMetadata": {"creative_id": "v2"},
                    "summedUserScoresRatios": {"5: Excellent": 1.0},
                },
                {
                    "privateMetadata": {"creative_id": "v1"},
                    "summedUserScoresRatios": {"1: Poor": 1.0},
                },
            ]
        }
        finalists = [_make_finalist("v1"), _make_finalist("v2")]
        parsed = _parse_likert_results(results, finalists, SCALE)
        assert parsed["v2"].weighted_score == 5.0
        assert parsed["v1"].weighted_score == 1.0
