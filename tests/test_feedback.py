"""Tests for free-text feedback result parsing."""

from src.feedback import _parse_free_text_results
from src.state import ImageResult


def _make_image(variant_id: str) -> ImageResult:
    return ImageResult(variant_id=variant_id, local_path=f"/tmp/{variant_id}.jpg")


class TestParseFreeTextResults:
    """Tests for free-text result parsing."""

    def test_aggregated_results_format(self):
        """Parse from aggregatedResults (primary format from Rapidata)."""
        results = {
            "results": [
                {
                    "aggregatedResults": [
                        "Great colors!",
                        "Love the mood",
                        "Nice composition",
                    ]
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert len(parsed["v1"]) == 3
        assert "Great colors!" in parsed["v1"]

    def test_detailed_results_answertext_fallback(self):
        """Parse from detailedResults with answerText key."""
        results = {
            "results": [
                {
                    "detailedResults": [
                        {"answerText": "Great colors!", "userDetails": {}},
                        {"answerText": "Love the mood", "userDetails": {}},
                    ]
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert len(parsed["v1"]) == 2
        assert "Great colors!" in parsed["v1"]

    def test_detailed_results_response_key(self):
        """Parse from detailedResults with legacy 'response' key."""
        results = {
            "results": [
                {
                    "detailedResults": [
                        {"response": "Feedback text"},
                    ]
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert parsed["v1"] == ["Feedback text"]

    def test_aggregated_takes_priority(self):
        """aggregatedResults is preferred over detailedResults."""
        results = {
            "results": [
                {
                    "aggregatedResults": ["from aggregated"],
                    "detailedResults": [{"answerText": "from detailed"}],
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert parsed["v1"] == ["from aggregated"]

    def test_empty_strings_filtered(self):
        """Empty and whitespace-only strings are filtered out."""
        results = {
            "results": [
                {
                    "aggregatedResults": [
                        "Real feedback",
                        "",
                        "   ",
                        "More feedback",
                    ]
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert len(parsed["v1"]) == 2

    def test_multiple_images(self):
        """Parse feedback for multiple images."""
        results = {
            "results": [
                {"aggregatedResults": ["Good image A"]},
                {"aggregatedResults": ["Good image B"]},
            ]
        }
        images = [_make_image("a"), _make_image("b")]
        parsed = _parse_free_text_results(results, images)
        assert parsed["a"] == ["Good image A"]
        assert parsed["b"] == ["Good image B"]

    def test_missing_results_produces_empty_list(self):
        """If there are fewer results than images, missing ones get empty list."""
        results = {"results": []}
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert parsed["v1"] == []

    def test_no_results_key(self):
        """Missing 'results' key produces empty lists."""
        parsed = _parse_free_text_results({}, [_make_image("v1")])
        assert parsed["v1"] == []

    def test_non_string_in_aggregated_filtered(self):
        """Non-string entries in aggregatedResults are filtered out."""
        results = {
            "results": [
                {
                    "aggregatedResults": ["valid text", 42, None, "also valid"]
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert parsed["v1"] == ["valid text", "also valid"]

    def test_empty_detailed_falls_through(self):
        """Empty aggregatedResults falls through to detailedResults."""
        results = {
            "results": [
                {
                    "aggregatedResults": [],
                    "detailedResults": [{"answerText": "from detailed"}],
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert parsed["v1"] == ["from detailed"]

    def test_private_metadata_maps_feedback_to_creative(self):
        results = {
            "results": [
                {
                    "privateMetadata": {"creative_id": "v2"},
                    "aggregatedResults": ["feedback for v2"],
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1"), _make_image("v2")])
        assert parsed["v2"] == ["feedback for v2"]
