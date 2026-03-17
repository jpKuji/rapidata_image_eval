"""Tests for free-text feedback result parsing."""

from src.feedback import _parse_free_text_results
from src.state import ImageResult


def _make_image(variant_id: str) -> ImageResult:
    return ImageResult(variant_id=variant_id, local_path=f"/tmp/{variant_id}.jpg")


class TestParseFreeTextResults:
    """Tests for free-text result parsing."""

    def test_detailed_results_format(self):
        """Parse from detailedResults (primary format)."""
        results = {
            "results": [
                {
                    "detailedResults": [
                        {"response": "Great colors!", "userId": "u1"},
                        {"response": "Love the mood", "userId": "u2"},
                        {"response": "Nice composition", "userId": "u3"},
                    ]
                }
            ]
        }
        images = [_make_image("v1")]
        parsed = _parse_free_text_results(results, images)

        assert "v1" in parsed
        assert len(parsed["v1"]) == 3
        assert "Great colors!" in parsed["v1"]

    def test_responses_key_fallback(self):
        """Parse from 'responses' key when detailedResults is absent."""
        results = {
            "results": [
                {
                    "responses": ["Feedback one", "Feedback two"]
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert parsed["v1"] == ["Feedback one", "Feedback two"]

    def test_detailed_results_takes_priority(self):
        """detailedResults is preferred over responses key."""
        results = {
            "results": [
                {
                    "detailedResults": [{"response": "from detailed"}],
                    "responses": ["from responses key"],
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert parsed["v1"] == ["from detailed"]

    def test_empty_responses_filtered(self):
        """Empty response strings are filtered out."""
        results = {
            "results": [
                {
                    "detailedResults": [
                        {"response": "Real feedback"},
                        {"response": ""},
                        {"response": "More feedback"},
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
                {"detailedResults": [{"response": "Good image A"}]},
                {"detailedResults": [{"response": "Good image B"}]},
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

    def test_non_string_responses_filtered(self):
        """Non-string entries in 'responses' are filtered out."""
        results = {
            "results": [
                {
                    "responses": ["valid text", 42, None, "also valid"]
                }
            ]
        }
        parsed = _parse_free_text_results(results, [_make_image("v1")])
        assert parsed["v1"] == ["valid text", "also valid"]
