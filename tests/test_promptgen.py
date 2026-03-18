"""Tests for prompt generation and JSON parsing."""

import pytest

from src.promptgen import _normalize_prompt_list, _parse_json_array


# --- _parse_json_array ---


class TestParseJsonArray:
    """Tests for LLM output parsing."""

    def test_plain_json(self):
        assert _parse_json_array('["a", "b", "c"]') == ["a", "b", "c"]

    def test_json_with_code_fence(self):
        text = '```json\n["prompt one", "prompt two"]\n```'
        assert _parse_json_array(text) == ["prompt one", "prompt two"]

    def test_json_with_plain_code_fence(self):
        text = '```\n["prompt one"]\n```'
        assert _parse_json_array(text) == ["prompt one"]

    def test_json_with_whitespace(self):
        text = '  \n  ["a", "b"]  \n  '
        assert _parse_json_array(text) == ["a", "b"]

    def test_json_with_code_fence_and_whitespace(self):
        text = '\n```json\n  ["a", "b"]\n```\n'
        assert _parse_json_array(text) == ["a", "b"]

    def test_multiline_json(self):
        text = '[\n  "first prompt",\n  "second prompt"\n]'
        assert _parse_json_array(text) == ["first prompt", "second prompt"]

    def test_single_element(self):
        assert _parse_json_array('["only one"]') == ["only one"]

    def test_empty_array(self):
        assert _parse_json_array("[]") == []

    def test_special_characters_in_strings(self):
        text = '["prompt with \\"quotes\\"", "prompt with\\nnewline"]'
        result = _parse_json_array(text)
        assert len(result) == 2
        assert '"quotes"' in result[0]

    def test_rejects_dict(self):
        with pytest.raises(ValueError, match="Expected JSON array"):
            _parse_json_array('{"key": "value"}')

    def test_rejects_string(self):
        with pytest.raises(ValueError, match="Expected JSON array"):
            _parse_json_array('"just a string"')

    def test_rejects_number(self):
        with pytest.raises(ValueError, match="Expected JSON array"):
            _parse_json_array("42")

    def test_rejects_array_of_non_strings(self):
        with pytest.raises(ValueError, match="Expected array of strings"):
            _parse_json_array("[1, 2, 3]")

    def test_rejects_mixed_array(self):
        with pytest.raises(ValueError, match="Expected array of strings"):
            _parse_json_array('["valid", 42]')

    def test_rejects_invalid_json(self):
        with pytest.raises(Exception):  # json.JSONDecodeError
            _parse_json_array("not json at all")

    def test_rejects_array_of_objects(self):
        with pytest.raises(ValueError, match="Expected array of strings"):
            _parse_json_array('[{"prompt": "text"}]')


class TestNormalizePromptList:
    """Tests for prompt count and deduplication safeguards."""

    def test_trims_and_deduplicates(self):
        prompts = _normalize_prompt_list([" a ", "b", "a", ""], 2, "test")
        assert prompts == ["a", "b"]

    def test_wrong_count_raises(self):
        with pytest.raises(ValueError, match="expected exactly 3"):
            _normalize_prompt_list(["a", "b"], 3, "seed")
