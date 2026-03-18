"""Tests for image generation module."""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.imagegen import _PartialBatchError, generate_batch
from src.state import ImageResult, PromptVariant


class TestPartialBatchError:
    """Tests for the partial batch error type."""

    def test_stores_partial_results(self):
        results = [ImageResult(variant_id="v1", local_path="/tmp/v1.jpg")]
        original = ValueError("API error")
        err = _PartialBatchError(results, original)
        assert err.partial_results == results
        assert err.original_error is original

    def test_message(self):
        err = _PartialBatchError(
            [ImageResult(variant_id="v1", local_path="/tmp/v1.jpg")],
            RuntimeError("timeout"),
        )
        assert "1 images" in str(err)
        assert "timeout" in str(err)


class TestGenerateBatch:
    """Tests for batch image generation with mocked OpenAI client."""

    @patch("src.imagegen._get_client")
    @patch("src.imagegen.download_image")
    def test_generates_all(self, mock_download, mock_get_client, monkeypatch):
        """Generates images for all variants."""
        monkeypatch.setenv("XAI_API_KEY", "fake")
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.data = [MagicMock(url="http://example.com/img.jpg")]
        mock_client.images.generate.return_value = mock_response
        mock_get_client.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            variants = [
                PromptVariant(id="v1", text="prompt 1"),
                PromptVariant(id="v2", text="prompt 2"),
            ]
            config = {"image_generation": {"model": "test", "base_url": "http://fake"}}

            results = generate_batch(variants, tmpdir, config)

            assert len(results) == 2
            assert results[0].variant_id == "v1"
            assert results[1].variant_id == "v2"
            assert mock_client.images.generate.call_count == 2

    @patch("src.imagegen._get_client")
    @patch("src.imagegen.download_image")
    def test_skips_existing(self, mock_download, mock_get_client, monkeypatch):
        """Skips variants that already have images."""
        monkeypatch.setenv("XAI_API_KEY", "fake")
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.data = [MagicMock(url="http://example.com/img.jpg")]
        mock_client.images.generate.return_value = mock_response
        mock_get_client.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            variants = [
                PromptVariant(id="v1", text="prompt 1"),
                PromptVariant(id="v2", text="prompt 2"),
            ]
            existing = {"v1": ImageResult(variant_id="v1", local_path="/existing/v1.jpg")}
            config = {"image_generation": {"model": "test", "base_url": "http://fake"}}

            results = generate_batch(variants, tmpdir, config, existing)

            assert len(results) == 1
            assert results[0].variant_id == "v2"
            assert mock_client.images.generate.call_count == 1

    @patch("src.imagegen._get_client")
    @patch("src.imagegen.download_image")
    def test_partial_failure_with_prior_success(self, mock_download, mock_get_client, monkeypatch):
        """After one success, failure raises _PartialBatchError with partial results."""
        monkeypatch.setenv("XAI_API_KEY", "fake")
        mock_client = MagicMock()
        good_response = MagicMock()
        good_response.data = [MagicMock(url="http://example.com/img.jpg")]

        # First call succeeds, second creative fails on all retries
        mock_client.images.generate.side_effect = [
            good_response,
            RuntimeError("API down"),
            RuntimeError("API down"),
            RuntimeError("API down"),
        ]
        mock_get_client.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            variants = [
                PromptVariant(id="v1", text="prompt 1"),
                PromptVariant(id="v2", text="prompt 2"),
            ]
            config = {"image_generation": {"model": "test", "base_url": "http://fake"}}

            with pytest.raises(_PartialBatchError) as exc_info:
                generate_batch(variants, tmpdir, config)

            assert len(exc_info.value.partial_results) == 1
            assert exc_info.value.partial_results[0].variant_id == "v1"
            assert isinstance(exc_info.value.original_error, RuntimeError)

    @patch("src.imagegen._get_client")
    def test_failure_with_no_prior_success(self, mock_get_client, monkeypatch):
        """Failure on first image raises the original error directly."""
        monkeypatch.setenv("XAI_API_KEY", "fake")
        mock_client = MagicMock()
        mock_client.images.generate.side_effect = RuntimeError("API down")
        mock_get_client.return_value = mock_client

        with tempfile.TemporaryDirectory() as tmpdir:
            variants = [PromptVariant(id="v1", text="prompt 1")]
            config = {"image_generation": {"model": "test", "base_url": "http://fake"}}

            with pytest.raises(RuntimeError, match="API down"):
                generate_batch(variants, tmpdir, config)

    @patch("src.imagegen._get_client")
    @patch("src.imagegen.download_image")
    def test_empty_variants_list(self, mock_download, mock_get_client, monkeypatch):
        """Empty variant list returns empty results."""
        monkeypatch.setenv("XAI_API_KEY", "fake")
        mock_get_client.return_value = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"image_generation": {"model": "test", "base_url": "http://fake"}}
            results = generate_batch([], tmpdir, config)
            assert results == []
