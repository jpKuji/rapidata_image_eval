"""Tests for utility functions."""

import logging
import os
import tempfile

import pytest

from src.utils import ensure_env_vars, load_config, normalize_config, setup_logging


class TestLoadConfig:
    """Tests for YAML config loading."""

    def test_load_valid_config(self):
        """Load the project's config.yaml."""
        config = load_config("config.yaml")
        assert "project" in config
        assert "inputs" in config
        assert "seed" in config
        assert "evolution" in config
        assert "tournament" in config
        assert "final_rating" in config
        assert "feedback" in config
        assert "image_generation" in config
        assert "llm" in config

    def test_config_values(self):
        """Verify key config values are correct types."""
        config = load_config("config.yaml")
        assert isinstance(config["project"]["audience"]["language_filter"], list)
        assert isinstance(config["seed"]["num_initial_variants"], int)
        assert isinstance(config["evolution"]["num_rounds"], int)
        assert isinstance(config["evolution"]["top_k"], int)
        assert isinstance(config["tournament"]["responses_per_matchup"], int)
        assert isinstance(config["final_rating"]["scale"], list)
        assert len(config["final_rating"]["scale"]) == 5

    def test_load_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")

    def test_load_custom_config(self):
        """Load a custom YAML file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("project:\n  evaluation_goal: clarity\nseed:\n  concept: test\n")
            f.flush()
            config = load_config(f.name)
        os.unlink(f.name)
        assert config["project"]["evaluation_goal"] == "clarity"
        assert config["final_rating"]["instruction"] == "How clearly does this creative explain what the app does?"

    def test_normalize_config_fills_defaults(self):
        config = normalize_config({"seed": {"concept": "test"}})
        assert config["project"]["review_mode"] == "generate"
        assert config["inputs"]["uploaded_creatives"] == []
        assert config["inputs"]["source_urls"] == []

    def test_invalid_review_mode_raises(self):
        with pytest.raises(ValueError, match="project.review_mode"):
            normalize_config({"project": {"review_mode": "bad-mode"}})

    def test_video_creative_type_is_allowed(self):
        config = normalize_config({"project": {"creative_type": "video"}})
        assert config["project"]["creative_type"] == "video"

    def test_uploaded_creatives_require_asset_path(self):
        with pytest.raises(ValueError, match="asset_path"):
            normalize_config({"inputs": {"uploaded_creatives": [{"title": "missing path"}]}})

    def test_source_urls_require_url(self):
        with pytest.raises(ValueError, match="include url"):
            normalize_config({"inputs": {"source_urls": [{"title": "missing url"}]}})


class TestEnsureEnvVars:
    """Tests for environment variable validation."""

    def test_present_vars_pass(self, monkeypatch):
        monkeypatch.setenv("TEST_VAR_A", "value_a")
        monkeypatch.setenv("TEST_VAR_B", "value_b")
        # Should not raise
        ensure_env_vars("TEST_VAR_A", "TEST_VAR_B")

    def test_missing_vars_raise(self, monkeypatch):
        monkeypatch.delenv("DEFINITELY_NOT_SET_12345", raising=False)
        with pytest.raises(EnvironmentError, match="DEFINITELY_NOT_SET_12345"):
            ensure_env_vars("DEFINITELY_NOT_SET_12345")

    def test_partial_missing(self, monkeypatch):
        monkeypatch.setenv("PRESENT_VAR", "yes")
        monkeypatch.delenv("ABSENT_VAR", raising=False)
        with pytest.raises(EnvironmentError, match="ABSENT_VAR"):
            ensure_env_vars("PRESENT_VAR", "ABSENT_VAR")

    def test_empty_value_counts_as_missing(self, monkeypatch):
        monkeypatch.setenv("EMPTY_VAR", "")
        with pytest.raises(EnvironmentError, match="EMPTY_VAR"):
            ensure_env_vars("EMPTY_VAR")


class TestSetupLogging:
    """Tests for logging setup."""

    def test_creates_log_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = setup_logging("test_run", tmpdir)
            logger.info("test message")
            log_path = os.path.join(tmpdir, "run.log")
            assert os.path.exists(log_path)
            with open(log_path) as f:
                assert "test message" in f.read()

    def test_returns_logger(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = setup_logging("test_run2", tmpdir)
            assert isinstance(logger, logging.Logger)
            assert logger.name == "promptelo.test_run2"

    def test_idempotent(self):
        """Calling setup_logging twice keeps one console handler and one file handler."""
        with tempfile.TemporaryDirectory() as tmpdir:
            logger1 = setup_logging("idem", tmpdir)
            logger2 = setup_logging("idem", tmpdir)
            assert logger1 is logger2

            parent = logging.getLogger("promptelo")
            console_handlers = [
                handler for handler in parent.handlers
                if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
            ]
            file_handlers = [handler for handler in parent.handlers if isinstance(handler, logging.FileHandler)]
            assert len(console_handlers) == 1
            assert len(file_handlers) == 1

    def test_parent_logger_receives_child_logs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            setup_logging("shared", tmpdir)
            logging.getLogger("promptelo").info("parent-message")
            log_path = os.path.join(tmpdir, "run.log")
            with open(log_path) as f:
                assert "parent-message" in f.read()
