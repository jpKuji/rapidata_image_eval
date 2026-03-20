"""Tests for shared Rapidata helper functions."""

import pytest
from rapidata import CountryFilter, LanguageFilter, PlayVideoUntilTheEndSetting, UserScoreFilter

from src.rapidata_ops import build_project_filters, build_rapidata_client, build_video_settings


def test_build_project_filters_dedupes_languages_and_includes_quality_filters():
    config = {
        "project": {
            "audience": {
                "language_filter": ["en", "de"],
                "country_filter": ["US"],
                "user_score_min": 0.7,
                "user_score_max": 1.0,
            }
        }
    }

    filters = build_project_filters(config, extra_language_codes=["de", "fr"])

    language_filter = next(filter_obj for filter_obj in filters if isinstance(filter_obj, LanguageFilter))
    country_filter = next(filter_obj for filter_obj in filters if isinstance(filter_obj, CountryFilter))
    user_score_filter = next(filter_obj for filter_obj in filters if isinstance(filter_obj, UserScoreFilter))

    assert language_filter.language_codes == ["en", "de", "fr"]
    assert country_filter.country_codes == ["US"]
    assert user_score_filter.lower_bound == 0.7
    assert user_score_filter.upper_bound == 1.0


def test_build_video_settings_enables_video_playback_guard():
    settings = build_video_settings(["/tmp/clip.mp4", "/tmp/frame.jpg"])
    assert len(settings) == 1
    assert isinstance(settings[0], PlayVideoUntilTheEndSetting)


def test_build_rapidata_client_prefers_env_credentials(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("src.rapidata_ops.RapidataClient", FakeClient)
    monkeypatch.setenv("RAPIDATA_CLIENT_ID", "client-id")
    monkeypatch.setenv("RAPIDATA_CLIENT_SECRET", "client-secret")
    monkeypatch.setenv("RAPIDATA_ENVIRONMENT", "custom.rapidata.ai")

    build_rapidata_client()

    assert captured["client_id"] == "client-id"
    assert captured["client_secret"] == "client-secret"
    assert captured["environment"] == "custom.rapidata.ai"


def test_build_rapidata_client_falls_back_to_saved_credentials(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("src.rapidata_ops.RapidataClient", FakeClient)
    monkeypatch.delenv("RAPIDATA_CLIENT_ID", raising=False)
    monkeypatch.delenv("RAPIDATA_CLIENT_SECRET", raising=False)

    build_rapidata_client()

    assert "client_id" not in captured
    assert captured["environment"] == "rapidata.ai"


def test_build_rapidata_client_requires_both_env_credential_values(monkeypatch):
    monkeypatch.setenv("RAPIDATA_CLIENT_ID", "client-id")
    monkeypatch.delenv("RAPIDATA_CLIENT_SECRET", raising=False)

    with pytest.raises(EnvironmentError, match="both RAPIDATA_CLIENT_ID and RAPIDATA_CLIENT_SECRET"):
        build_rapidata_client()
