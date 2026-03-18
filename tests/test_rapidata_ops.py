"""Tests for shared Rapidata helper functions."""

from rapidata import CountryFilter, LanguageFilter, PlayVideoUntilTheEndSetting, UserScoreFilter

from src.rapidata_ops import build_project_filters, build_video_settings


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
