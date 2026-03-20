"""Tests for dashboard view-model helpers."""

from dashboard.view_model import draft_blockers, estimate_workload, extract_feedback_themes, infer_creative_type_from_inputs


def test_infer_creative_type_prefers_video_inputs():
    creative_type = infer_creative_type_from_inputs(
        uploaded_assets=[{"name": "clip.mp4", "data": b""}],
        source_url_text="",
        fallback="image",
    )
    assert creative_type == "video"


def test_draft_blockers_require_real_hybrid_inputs():
    blockers = draft_blockers({
        "workflow_choice": "hybrid",
        "generation_brief": "",
        "source_url_text": "",
        "uploaded_assets": [],
        "creative_type_override": "image",
        "top_k": 2,
        "num_initial_variants": 4,
    })
    assert len(blockers) == 2


def test_estimate_workload_returns_positive_counts():
    workload = estimate_workload({
        "workflow_choice": "generate",
        "generation_brief": "test",
        "uploaded_assets": [],
        "source_url_text": "",
        "num_initial_variants": 4,
        "num_rounds": 2,
        "top_k": 2,
        "responses_per_matchup": 15,
        "responses_per_image": 20,
        "feedback_responses_per_image": 8,
        "feedback_top_n": 2,
    })
    assert workload["pool_size"] == 4
    assert workload["compare_pairs"] > 0
    assert workload["rating_responses"] == 40


def test_extract_feedback_themes_surfaces_repeated_terms():
    themes = extract_feedback_themes([
        "Strong contrast and strong colors make this feel clear.",
        "The bright colors and contrast make the message clearer.",
        "High contrast makes the image easier to notice.",
    ])
    assert any("contrast" in theme for theme in themes)
