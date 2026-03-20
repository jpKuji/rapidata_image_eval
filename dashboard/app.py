"""PromptELO dashboard for launching and reviewing creative-evaluation runs."""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dashboard.view_model import (  # noqa: E402
    GOAL_LABELS,
    PRESET_DEFINITIONS,
    WORKFLOW_LABELS,
    apply_preset,
    default_new_run_draft,
    draft_blockers,
    estimate_workload,
    external_input_count,
    extract_feedback_themes,
    generation_enabled,
    goal_label,
    humanize_status,
    infer_creative_type_from_inputs,
    initial_pool_size,
    quote_candidates,
    short_label,
    status_description,
    workflow_label,
)
from src.ingest import infer_creative_type, is_video_creative_type  # noqa: E402
from src.state import RunLifecycleStatus, RunState, load_state, save_state  # noqa: E402
from src.utils import get_runs_dir, load_config  # noqa: E402

WIZARD_DRAFT_KEY = "promptelo_wizard_draft"
WIZARD_STEP_KEY = "promptelo_wizard_step"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _runs_dir() -> str:
    return get_runs_dir()


def _run_dir(run_id: str) -> str:
    return os.path.join(_runs_dir(), run_id)


def _load_run(run_id: str) -> RunState | None:
    try:
        return load_state(_run_dir(run_id))
    except Exception:
        return None


def _query_value(key: str, default: str | None = None) -> str | None:
    value = st.query_params.get(key, default)
    if isinstance(value, list):
        return value[0] if value else default
    return value


def _navigate(screen: str, run_id: str | None = None, *, reset_wizard: bool = False) -> None:
    if reset_wizard:
        st.session_state.pop(WIZARD_DRAFT_KEY, None)
        st.session_state.pop(WIZARD_STEP_KEY, None)

    st.query_params.clear()
    st.query_params["screen"] = screen
    if run_id:
        st.query_params["run_id"] = run_id
    st.rerun()


def _current_screen() -> str:
    screen = _query_value("screen")
    run_id = _query_value("run_id")
    if not screen and run_id:
        return "run"
    return screen or "home"


def _format_time(timestamp: str | None) -> str:
    if not timestamp:
        return "—"
    try:
        dt = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        return timestamp
    return dt.astimezone().strftime("%Y-%m-%d %H:%M")


def _tail_file(path: str, limit: int = 12) -> list[str]:
    if not os.path.exists(path):
        return []
    with open(path) as handle:
        lines = handle.readlines()
    return [line.rstrip("\n") for line in lines[-limit:]]


def _estimated_creative_count(state: RunState) -> int:
    if state.creatives:
        return len(state.creatives)
    if state.variants:
        return len(state.variants)

    config = state.config or {}
    uploads = len(config.get("inputs", {}).get("uploaded_creatives", []))
    source_urls = len(config.get("inputs", {}).get("source_urls", []))
    if uploads or source_urls:
        return uploads + source_urls
    return config.get("seed", {}).get("num_initial_variants", 0)


def _list_runs() -> list[dict]:
    runs_dir = _runs_dir()
    if not os.path.exists(runs_dir):
        return []

    entries = []
    for name in os.listdir(runs_dir):
        run_dir = os.path.join(runs_dir, name)
        state_path = os.path.join(run_dir, "state.json")
        if not os.path.isdir(run_dir) or not os.path.exists(state_path):
            continue

        state = _load_run(name)
        if state is None:
            continue

        status = state.lifecycle_status.value
        entries.append({
            "run_id": state.run_id,
            "title": state.concept,
            "mode": state.config.get("project", {}).get("review_mode", "generate"),
            "goal": state.config.get("project", {}).get("evaluation_goal", "scroll_stop"),
            "status": status,
            "status_label": humanize_status(status),
            "status_description": status_description(status),
            "current_stage": state.current_stage or "No stage recorded yet",
            "last_error": state.last_error,
            "updated_at": state.updated_at,
            "requested_at": state.requested_at,
            "rounds_done": len(state.rounds),
            "rounds_total": state.config.get("evolution", {}).get("num_rounds", "?"),
            "creatives": _estimated_creative_count(state),
            "dry_run": state.dry_run,
        })

    def _sort_key(entry: dict) -> tuple[int, str]:
        completed_statuses = {
            RunLifecycleStatus.COMPLETED.value,
            RunLifecycleStatus.COMPLETED_DRY_RUN.value,
        }
        active_rank = 1 if entry["status"] in completed_statuses else 0
        return (active_rank, entry["updated_at"] or entry["requested_at"] or "")

    return sorted(entries, key=_sort_key, reverse=True)


def _creative_label(state: RunState, creative_id: str) -> str:
    creative = state.creatives.get(creative_id)
    if creative:
        if creative.title:
            return creative.title
        if creative.caption_text:
            return creative.caption_text
        if creative.prompt_text:
            return creative.prompt_text

    variant = state.variants.get(creative_id)
    if variant:
        return variant.text
    return creative_id


def _creative_details(state: RunState, creative_id: str) -> str:
    creative = state.creatives.get(creative_id)
    if creative:
        return creative.prompt_text or creative.caption_text or creative.title or creative_id
    variant = state.variants.get(creative_id)
    if variant:
        return variant.text
    return creative_id


def _creative_asset_ref(state: RunState, creative_id: str) -> str | None:
    if creative_id in state.images:
        path = state.images[creative_id].local_path
    else:
        creative = state.creatives.get(creative_id)
        path = creative.asset_path if creative else None

    if not path:
        return None
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)


def _creative_generation(state: RunState, creative_id: str) -> int:
    creative = state.creatives.get(creative_id)
    if creative:
        return creative.generation
    variant = state.variants.get(creative_id)
    if variant:
        return variant.generation
    return 0


def _creative_source(state: RunState, creative_id: str) -> str:
    creative = state.creatives.get(creative_id)
    if creative:
        return creative.source
    return "generated"


def _render_creative_preview(state: RunState, creative_id: str, width: int | str = "stretch") -> None:
    asset_ref = _creative_asset_ref(state, creative_id)
    if not asset_ref:
        st.markdown("*No asset yet*")
        return

    creative = state.creatives.get(creative_id)
    creative_type = creative.creative_type if creative else infer_creative_type(asset_ref, fallback="image")
    if is_video_creative_type(creative_type):
        video_width = width if isinstance(width, int) or width == "stretch" else "stretch"
        st.video(asset_ref, width=video_width)
    else:
        st.image(asset_ref, width=width if width is not None else "stretch")


def _ranked_entries(state: RunState) -> list[dict]:
    entries = []
    creative_ids = list(state.creatives.keys() or state.variants.keys())
    for creative_id in creative_ids:
        participated = any(creative_id in round_state.variant_ids for round_state in state.rounds) or not state.rounds
        has_result = creative_id in state.final_likert or creative_id in state.free_text
        if not participated and not has_result:
            continue

        win_rate = None
        for round_state in reversed(state.rounds):
            if creative_id in round_state.win_rates:
                win_rate = round_state.win_rates[creative_id]
                break

        likert = state.final_likert.get(creative_id)
        entries.append({
            "id": creative_id,
            "label": short_label(_creative_label(state, creative_id)),
            "details": _creative_details(state, creative_id),
            "generation": _creative_generation(state, creative_id),
            "source": _creative_source(state, creative_id),
            "win_rate": win_rate,
            "likert": likert.weighted_score if likert else None,
            "asset_ref": _creative_asset_ref(state, creative_id),
            "feedback": state.free_text.get(creative_id, []),
        })

    return sorted(entries, key=lambda item: (item["likert"] or 0, item["win_rate"] or 0), reverse=True)


def _result_sections(state: RunState) -> list[str]:
    sections = ["Winner + Top 3"]
    if len(_ranked_entries(state)) > 0:
        sections.append("Why It Won")
    if any(round_state.match_results for round_state in state.rounds):
        sections.append("Compare Evidence")
    if state.free_text:
        sections.append("Feedback Evidence")
    if any(_creative_generation(state, creative_id) > 0 for creative_id in state.creatives):
        sections.append("Evolution")
    return sections


def _latest_order_id(state: RunState) -> str | None:
    order_candidates = [state.feedback_order, state.likert_order]
    order_candidates.extend(round_state.compare_order for round_state in reversed(state.rounds))
    for order in order_candidates:
        if order and order.order_id:
            return order.order_id
    return None


def _run_timeline(state: RunState) -> list[tuple[str, str]]:
    completed_rounds = sum(1 for round_state in state.rounds if round_state.status.value == "scored")
    total_rounds = state.config.get("evolution", {}).get("num_rounds", 0)

    steps = [
        ("Queued", "done" if state.lifecycle_status != RunLifecycleStatus.QUEUED else "current"),
        ("Inputs prepared", "done" if state.started_at else "pending"),
        (
            "Tournament rounds",
            "done" if total_rounds and completed_rounds >= total_rounds else ("current" if completed_rounds else "pending"),
        ),
        (
            "Final scoring",
            "done" if state.final_likert else ("pending" if state.dry_run else "current" if completed_rounds else "pending"),
        ),
        (
            "Written feedback",
            "done" if state.free_text else ("pending" if state.dry_run else "current" if state.final_likert else "pending"),
        ),
        (
            "Finished",
            "done" if state.lifecycle_status in {RunLifecycleStatus.COMPLETED, RunLifecycleStatus.COMPLETED_DRY_RUN} else "pending",
        ),
    ]
    return steps


def _parse_source_urls(text: str, creative_type: str) -> list[dict]:
    entries = []
    for raw_url in text.splitlines():
        url = raw_url.strip()
        if not url:
            continue
        entries.append({
            "creative_id": uuid.uuid4().hex[:8],
            "url": url,
            "creative_type": creative_type,
        })
    return entries


def _save_uploaded_assets(run_dir: str, uploaded_assets: list[dict], creative_type: str) -> list[dict]:
    uploads_dir = os.path.join(run_dir, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    uploaded_creatives = []
    for uploaded in uploaded_assets:
        creative_id = uuid.uuid4().hex[:8]
        safe_name = os.path.basename(uploaded["name"])
        dest_path = os.path.join(uploads_dir, f"{creative_id}_{safe_name}")
        with open(dest_path, "wb") as f:
            f.write(uploaded["data"])
        uploaded_creatives.append({
            "creative_id": creative_id,
            "asset_path": dest_path,
            "title": safe_name,
            "caption_text": "",
            "creative_type": infer_creative_type(dest_path, fallback=creative_type),
        })
    return uploaded_creatives


def _run_title_from_config(config: dict) -> str:
    review_context = (config.get("project", {}).get("review_context") or "").strip()
    if review_context:
        return review_context
    concept = (config.get("seed", {}).get("concept") or "").strip()
    if concept:
        return concept
    return f"{config['project']['evaluation_goal'].replace('_', ' ')} creative review"


def _build_run_config(draft: dict, run_dir: str, base_config: dict) -> dict:
    config = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))
    config.update(base_config)

    review_mode = draft["workflow_choice"]
    creative_type = "image" if review_mode == "generate" else draft["creative_type_override"]
    creative_type = "video" if creative_type.startswith("video") else "image"

    pool_size = max(initial_pool_size(draft), 1)
    top_k = max(1, min(int(draft["top_k"]), pool_size))

    num_rounds = int(draft["num_rounds"]) if generation_enabled(draft) else 1

    config["project"]["review_mode"] = review_mode
    config["project"]["creative_type"] = creative_type
    config["project"]["evaluation_goal"] = draft["evaluation_goal"]
    config["project"]["review_context"] = draft["review_context"].strip()
    config["project"]["audience"]["language_filter"] = [
        code.strip() for code in draft["language_codes"].split(",") if code.strip()
    ]
    config["project"]["audience"]["country_filter"] = [
        code.strip().upper() for code in draft["country_codes"].split(",") if code.strip()
    ]
    config["project"]["audience"]["user_score_min"] = draft["min_user_score"] if draft["use_quality_filter"] else None
    config["project"]["audience"]["user_score_max"] = 1.0 if draft["use_quality_filter"] else None
    config["project"]["rapidata"]["preview_orders"] = draft["preview_orders"]
    config["seed"]["concept"] = draft["generation_brief"].strip()
    config["seed"]["num_initial_variants"] = int(draft["num_initial_variants"])
    config["evolution"]["num_rounds"] = num_rounds
    config["evolution"]["top_k"] = top_k
    config["tournament"]["responses_per_matchup"] = int(draft["responses_per_matchup"])
    config["final_rating"]["responses_per_image"] = int(draft["responses_per_image"])
    config["feedback"]["responses_per_image"] = int(draft["feedback_responses_per_image"])
    config["feedback"]["top_n"] = max(1, min(int(draft["feedback_top_n"]), top_k))
    config["inputs"]["uploaded_creatives"] = _save_uploaded_assets(run_dir, draft["uploaded_assets"], creative_type)
    config["inputs"]["source_urls"] = _parse_source_urls(draft["source_url_text"], creative_type)
    return config


def _sync_wizard_draft(draft: dict) -> None:
    session = st.session_state
    mappings = {
        "workflow_choice": "wizard_workflow_choice",
        "evaluation_goal": "wizard_evaluation_goal",
        "generation_brief": "wizard_generation_brief",
        "review_context": "wizard_review_context",
        "source_url_text": "wizard_source_url_text",
        "creative_type_override": "wizard_creative_type_override",
        "depth_preset": "wizard_depth_preset",
        "language_codes": "wizard_language_codes",
        "country_codes": "wizard_country_codes",
        "use_quality_filter": "wizard_use_quality_filter",
        "min_user_score": "wizard_min_user_score",
        "preview_orders": "wizard_preview_orders",
        "dry_run": "wizard_dry_run",
        "num_rounds": "wizard_num_rounds",
        "num_initial_variants": "wizard_num_initial_variants",
        "top_k": "wizard_top_k",
        "responses_per_matchup": "wizard_responses_per_matchup",
        "responses_per_image": "wizard_responses_per_image",
        "feedback_responses_per_image": "wizard_feedback_responses_per_image",
        "feedback_top_n": "wizard_feedback_top_n",
    }

    for draft_key, session_key in mappings.items():
        if session_key in session:
            draft[draft_key] = session[session_key]

    if "wizard_uploaded_files" in session and session["wizard_uploaded_files"]:
        draft["uploaded_assets"] = [
            {"name": uploaded.name, "data": uploaded.getvalue()}
            for uploaded in session["wizard_uploaded_files"]
        ]

    if draft.get("last_applied_preset") != draft.get("depth_preset"):
        apply_preset(draft, draft["depth_preset"])


def _wizard_draft() -> dict:
    if WIZARD_DRAFT_KEY not in st.session_state:
        config = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))
        draft = default_new_run_draft(config)
        apply_preset(draft, draft["depth_preset"])
        st.session_state[WIZARD_DRAFT_KEY] = draft

    if WIZARD_STEP_KEY not in st.session_state:
        st.session_state[WIZARD_STEP_KEY] = 0

    draft = st.session_state[WIZARD_DRAFT_KEY]
    _sync_wizard_draft(draft)
    return draft


def _render_home() -> None:
    st.title("PromptELO")
    st.markdown("**Run creative evaluations with human feedback, without needing to babysit the process.**")
    st.markdown(
        "Start a new evaluation, watch it move through the queue, and come back to a results page that explains "
        "what won and why."
    )

    top_left, top_right = st.columns([3, 1])
    with top_right:
        if st.button("Start New Evaluation", type="primary"):
            _navigate("new")

    runs = _list_runs()
    active_statuses = {
        RunLifecycleStatus.QUEUED.value,
        RunLifecycleStatus.RUNNING.value,
        RunLifecycleStatus.WAITING_FOR_RAPIDATA.value,
        RunLifecycleStatus.FAILED.value,
        RunLifecycleStatus.BLOCKED_MANUAL_REVIEW.value,
    }
    active_runs = [run for run in runs if run["status"] in active_statuses]
    completed_runs = [run for run in runs if run["status"] not in active_statuses]

    st.divider()
    st.header("Active Runs")
    if not active_runs:
        st.info("Nothing is running right now. Start a new evaluation to queue work for the background worker.")
    else:
        for run in active_runs:
            _render_run_card(run)

    st.divider()
    st.header("Completed Runs")
    if not completed_runs:
        st.info("Completed runs will appear here.")
    else:
        for run in completed_runs:
            _render_run_card(run)


def _render_run_card(run: dict) -> None:
    col_info, col_action = st.columns([5, 1])
    with col_info:
        st.markdown(f"### {run['title']}")
        st.caption(
            f"{run['status_label']} | {workflow_label(run['mode'])} | {goal_label(run['goal'])} | "
            f"{run['rounds_done']}/{run['rounds_total']} rounds | {run['creatives']} creatives"
        )
        st.write(run["current_stage"])
        if run["last_error"]:
            st.error(run["last_error"])
        st.caption(f"Last update: {_format_time(run['updated_at'] or run['requested_at'])}")
    with col_action:
        if st.button("Open", key=f"open_{run['run_id']}"):
            _navigate("run", run["run_id"])
    st.divider()


def _render_new_run() -> None:
    draft = _wizard_draft()
    step = st.session_state[WIZARD_STEP_KEY]
    steps = ["Goal", "Inputs", "Audience + Depth", "Review"]

    top_left, top_right = st.columns([4, 1])
    with top_left:
        st.title("New Evaluation")
        st.caption(f"Step {step + 1} of {len(steps)}: {steps[step]}")
    with top_right:
        if st.button("Back Home"):
            _navigate("home")

    st.progress((step + 1) / len(steps))

    if step == 0:
        _render_wizard_goal_step(draft)
    elif step == 1:
        _render_wizard_inputs_step(draft)
    elif step == 2:
        _render_wizard_audience_step(draft)
    else:
        _render_wizard_review_step(draft)

    col_back, col_spacer, col_next = st.columns([1, 3, 1])
    with col_back:
        if step > 0 and st.button("Back", width="stretch"):
            st.session_state[WIZARD_STEP_KEY] = step - 1
            st.rerun()
    with col_next:
        if step < len(steps) - 1 and st.button("Next", type="primary", width="stretch"):
            st.session_state[WIZARD_STEP_KEY] = step + 1
            st.rerun()


def _render_wizard_goal_step(draft: dict) -> None:
    st.subheader("What kind of evaluation do you want to run?")
    st.radio(
        "Workflow",
        options=list(WORKFLOW_LABELS.keys()),
        format_func=workflow_label,
        key="wizard_workflow_choice",
        index=list(WORKFLOW_LABELS.keys()).index(draft["workflow_choice"]),
    )

    st.selectbox(
        "Main judgment",
        options=list(GOAL_LABELS.keys()),
        format_func=goal_label,
        key="wizard_evaluation_goal",
        index=list(GOAL_LABELS.keys()).index(draft["evaluation_goal"]),
        help="Choose the one question you care about most. Keeping this focused makes the human feedback cleaner.",
    )

    workflow_choice = draft["workflow_choice"]
    review_help = (
        "Optional context for the human raters. Example: 'Judge this like a TikTok ad for a finance app aimed at freelancers.'"
    )
    generation_help = (
        "Describe what PromptELO should generate. Example: 'A founder checking a budgeting app on a crowded subway.'"
    )

    if workflow_choice in {"generate", "hybrid"}:
        st.text_area(
            "Generation brief",
            key="wizard_generation_brief",
            height=140,
            placeholder="Describe the creative you want PromptELO to generate.",
            help=generation_help,
        )
    else:
        st.info("This path only reviews uploaded creatives, so no generation brief is needed.")

    st.text_area(
        "Review context",
        key="wizard_review_context",
        height=120,
        placeholder="Optional context for human raters.",
        help=review_help,
    )


def _render_wizard_inputs_step(draft: dict) -> None:
    workflow_choice = draft["workflow_choice"]
    if workflow_choice == "generate":
        st.subheader("Inputs")
        st.info("This path generates creatives from your brief, so there is nothing to upload here.")
        return

    st.subheader("What should be reviewed?")
    st.file_uploader(
        "Upload creatives",
        type=["png", "jpg", "jpeg", "webp", "mp4", "mov", "m4v", "webm"],
        accept_multiple_files=True,
        key="wizard_uploaded_files",
        help="Upload still images or videos. Public TikTok, Instagram, and YouTube links can be pasted below.",
    )
    st.text_area(
        "Public video URLs",
        key="wizard_source_url_text",
        height=120,
        placeholder="One public URL per line",
        help="Best for public TikTok, Instagram, or YouTube posts. Private or region-blocked links can fail.",
    )

    if draft["uploaded_assets"]:
        st.caption("Staged uploads: " + ", ".join(asset["name"] for asset in draft["uploaded_assets"]))

    inferred_type = infer_creative_type_from_inputs(
        draft["uploaded_assets"],
        draft["source_url_text"],
        fallback=draft["creative_type_override"],
    )
    st.selectbox(
        "Detected asset type",
        options=["image", "video"],
        key="wizard_creative_type_override",
        index=["image", "video"].index("video" if inferred_type.startswith("video") else "image"),
        format_func=lambda item: "Video" if item == "video" else "Image",
        help="PromptELO guesses this from the inputs. Change it only if the guess is wrong.",
    )

    if workflow_choice == "hybrid":
        st.info("This path mixes your uploaded creatives with new generated options from the brief you wrote in step 1.")


def _render_wizard_audience_step(draft: dict) -> None:
    st.subheader("How much signal do you want?")
    st.selectbox(
        "Depth preset",
        options=list(PRESET_DEFINITIONS.keys()),
        key="wizard_depth_preset",
        format_func=lambda item: f"{PRESET_DEFINITIONS[item]['label']} — {PRESET_DEFINITIONS[item]['description']}",
    )

    col_lang, col_country = st.columns(2)
    with col_lang:
        st.text_input(
            "Language codes",
            key="wizard_language_codes",
            help="Comma-separated, for example `en` or `en,de`.",
        )
    with col_country:
        st.text_input(
            "Country codes",
            key="wizard_country_codes",
            help="Optional. Use ISO country codes like `US` or `DE,AT,CH`.",
        )

    st.checkbox(
        "Use higher-quality Rapidata workers",
        key="wizard_use_quality_filter",
        help="This adds a worker score filter. It can improve signal quality but may reduce speed.",
    )
    st.slider(
        "Minimum worker score",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        key="wizard_min_user_score",
        disabled=not draft["use_quality_filter"],
    )

    with st.expander("Advanced settings"):
        if generation_enabled(draft):
            col_rounds, col_variants, col_top = st.columns(3)
            with col_rounds:
                st.number_input("Rounds", min_value=1, max_value=10, key="wizard_num_rounds")
            with col_variants:
                st.number_input("Generated variants", min_value=1, max_value=20, key="wizard_num_initial_variants")
            with col_top:
                st.number_input("Shortlist size", min_value=1, max_value=20, key="wizard_top_k")
        else:
            st.number_input("Shortlist size", min_value=1, max_value=20, key="wizard_top_k")

        col_compare, col_rating, col_feedback = st.columns(3)
        with col_compare:
            st.number_input("Responses per comparison", min_value=1, max_value=100, key="wizard_responses_per_matchup")
        with col_rating:
            st.number_input("Responses per finalist", min_value=1, max_value=100, key="wizard_responses_per_image")
        with col_feedback:
            st.number_input("Feedback responses per finalist", min_value=1, max_value=100, key="wizard_feedback_responses_per_image")

        st.number_input("How many finalists get written feedback", min_value=1, max_value=10, key="wizard_feedback_top_n")
        st.checkbox("Open Rapidata preview before collecting responses", key="wizard_preview_orders")
        st.checkbox("Dry run (skip Rapidata spend)", key="wizard_dry_run")


def _render_wizard_review_step(draft: dict) -> None:
    st.subheader("Review before queueing")

    workload = estimate_workload(draft)
    blockers = draft_blockers(draft)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Starting pool", workload["pool_size"])
        st.metric("Pair comparisons", workload["compare_pairs"])
        st.metric("Compare responses", workload["compare_responses"])
    with col2:
        st.metric("Rating responses", workload["rating_responses"])
        st.metric("Feedback responses", workload["feedback_responses"])
        st.metric("Shortlist size", min(draft["top_k"], workload["pool_size"]))

    st.markdown(
        f"""
**Workflow:** {workflow_label(draft['workflow_choice'])}

**Main judgment:** {goal_label(draft['evaluation_goal'])}

**Generation brief:** {draft['generation_brief'].strip() or "—"}

**Review context:** {draft['review_context'].strip() or "—"}
"""
    )

    if draft["uploaded_assets"]:
        st.caption("Uploads: " + ", ".join(asset["name"] for asset in draft["uploaded_assets"]))
    if draft["source_url_text"].strip():
        st.caption(f"Public URLs: {len([line for line in draft['source_url_text'].splitlines() if line.strip()])}")

    if blockers:
        for blocker in blockers:
            st.error(blocker)
    else:
        st.success("This run is ready to queue.")

    if draft["workflow_choice"] in {"generate", "hybrid"} and not os.environ.get("XAI_API_KEY") and not draft["dry_run"]:
        st.warning("This machine does not currently expose `XAI_API_KEY`. Generated runs will fail until that env var is set for the worker.")

    if st.button("Queue Run", type="primary", disabled=bool(blockers)):
        base_config = load_config(os.path.join(PROJECT_ROOT, "config.yaml"))
        run_id = uuid.uuid4().hex[:8]
        run_dir = _run_dir(run_id)
        os.makedirs(run_dir, exist_ok=True)

        config = _build_run_config(draft, run_dir, base_config)
        run_title = _run_title_from_config(config)

        with open(os.path.join(run_dir, "run_config.yaml"), "w") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)

        state = RunState(
            run_id=run_id,
            config=config,
            concept=run_title,
            lifecycle_status=RunLifecycleStatus.QUEUED,
            current_stage="Queued for worker pickup",
            requested_at=_utc_now(),
            dry_run=draft["dry_run"],
        )
        save_state(state, run_dir)

        st.session_state.pop(WIZARD_DRAFT_KEY, None)
        st.session_state.pop(WIZARD_STEP_KEY, None)
        _navigate("run", run_id)


def _render_run() -> None:
    run_id = _query_value("run_id")
    if not run_id:
        _navigate("home")
        return

    state = _load_run(run_id)
    if state is None:
        st.error(f"Run `{run_id}` was not found.")
        if st.button("Back Home"):
            _navigate("home")
        return

    top_left, top_middle, top_right = st.columns([4, 1, 1])
    with top_left:
        st.title(state.concept)
        st.caption(f"{workflow_label(state.config.get('project', {}).get('review_mode', 'generate'))} | {goal_label(state.config.get('project', {}).get('evaluation_goal', 'scroll_stop'))}")
    with top_middle:
        if st.button("Back Home"):
            _navigate("home")
    with top_right:
        if st.button("Refresh"):
            st.rerun()

    status = state.lifecycle_status.value
    rounds_total = state.config.get("evolution", {}).get("num_rounds", "?")
    rounds_done = len(state.rounds)
    creatives = _estimated_creative_count(state)

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Status", humanize_status(status))
    mc2.metric("Current stage", state.current_stage or "—")
    mc3.metric("Rounds", f"{rounds_done}/{rounds_total}")
    mc4.metric("Creatives", creatives)

    st.caption(
        f"Requested: {_format_time(state.requested_at)} | Started: {_format_time(state.started_at)} | "
        f"Last update: {_format_time(state.updated_at)}"
    )

    if status == RunLifecycleStatus.BLOCKED_MANUAL_REVIEW.value:
        order_id = _latest_order_id(state)
        helper = "Approve or resume the Rapidata order, then leave the worker running so it can pick the run back up."
        if order_id:
            helper += f" Latest order: `{order_id}`."
        st.warning(helper)
    elif status == RunLifecycleStatus.FAILED.value and state.last_error:
        st.error(state.last_error)
    else:
        st.info(status_description(status))

    is_complete = status in {
        RunLifecycleStatus.COMPLETED.value,
        RunLifecycleStatus.COMPLETED_DRY_RUN.value,
    }

    if not is_complete:
        _render_run_status(state)
        return

    if status == RunLifecycleStatus.COMPLETED_DRY_RUN.value:
        st.warning("This was a dry run. Human scoring and written feedback were skipped on purpose.")

    _render_results(state)


def _render_run_status(state: RunState) -> None:
    st.divider()
    st.header("Run Status")

    steps = _run_timeline(state)
    icons = {"done": "✓", "current": "•", "pending": "○"}
    for label, step_state in steps:
        st.write(f"{icons[step_state]} {label}")

    log_lines = _tail_file(os.path.join(_run_dir(state.run_id), "run.log"))
    st.subheader("Recent log lines")
    if log_lines:
        st.code("\n".join(log_lines), language="text")
    else:
        st.info("No log output yet.")


def _render_results(state: RunState) -> None:
    entries = _ranked_entries(state)
    if not entries:
        st.info("This run has not produced any result cards yet.")
        return

    st.divider()
    st.header("Results")
    sections = _result_sections(state)
    selected = st.selectbox("Results view", sections)

    if selected == "Winner + Top 3":
        _render_winner_overview(state, entries)
    elif selected == "Why It Won":
        _render_why_it_won(state, entries)
    elif selected == "Compare Evidence":
        _render_compare_evidence(state)
    elif selected == "Feedback Evidence":
        _render_feedback_evidence(state)
    elif selected == "Evolution":
        _render_evolution(state)


def _render_winner_overview(state: RunState, entries: list[dict]) -> None:
    winner = entries[0]
    st.subheader("Winner")
    col_preview, col_stats = st.columns([2, 3])
    with col_preview:
        _render_creative_preview(state, winner["id"], width="stretch")
    with col_stats:
        st.markdown(f"### {winner['label']}")
        st.metric("Likert score", f"{winner['likert']:.2f}/5" if winner["likert"] is not None else "—")
        st.metric("Win rate", f"{winner['win_rate']:.1%}" if winner["win_rate"] is not None else "—")
        st.caption(f"Source: {winner['source']} | Generation: {winner['generation']}")
        with st.expander("Full details"):
            st.write(winner["details"])

    st.subheader("Top 3")
    for index, entry in enumerate(entries[:3], start=1):
        col_preview, col_info = st.columns([1, 3])
        with col_preview:
            _render_creative_preview(state, entry["id"], width=220)
        with col_info:
            st.markdown(f"### #{index} — {entry['label']}")
            st.caption(f"Source: {entry['source']} | Generation: {entry['generation']}")
            st.write(
                f"Likert: {entry['likert']:.2f}/5" if entry["likert"] is not None else "Likert: —"
            )
            st.write(
                f"Win rate: {entry['win_rate']:.1%}" if entry["win_rate"] is not None else "Win rate: —"
            )
            with st.expander("Why this creative looked like this"):
                st.write(entry["details"])
        st.divider()


def _render_why_it_won(state: RunState, entries: list[dict]) -> None:
    winner = entries[0]
    runner_up = entries[1] if len(entries) > 1 else None
    reasons = []

    if winner["likert"] is not None:
        reasons.append(f"The winner finished with a final rating of {winner['likert']:.2f}/5.")
    if winner["win_rate"] is not None:
        reasons.append(f"It also won {winner['win_rate']:.1%} of the head-to-head comparisons it appeared in.")
    if runner_up and winner["likert"] is not None and runner_up["likert"] is not None:
        gap = winner["likert"] - runner_up["likert"]
        reasons.append(f"The gap to the runner-up on the final score was {gap:.2f} points.")

    themes = extract_feedback_themes(winner["feedback"])
    if themes:
        reasons.append("Written feedback kept repeating these ideas: " + ", ".join(themes) + ".")

    st.subheader("Plain-language read")
    for reason in reasons:
        st.write(f"• {reason}")

    if winner["feedback"]:
        st.subheader("Example feedback on the winner")
        for quote in quote_candidates(winner["feedback"]):
            st.markdown(f"> {quote}")


def _render_compare_evidence(state: RunState) -> None:
    rounds_with_matches = [round_state for round_state in state.rounds if round_state.match_results]
    if not rounds_with_matches:
        st.info("No head-to-head comparison results were saved for this run.")
        return

    strongest = []
    for round_state in rounds_with_matches:
        strongest.extend(
            {
                "round": round_state.round_num + 1,
                "winner_id": match.winner_id,
                "loser_id": match.loser_id,
                "win_margin": match.win_margin,
            }
            for match in round_state.match_results
        )
    strongest = sorted(strongest, key=lambda item: item["win_margin"], reverse=True)[:5]

    st.subheader("Strongest wins")
    for item in strongest:
        st.write(
            f"Round {item['round']}: {short_label(_creative_label(state, item['winner_id']))} "
            f"beat {short_label(_creative_label(state, item['loser_id']))} by {item['win_margin']:.0%}."
        )

    round_labels = [f"Round {round_state.round_num + 1}" for round_state in rounds_with_matches]
    selected_round_label = st.selectbox("Select a round", round_labels)
    round_state = rounds_with_matches[round_labels.index(selected_round_label)]

    match_labels = [
        f"{short_label(_creative_label(state, match.winner_id), 45)} vs {short_label(_creative_label(state, match.loser_id), 45)} ({match.win_margin:.0%})"
        for match in round_state.match_results
    ]
    selected_match_label = st.selectbox("Select a matchup", match_labels)
    match = round_state.match_results[match_labels.index(selected_match_label)]

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Winner**")
        _render_creative_preview(state, match.winner_id)
        st.caption(_creative_label(state, match.winner_id))
    with col_b:
        st.markdown("**Loser**")
        _render_creative_preview(state, match.loser_id)
        st.caption(_creative_label(state, match.loser_id))

    fig = go.Figure(go.Bar(
        x=["Winner", "Loser"],
        y=[match.win_margin, 1 - match.win_margin],
        text=[f"{match.win_margin:.0%}", f"{1 - match.win_margin:.0%}"],
        textposition="auto",
        marker_color=["#2f855a", "#c53030"],
    ))
    fig.update_layout(yaxis_title="Vote share", height=320, margin=dict(t=20, b=20))
    st.plotly_chart(fig, width="stretch")


def _render_feedback_evidence(state: RunState) -> None:
    if not state.free_text:
        st.info("No written feedback was collected for this run.")
        return

    for creative_id, responses in state.free_text.items():
        st.subheader(short_label(_creative_label(state, creative_id)))
        col_preview, col_feedback = st.columns([1, 2])
        with col_preview:
            _render_creative_preview(state, creative_id, width=240)
            likert = state.final_likert.get(creative_id)
            if likert:
                st.metric("Likert", f"{likert.weighted_score:.2f}/5")
        with col_feedback:
            themes = extract_feedback_themes(responses)
            if themes:
                st.write("Repeated themes: " + ", ".join(themes))
            else:
                st.write("Repeated themes: none stood out strongly enough to repeat.")

            for quote in quote_candidates(responses):
                st.markdown(f"> {quote}")

            with st.expander(f"All responses ({len(responses)})"):
                for response in responses:
                    st.write(response)
        st.divider()


def _render_evolution(state: RunState) -> None:
    if not state.rounds:
        st.info("No round history is available for this run.")
        return

    data = []
    for round_state in state.rounds:
        for creative_id, win_rate in round_state.win_rates.items():
            data.append({
                "Round": round_state.round_num + 1,
                "Win Rate": win_rate,
                "Generation": f"Gen {_creative_generation(state, creative_id)}",
                "Creative": short_label(_creative_label(state, creative_id), 50),
            })

    if data:
        fig = px.line(
            data,
            x="Round",
            y="Win Rate",
            color="Generation",
            hover_data=["Creative"],
            markers=True,
        )
        fig.update_layout(xaxis=dict(dtick=1), yaxis=dict(range=[0, 1], tickformat=".0%"), height=420)
        st.plotly_chart(fig, width="stretch")

    creatives = state.creatives or {}
    if len(creatives) < 2:
        st.info("Not enough generated history was saved to draw lineage.")
        return

    ids = ["root"]
    parents = [""]
    labels = [state.concept]
    values = [0]

    for creative_id, creative in creatives.items():
        ids.append(creative_id)
        parent = creative.parent_id if creative.parent_id and creative.parent_id in creatives else "root"
        parents.append(parent)
        labels.append(f"G{creative.generation}: {short_label(_creative_label(state, creative_id), 40)}")
        likert = state.final_likert.get(creative_id)
        values.append(max(likert.weighted_score, 0.1) if likert else 1)

    fig = go.Figure(go.Treemap(
        ids=ids,
        labels=labels,
        parents=parents,
        values=values,
        textinfo="label",
        hovertemplate="<b>%{label}</b><br>Relative weight: %{value:.2f}<extra></extra>",
    ))
    fig.update_layout(height=520, margin=dict(t=20, b=10, l=10, r=10))
    st.plotly_chart(fig, width="stretch")


def main() -> None:
    st.set_page_config(page_title="PromptELO", layout="wide", page_icon="🎯")

    screen = _current_screen()
    if screen == "new":
        _render_new_run()
    elif screen == "run":
        _render_run()
    else:
        _render_home()


if __name__ == "__main__":
    main()
