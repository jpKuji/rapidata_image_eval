"""PromptELO dashboard for launching and reviewing creative-evaluation runs."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")

from src.state import RunState, load_state
from src.utils import load_config
from src.ingest import infer_creative_type, is_video_creative_type


def _list_runs() -> list[dict]:
    """List available runs with basic metadata, most recent first."""
    if not os.path.exists(RUNS_DIR):
        return []

    entries = []
    for name in sorted(os.listdir(RUNS_DIR), reverse=True):
        state_path = os.path.join(RUNS_DIR, name, "state.json")
        if not os.path.isfile(state_path):
            continue
        try:
            state = load_state(os.path.join(RUNS_DIR, name))
        except Exception:
            continue

        entries.append({
            "run_id": state.run_id,
            "concept": state.concept,
            "rounds": len(state.rounds),
            "total_rounds": state.config.get("evolution", {}).get("num_rounds", "?"),
            "creatives": len(state.creatives) or len(state.variants),
            "mode": state.config.get("project", {}).get("review_mode", "generate"),
            "goal": state.config.get("project", {}).get("evaluation_goal", "scroll_stop"),
            "has_likert": bool(state.final_likert),
            "has_feedback": bool(state.free_text),
        })
    return entries


def _load_run(run_id: str) -> RunState | None:
    try:
        return load_state(os.path.join(RUNS_DIR, run_id))
    except Exception:
        return None


def _creative_label(state: RunState, creative_id: str) -> str:
    creative = state.creatives.get(creative_id)
    if creative:
        if creative.prompt_text:
            return creative.prompt_text
        if creative.caption_text:
            return creative.caption_text
        if creative.title:
            return creative.title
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


def _save_uploaded_files(run_dir: str, uploaded_files, creative_type: str) -> list[dict]:
    uploads_dir = os.path.join(run_dir, "uploads")
    os.makedirs(uploads_dir, exist_ok=True)

    uploaded_creatives = []
    for uploaded in uploaded_files:
        creative_id = uuid.uuid4().hex[:8]
        safe_name = os.path.basename(uploaded.name)
        dest_path = os.path.join(uploads_dir, f"{creative_id}_{safe_name}")
        with open(dest_path, "wb") as f:
            f.write(uploaded.getbuffer())
        uploaded_creatives.append({
            "creative_id": creative_id,
            "asset_path": dest_path,
            "title": safe_name,
            "caption_text": "",
            "creative_type": infer_creative_type(dest_path, fallback=creative_type),
        })
    return uploaded_creatives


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


def _render_creative_preview(state: RunState, creative_id: str, width: int | None = None) -> None:
    asset_ref = _creative_asset_ref(state, creative_id)
    if not asset_ref:
        st.markdown("*No asset*")
        return

    creative = state.creatives.get(creative_id)
    creative_type = creative.creative_type if creative else infer_creative_type(asset_ref, fallback="image")
    if is_video_creative_type(creative_type):
        st.video(asset_ref)
    else:
        st.image(asset_ref, width=width)


def _launch_disabled_reason(
    review_mode: str,
    creative_type: str,
    concept: str,
    uploaded_files,
    source_urls: list[dict],
) -> str | None:
    has_concept = bool(concept.strip())
    has_uploads = bool(uploaded_files)
    has_source_urls = bool(source_urls)
    has_external_inputs = has_uploads or has_source_urls

    if is_video_creative_type(creative_type) and review_mode == "generate":
        return "Video generation is not implemented yet. Use upload mode with video files or source URLs."
    if is_video_creative_type(creative_type) and review_mode == "hybrid" and not has_external_inputs:
        return "Hybrid video runs still need uploaded or linked videos. Concept-only video generation is not implemented."

    if review_mode == "generate" and not has_concept:
        return "Add a concept to generate creatives."
    if review_mode == "upload" and not has_external_inputs:
        return "Upload at least one creative or paste at least one public video URL."
    if review_mode == "hybrid" and not (has_concept or has_external_inputs):
        return "Add a concept, upload creatives, paste public video URLs, or do both."
    return None


def _generation_enabled(review_mode: str, creative_type: str, concept: str) -> bool:
    if review_mode == "generate":
        return True
    if review_mode != "hybrid":
        return False
    return bool(concept.strip()) and not is_video_creative_type(creative_type)


def _review_pool_size(uploaded_files, source_urls: list[dict]) -> int:
    return len(uploaded_files) + len(source_urls)


def page_start() -> None:
    """Landing page for launching hybrid creative-review runs."""
    st.title("PromptELO")
    st.markdown("**Review TikTok creatives with real human feedback, or generate and evolve new ones.**")
    st.markdown(
        "Use this for three workflows: generate new creatives, review uploaded creatives, "
        "or mix both in one run. The default judgment is **scroll-stop** so the crowd focuses on "
        "which creative is most likely to make someone pause while scrolling."
    )

    st.divider()
    st.header("New Run")

    config_path = os.path.join(PROJECT_ROOT, "config.yaml")
    config = load_config(config_path)

    mode_labels = {
        "generate": "Generate new creatives",
        "upload": "Review uploaded creatives",
        "hybrid": "Hybrid: generated + uploaded",
    }
    creative_labels = {
        "image": "Image",
        "image_with_text": "Image with text overlay",
        "video": "Video",
        "video_with_text": "Video with text overlay",
    }
    goal_labels = {
        "scroll_stop": "Scroll-stop",
        "clarity": "Clarity",
        "install_intent": "Install intent",
    }

    current_mode = config["project"]["review_mode"]
    current_creative_type = config["project"]["creative_type"]
    current_goal = config["project"]["evaluation_goal"]

    review_mode = st.selectbox(
        "Workflow",
        options=list(mode_labels.keys()),
        format_func=lambda key: mode_labels[key],
        index=list(mode_labels.keys()).index(current_mode),
        help="Choose whether this run should generate new creatives, review uploaded ones, or mix both.",
    )
    creative_type = st.selectbox(
        "Creative type",
        options=list(creative_labels.keys()),
        format_func=lambda key: creative_labels[key],
        index=list(creative_labels.keys()).index(current_creative_type),
    )
    evaluation_goal = st.selectbox(
        "Main judgment",
        options=list(goal_labels.keys()),
        format_func=lambda key: goal_labels[key],
        index=list(goal_labels.keys()).index(current_goal),
        help="Keep this focused. One main judgment gives cleaner Rapidata results.",
    )

    uploaded_files = []
    if review_mode in {"upload", "hybrid"}:
        uploaded_files = st.file_uploader(
            "Upload creatives to review",
            type=["png", "jpg", "jpeg", "webp", "mp4", "mov", "m4v", "webm"],
            accept_multiple_files=True,
            help="Upload static creatives or videos. Public TikTok and Instagram links can be pasted below.",
        ) or []
        source_url_text = st.text_area(
            "Public TikTok / Instagram / YouTube URLs",
            placeholder="One URL per line",
            help="Best for public posts, reels, or Shorts. Private, expired, or platform-blocked links can fail.",
        )
    else:
        source_url_text = ""

    source_urls = _parse_source_urls(source_url_text, creative_type)
    concept_default = config.get("seed", {}).get("concept", "") if review_mode == "generate" else ""

    if review_mode == "upload":
        concept_label = "Optional review context"
        concept_placeholder = "e.g. judge this like a TikTok ad for a finance app aimed at freelancers"
        concept_help = "Optional. Use this if you want to give raters a little context about the audience or angle."
    elif review_mode == "hybrid":
        concept_label = "Optional context or generation brief"
        concept_placeholder = "Leave blank to only review your uploads, or add a brief to also generate new image creatives"
        concept_help = "Optional. Use this to guide raters, or to trigger image generation in hybrid mode."
    else:
        concept_label = "Concept or creative brief"
        concept_placeholder = "e.g. a founder using a budgeting app on a crowded subway"
        concept_help = "Needed when PromptELO should generate new creatives."

    concept = st.text_input(
        concept_label,
        value=concept_default,
        placeholder=concept_placeholder,
        help=concept_help,
    )
    generation_enabled = _generation_enabled(review_mode, creative_type, concept)

    if generation_enabled:
        col1, col2, col3 = st.columns(3)
        with col1:
            num_rounds = st.number_input(
                "Rounds",
                min_value=1,
                max_value=10,
                value=config.get("evolution", {}).get("num_rounds", 3),
                help="Each round runs head-to-head comparisons and keeps the best creatives.",
            )
        with col2:
            num_variants = st.number_input(
                "Initial generated variants",
                min_value=1,
                max_value=20,
                value=config.get("seed", {}).get("num_initial_variants", 6),
                help="How many fresh AI-generated creatives to start with.",
            )
        with col3:
            top_k = st.number_input(
                "Survivors per round",
                min_value=1,
                max_value=20,
                value=config.get("evolution", {}).get("top_k", 3),
                help="How many creatives stay alive after each tournament round.",
            )
    else:
        review_pool_size = max(1, _review_pool_size(uploaded_files, source_urls))
        top_k_default = min(config.get("evolution", {}).get("top_k", 3), review_pool_size)
        top_k = st.number_input(
            "Top creatives to score in depth",
            min_value=1,
            max_value=review_pool_size,
            value=max(1, top_k_default),
            help="After the first compare pass, only these top creatives move on to final scoring and written feedback.",
        )
        num_rounds = 1
        num_variants = config.get("seed", {}).get("num_initial_variants", 6)

    st.subheader("Audience")
    audience_col1, audience_col2 = st.columns(2)
    with audience_col1:
        language_codes = st.text_input(
            "Language codes",
            value=",".join(config["project"]["audience"].get("language_filter", ["en"])),
            help="Comma-separated, for example `en` or `en,de`.",
        )
    with audience_col2:
        country_codes = st.text_input(
            "Country codes",
            value=",".join(config["project"]["audience"].get("country_filter", [])),
            help="Optional. Use ISO country codes like `US` or `DE,AT,CH`.",
        )

    use_quality_filter = st.checkbox(
        "Use higher-quality Rapidata workers",
        value=False,
        help="This adds a worker score filter. It can improve signal quality but may reduce speed.",
    )
    min_user_score = st.slider(
        "Minimum worker score",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        disabled=not use_quality_filter,
    )

    preview_orders = st.checkbox(
        "Open Rapidata preview before collecting responses",
        value=config["project"]["rapidata"].get("preview_orders", True),
    )
    dry_run = st.checkbox("Dry run (skip Rapidata spend)", value=False)

    disabled_reason = _launch_disabled_reason(
        review_mode,
        creative_type,
        concept,
        uploaded_files,
        source_urls,
    )
    if disabled_reason:
        st.info(disabled_reason)

    if st.button("Launch Run", type="primary", disabled=disabled_reason is not None):
        run_id = uuid.uuid4().hex[:8]
        run_dir = os.path.join(RUNS_DIR, run_id)
        os.makedirs(run_dir, exist_ok=True)

        config["project"]["review_mode"] = review_mode
        config["project"]["creative_type"] = creative_type
        config["project"]["evaluation_goal"] = evaluation_goal
        config["project"]["audience"]["language_filter"] = [
            code.strip() for code in language_codes.split(",") if code.strip()
        ]
        config["project"]["audience"]["country_filter"] = [
            code.strip().upper() for code in country_codes.split(",") if code.strip()
        ]
        config["project"]["audience"]["user_score_min"] = min_user_score if use_quality_filter else None
        config["project"]["audience"]["user_score_max"] = 1.0 if use_quality_filter else None
        config["project"]["rapidata"]["preview_orders"] = preview_orders
        config["seed"]["concept"] = concept.strip()
        config["seed"]["num_initial_variants"] = int(num_variants)
        config["evolution"]["num_rounds"] = int(num_rounds)
        config["evolution"]["top_k"] = int(top_k)
        config["inputs"]["uploaded_creatives"] = _save_uploaded_files(run_dir, uploaded_files, creative_type)
        config["inputs"]["source_urls"] = source_urls

        run_config_path = os.path.join(run_dir, "run_config.yaml")
        with open(run_config_path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        cmd = [
            sys.executable,
            "-m",
            "src.main",
            "--config",
            run_config_path,
            "--run-id",
            run_id,
            "--rounds",
            str(num_rounds),
        ]
        if dry_run:
            cmd.append("--dry-run")

        subprocess.Popen(cmd, cwd=PROJECT_ROOT)

        st.success(f"Run launched: `{run_id}`")
        st.code(" ".join(cmd))
        st.query_params["run_id"] = run_id

    st.divider()
    st.header("Previous Runs")
    runs = _list_runs()
    if not runs:
        st.info("No runs yet. Launch one above.")
        return

    for run in runs:
        total = run["total_rounds"]
        done = run["rounds"]
        is_complete = isinstance(total, int) and done >= total and run["has_likert"] and run["has_feedback"]
        status = "Complete" if is_complete else "In progress..."

        col_info, col_action = st.columns([4, 1])
        with col_info:
            st.markdown(
                f"**`{run['run_id']}`** — {run['concept']}  \n"
                f"Mode: {run['mode']} | Goal: {run['goal']} | Rounds: {done}/{total} | "
                f"Creatives: {run['creatives']} | {status}"
            )
        with col_action:
            if st.button("View", key=f"view_{run['run_id']}"):
                st.query_params["run_id"] = run["run_id"]
                st.rerun()
        st.divider()


def page_results(run_id: str) -> None:
    """Results dashboard for a specific run."""
    state = _load_run(run_id)
    if state is None:
        st.error(f"Run `{run_id}` not found.")
        if st.button("Back to start"):
            st.query_params.clear()
            st.rerun()
        return

    if st.sidebar.button("Back to all runs"):
        st.query_params.clear()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.markdown(f"**Run:** `{run_id}`")
    st.sidebar.markdown(f"**Concept:** {state.concept}")
    st.sidebar.markdown(f"**Mode:** {state.config.get('project', {}).get('review_mode', 'generate')}")
    st.sidebar.markdown(f"**Goal:** {state.config.get('project', {}).get('evaluation_goal', 'scroll_stop')}")
    expected_rounds = state.config.get("evolution", {}).get("num_rounds", "?")
    st.sidebar.markdown(f"**Rounds:** {len(state.rounds)}/{expected_rounds}")
    st.sidebar.markdown(f"**Creatives:** {len(state.creatives) or len(state.variants)}")

    is_complete = (
        isinstance(expected_rounds, int)
        and len(state.rounds) >= expected_rounds
        and bool(state.final_likert)
        and bool(state.free_text)
    )
    if not is_complete:
        st.sidebar.warning("Run in progress...")
        if st.sidebar.button("Refresh"):
            st.rerun()

    st.title(f"Results: {state.concept}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Leaderboard", "Evolution", "Lineage", "Matches", "Feedback"
    ])

    with tab1:
        panel_leaderboard(state)
    with tab2:
        panel_evolution_chart(state)
    with tab3:
        panel_lineage_tree(state)
    with tab4:
        panel_match_explorer(state)
    with tab5:
        panel_feedback(state)


def panel_leaderboard(state: RunState) -> None:
    entries = []
    creative_ids = list(state.creatives.keys() or state.variants.keys())
    for creative_id in creative_ids:
        likert = state.final_likert.get(creative_id)
        win_rate = None
        for round_state in reversed(state.rounds):
            if creative_id in round_state.win_rates:
                win_rate = round_state.win_rates[creative_id]
                break

        participated = any(creative_id in round_state.variant_ids for round_state in state.rounds) or not state.rounds
        if not participated:
            continue

        entries.append({
            "id": creative_id,
            "label": _creative_label(state, creative_id),
            "generation": _creative_generation(state, creative_id),
            "source": _creative_source(state, creative_id),
            "win_rate": win_rate,
            "likert": likert.weighted_score if likert else None,
            "asset_ref": _creative_asset_ref(state, creative_id),
        })

    if not entries:
        st.info("No results yet.")
        return

    entries.sort(key=lambda e: (e["likert"] or 0, e["win_rate"] or 0), reverse=True)

    for rank, entry in enumerate(entries, 1):
        col_img, col_info = st.columns([1, 3])
        with col_img:
            if entry["asset_ref"]:
                _render_creative_preview(state, entry["id"], width=200)
            else:
                st.markdown("*No asset*")
        with col_info:
            wr = f"{entry['win_rate']:.1%}" if entry["win_rate"] is not None else "—"
            lk = f"{entry['likert']:.2f}/5" if entry["likert"] is not None else "—"
            medal = {1: "1st", 2: "2nd", 3: "3rd"}.get(rank, f"#{rank}")

            st.markdown(f"### {medal}")
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Win Rate", wr)
            mc2.metric("Likert", lk)
            mc3.metric("Type", entry["source"])
            st.caption(f"Generation: {entry['generation']}")
            st.markdown(f"*{entry['label']}*")
        st.divider()


def panel_evolution_chart(state: RunState) -> None:
    if not state.rounds:
        st.info("No rounds completed yet.")
        return

    data = []
    for round_state in state.rounds:
        for creative_id, win_rate in round_state.win_rates.items():
            data.append({
                "Round": round_state.round_num + 1,
                "Win Rate": win_rate,
                "Generation": f"Gen {_creative_generation(state, creative_id)}",
                "Creative": creative_id,
                "Label": _creative_label(state, creative_id)[:60],
            })

    if not data:
        st.info("No win rate data available.")
        return

    fig = px.line(
        data,
        x="Round",
        y="Win Rate",
        color="Generation",
        hover_data=["Creative", "Label"],
        markers=True,
    )
    fig.update_layout(
        xaxis=dict(dtick=1),
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)


def panel_lineage_tree(state: RunState) -> None:
    if len(state.creatives) < 2:
        st.info("Not enough creatives to show lineage.")
        return

    ids = ["root"]
    parents = [""]
    labels = [state.concept]
    values = [0]

    for creative_id, creative in state.creatives.items():
        ids.append(creative_id)
        parent = creative.parent_id if creative.parent_id and creative.parent_id in state.creatives else "root"
        parents.append(parent)
        labels.append(f"G{creative.generation}: {_creative_label(state, creative_id)[:40]}...")

        likert = state.final_likert.get(creative_id)
        values.append(max(likert.weighted_score, 0.1) if likert else 1)

    fig = go.Figure(go.Treemap(
        ids=ids,
        labels=labels,
        parents=parents,
        values=values,
        textinfo="label",
        hovertemplate="<b>%{label}</b><br>Score: %{value:.2f}<extra></extra>",
    ))
    fig.update_layout(height=500, margin=dict(t=30, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)


def panel_match_explorer(state: RunState) -> None:
    if not state.rounds:
        st.info("No rounds completed yet.")
        return

    round_options = [f"Round {round_state.round_num + 1}" for round_state in state.rounds]
    selected_round = st.selectbox("Select round", round_options)
    round_idx = round_options.index(selected_round)
    round_state = state.rounds[round_idx]

    if not round_state.match_results:
        st.info("No match results for this round.")
        return

    match_labels = [
        f"{match.winner_id} vs {match.loser_id} ({match.win_margin:.0%})"
        for match in round_state.match_results
    ]
    selected_match = st.selectbox("Select matchup", match_labels)
    match = round_state.match_results[match_labels.index(selected_match)]

    col_a, col_b = st.columns(2)

    def _show_side(col, creative_id: str, label: str):
        with col:
            st.markdown(f"**{label}**")
            asset_ref = _creative_asset_ref(state, creative_id)
            if asset_ref:
                _render_creative_preview(state, creative_id)
            st.caption(_creative_label(state, creative_id))

    _show_side(col_a, match.winner_id, "Winner")
    _show_side(col_b, match.loser_id, "Loser")

    fig = go.Figure(go.Bar(
        x=["Winner", "Loser"],
        y=[match.win_margin, 1 - match.win_margin],
        text=[f"{match.win_margin:.0%}", f"{1 - match.win_margin:.0%}"],
        textposition="auto",
        marker_color=["#2ecc71", "#e74c3c"],
    ))
    fig.update_layout(
        yaxis_title="Vote Share",
        height=300,
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def panel_feedback(state: RunState) -> None:
    if not state.free_text:
        st.info("No feedback collected yet.")
        return

    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt

        has_wordcloud = True
    except ImportError:
        has_wordcloud = False

    for creative_id, responses in state.free_text.items():
        likert = state.final_likert.get(creative_id)

        st.subheader(f"Creative {creative_id}")
        st.caption(_creative_label(state, creative_id))

        col_img, col_wc = st.columns(2)
        with col_img:
            asset_ref = _creative_asset_ref(state, creative_id)
            if asset_ref:
                _render_creative_preview(state, creative_id)
            if likert:
                st.metric("Likert Score", f"{likert.weighted_score:.2f}/5")

        with col_wc:
            if has_wordcloud and responses:
                all_text = " ".join(responses)
                wc = WordCloud(width=400, height=300, background_color="white").generate(all_text)
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)

        with st.expander(f"All responses ({len(responses)})"):
            for idx, response in enumerate(responses, 1):
                st.markdown(f"**{idx}.** {response}")

        st.divider()


def main() -> None:
    st.set_page_config(page_title="PromptELO", layout="wide", page_icon="🎯")

    run_id = st.query_params.get("run_id")
    if run_id:
        page_results(run_id)
    else:
        page_start()


if __name__ == "__main__":
    main()
