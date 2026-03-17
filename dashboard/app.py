"""PromptELO Dashboard — Streamlit app for exploring run results."""

from __future__ import annotations

import argparse
import os
import sys

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.state import load_state, RunState


def get_run_id() -> str:
    """Get run ID from query params or CLI args."""
    # Try streamlit query params first
    params = st.query_params
    if "run_id" in params:
        return params["run_id"]

    # Try CLI args (passed after --)
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=str, default=None)
    args, _ = parser.parse_known_args()
    if args.run_id:
        return args.run_id

    # List available runs
    runs_dir = "runs"
    if os.path.exists(runs_dir):
        runs = sorted(os.listdir(runs_dir), reverse=True)
        runs = [r for r in runs if os.path.isfile(os.path.join(runs_dir, r, "state.json"))]
        if runs:
            return runs[0]  # Most recent

    return None


def load_run_state(run_id: str) -> RunState:
    run_dir = os.path.join("runs", run_id)
    return load_state(run_dir)


def panel_leaderboard(state: RunState) -> None:
    """Panel 1: Leaderboard table with images."""
    st.header("Leaderboard")

    entries = []
    for vid, variant in state.variants.items():
        likert = state.final_likert.get(vid)
        win_rate = None
        for rnd in reversed(state.rounds):
            if vid in rnd.win_rates:
                win_rate = rnd.win_rates[vid]
                break

        # Only show variants that participated in at least one round
        participated = any(vid in r.variant_ids for r in state.rounds)
        if not participated:
            continue

        entries.append({
            "id": vid,
            "prompt": variant.text,
            "generation": variant.generation,
            "win_rate": win_rate,
            "likert": likert.weighted_score if likert else None,
            "image_path": state.images[vid].local_path if vid in state.images else None,
        })

    entries.sort(key=lambda e: (e["likert"] or 0, e["win_rate"] or 0), reverse=True)

    for rank, entry in enumerate(entries, 1):
        col_img, col_info = st.columns([1, 3])
        with col_img:
            if entry["image_path"] and os.path.exists(entry["image_path"]):
                st.image(entry["image_path"], width=150)
            else:
                st.write("No image")
        with col_info:
            wr = f"{entry['win_rate']:.2f}" if entry['win_rate'] is not None else "N/A"
            lk = f"{entry['likert']:.2f}" if entry['likert'] is not None else "N/A"
            gen_colors = ["blue", "green", "orange", "red", "purple"]
            gen_color = gen_colors[entry["generation"] % len(gen_colors)]
            st.markdown(
                f"**#{rank}** | "
                f"Gen :{gen_color}[{entry['generation']}] | "
                f"Win Rate: **{wr}** | Likert: **{lk}**"
            )
            st.caption(entry["prompt"])
        st.divider()


def panel_evolution_chart(state: RunState) -> None:
    """Panel 2: Evolution chart — win rate over rounds by generation."""
    st.header("Evolution Progress")

    if not state.rounds:
        st.info("No rounds completed yet.")
        return

    data = []
    for rnd in state.rounds:
        for vid, wr in rnd.win_rates.items():
            variant = state.variants.get(vid)
            if variant:
                data.append({
                    "Round": rnd.round_num + 1,
                    "Win Rate": wr,
                    "Generation": f"Gen {variant.generation}",
                    "Variant": vid,
                    "Prompt": variant.text[:50],
                })

    if not data:
        st.info("No win rate data available.")
        return

    fig = px.line(
        data,
        x="Round",
        y="Win Rate",
        color="Generation",
        hover_data=["Variant", "Prompt"],
        markers=True,
        title="Win Rate Across Rounds",
    )
    fig.update_layout(xaxis=dict(dtick=1))
    st.plotly_chart(fig, use_container_width=True)


def panel_lineage_tree(state: RunState) -> None:
    """Panel 3: Lineage treemap showing parent-child relationships."""
    st.header("Prompt Lineage")

    if len(state.variants) < 2:
        st.info("Not enough variants to show lineage.")
        return

    ids = []
    parents = []
    labels = []
    values = []

    # Add root node
    ids.append("root")
    parents.append("")
    labels.append(state.concept)
    values.append(0)

    for vid, variant in state.variants.items():
        ids.append(vid)
        parent = variant.parent_id if variant.parent_id and variant.parent_id in state.variants else "root"
        parents.append(parent)
        labels.append(f"G{variant.generation}: {variant.text[:40]}...")

        # Size by Likert score (clamped to positive) or 1
        likert = state.final_likert.get(vid)
        values.append(max(likert.weighted_score, 0.1) if likert else 1)

    fig = go.Figure(go.Treemap(
        ids=ids,
        labels=labels,
        parents=parents,
        values=values,
        textinfo="label",
        hovertemplate="<b>%{label}</b><br>Score: %{value:.2f}<extra></extra>",
    ))
    fig.update_layout(title="Prompt Lineage Tree", height=500)
    st.plotly_chart(fig, use_container_width=True)


def panel_match_explorer(state: RunState) -> None:
    """Panel 4: Explore individual matchups."""
    st.header("Match Explorer")

    if not state.rounds:
        st.info("No rounds completed yet.")
        return

    round_options = [f"Round {r.round_num + 1}" for r in state.rounds]
    selected_round = st.selectbox("Select round", round_options)
    round_idx = round_options.index(selected_round)
    rnd = state.rounds[round_idx]

    if not rnd.match_results:
        st.info("No match results for this round.")
        return

    match_labels = [
        f"{m.winner_id} vs {m.loser_id} (margin: {m.win_margin:.2f})"
        for m in rnd.match_results
    ]
    selected_match = st.selectbox("Select matchup", match_labels)
    match_idx = match_labels.index(selected_match)
    match = rnd.match_results[match_idx]

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"Winner: {match.winner_id}")
        if match.winner_id in state.images:
            img_path = state.images[match.winner_id].local_path
            if os.path.exists(img_path):
                st.image(img_path)
        if match.winner_id in state.variants:
            st.caption(state.variants[match.winner_id].text)

    with col_b:
        st.subheader(f"Loser: {match.loser_id}")
        if match.loser_id in state.images:
            img_path = state.images[match.loser_id].local_path
            if os.path.exists(img_path):
                st.image(img_path)
        if match.loser_id in state.variants:
            st.caption(state.variants[match.loser_id].text)

    # Vote distribution bar
    fig = go.Figure(go.Bar(
        x=[match.winner_id, match.loser_id],
        y=[match.win_margin, 1 - match.win_margin],
        marker_color=["#2ecc71", "#e74c3c"],
    ))
    fig.update_layout(title="Vote Distribution", yaxis_title="Score Ratio")
    st.plotly_chart(fig, use_container_width=True)


def panel_feedback(state: RunState) -> None:
    """Panel 5: Free-text feedback with word clouds."""
    st.header("Qualitative Feedback")

    if not state.free_text:
        st.info("No feedback collected yet.")
        return

    try:
        from wordcloud import WordCloud
        import matplotlib.pyplot as plt
        has_wordcloud = True
    except ImportError:
        has_wordcloud = False

    for vid, responses in state.free_text.items():
        variant = state.variants.get(vid)
        likert = state.final_likert.get(vid)

        st.subheader(f"Variant {vid}")
        if variant:
            st.caption(variant.text)
        if likert:
            st.metric("Likert Score", f"{likert.weighted_score:.2f}")

        col_img, col_wc = st.columns(2)
        with col_img:
            if vid in state.images and os.path.exists(state.images[vid].local_path):
                st.image(state.images[vid].local_path)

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
            for i, resp in enumerate(responses, 1):
                st.markdown(f"**{i}.** {resp}")

        st.divider()


def main() -> None:
    st.set_page_config(page_title="PromptELO Dashboard", layout="wide")
    st.title("PromptELO Dashboard")

    run_id = get_run_id()
    if not run_id:
        st.error("No run found. Specify --run-id or add ?run_id=... to the URL.")
        return

    st.sidebar.markdown(f"**Run ID:** `{run_id}`")

    try:
        state = load_run_state(run_id)
    except FileNotFoundError:
        st.error(f"Run `{run_id}` not found in runs/ directory.")
        return

    st.sidebar.markdown(f"**Concept:** {state.concept}")
    expected_rounds = state.config.get("evolution", {}).get("num_rounds", "?")
    st.sidebar.markdown(f"**Rounds:** {len(state.rounds)}/{expected_rounds}")
    st.sidebar.markdown(f"**Variants:** {len(state.variants)}")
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


if __name__ == "__main__":
    main()
