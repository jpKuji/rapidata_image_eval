"""PromptELO Dashboard — Streamlit app for launching runs and exploring results."""

from __future__ import annotations

import os
import subprocess
import sys

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")

from src.state import load_state, RunState
from src.utils import load_config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _list_runs() -> list[dict]:
    """List available runs with basic metadata, most recent first."""
    if not os.path.exists(RUNS_DIR):
        return []
    entries = []
    for name in sorted(os.listdir(RUNS_DIR), reverse=True):
        state_path = os.path.join(RUNS_DIR, name, "state.json")
        if os.path.isfile(state_path):
            try:
                state = load_state(os.path.join(RUNS_DIR, name))
                entries.append({
                    "run_id": state.run_id,
                    "concept": state.concept,
                    "rounds": len(state.rounds),
                    "total_rounds": state.config.get("evolution", {}).get("num_rounds", "?"),
                    "variants": len(state.variants),
                    "has_likert": bool(state.final_likert),
                    "has_feedback": bool(state.free_text),
                })
            except Exception:
                continue
    return entries


def _load_run(run_id: str) -> RunState | None:
    """Load a run state, return None on failure."""
    try:
        return load_state(os.path.join(RUNS_DIR, run_id))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Page: Start / New Run
# ---------------------------------------------------------------------------


def page_start() -> None:
    """Landing page — describe an image concept and launch a new run."""
    st.title("PromptELO")
    st.markdown("**Evolve the perfect image prompt through human feedback.**")
    st.markdown(
        "Describe what you want to see. PromptELO will generate diverse prompt variants, "
        "render them with Grok Imagine, have real humans compare the images, "
        "and evolve the prompts over multiple rounds until the best one emerges."
    )

    st.divider()

    # --- New Run ---
    st.header("New Run")
    config_path = os.path.join(PROJECT_ROOT, "config.yaml")
    try:
        config = load_config(config_path)
    except Exception:
        config = {}

    concept = st.text_input(
        "What image do you want to create?",
        value=config.get("seed", {}).get("concept", ""),
        placeholder="e.g. a cozy coffee shop in winter",
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        num_rounds = st.number_input(
            "Rounds", min_value=1, max_value=10,
            value=config.get("evolution", {}).get("num_rounds", 3),
        )
    with col2:
        num_variants = st.number_input(
            "Initial variants", min_value=2, max_value=20,
            value=config.get("seed", {}).get("num_initial_variants", 6),
        )
    with col3:
        top_k = st.number_input(
            "Survivors per round", min_value=1, max_value=10,
            value=config.get("evolution", {}).get("top_k", 3),
        )

    dry_run = st.checkbox("Dry run (no Rapidata spend)", value=False)

    if st.button("Launch Run", type="primary", disabled=not concept.strip()):
        cmd = [
            sys.executable, "-m", "src.main",
            "--config", config_path,
            "--rounds", str(num_rounds),
        ]
        if dry_run:
            cmd.append("--dry-run")

        # Write a temp config override with the user's concept and variant count
        import yaml
        config["seed"]["concept"] = concept.strip()
        config["seed"]["num_initial_variants"] = num_variants
        config["evolution"]["num_rounds"] = num_rounds
        config["evolution"]["top_k"] = top_k
        override_path = os.path.join(PROJECT_ROOT, ".config_override.yaml")
        with open(override_path, "w") as f:
            yaml.dump(config, f)
        cmd[cmd.index(config_path)] = override_path

        st.info(f"Starting run: **{concept}** ({num_rounds} rounds, {num_variants} variants)")
        st.code(" ".join(cmd))
        subprocess.Popen(cmd, cwd=PROJECT_ROOT)
        st.success("Run launched in the background! Refresh this page to see progress.")

    # --- Previous Runs ---
    st.divider()
    st.header("Previous Runs")
    runs = _list_runs()
    if not runs:
        st.info("No runs yet. Launch one above!")
        return

    for run in runs:
        total = run["total_rounds"]
        done = run["rounds"]
        status = "Complete" if (isinstance(total, int) and done >= total and run["has_likert"]) else "In progress..."

        col_info, col_action = st.columns([4, 1])
        with col_info:
            st.markdown(
                f"**`{run['run_id']}`** — {run['concept']}  \n"
                f"Rounds: {done}/{total} | Variants: {run['variants']} | {status}"
            )
        with col_action:
            if st.button("View", key=f"view_{run['run_id']}"):
                st.query_params["run_id"] = run["run_id"]
                st.rerun()
        st.divider()


# ---------------------------------------------------------------------------
# Page: Run Results
# ---------------------------------------------------------------------------


def page_results(run_id: str) -> None:
    """Results dashboard for a specific run."""
    state = _load_run(run_id)
    if state is None:
        st.error(f"Run `{run_id}` not found.")
        if st.button("Back to start"):
            st.query_params.clear()
            st.rerun()
        return

    # Sidebar
    if st.sidebar.button("Back to all runs"):
        st.query_params.clear()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.markdown(f"**Run:** `{run_id}`")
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

    # Title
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


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def panel_leaderboard(state: RunState) -> None:
    """Leaderboard with images, win rates, and Likert scores."""
    entries = []
    for vid, variant in state.variants.items():
        likert = state.final_likert.get(vid)
        win_rate = None
        for rnd in reversed(state.rounds):
            if vid in rnd.win_rates:
                win_rate = rnd.win_rates[vid]
                break

        participated = any(vid in r.variant_ids for r in state.rounds)
        if not participated:
            continue

        image_path = None
        if vid in state.images:
            p = state.images[vid].local_path
            if os.path.isabs(p):
                image_path = p
            else:
                image_path = os.path.join(PROJECT_ROOT, p)

        entries.append({
            "id": vid,
            "prompt": variant.text,
            "generation": variant.generation,
            "win_rate": win_rate,
            "likert": likert.weighted_score if likert else None,
            "image_path": image_path,
        })

    if not entries:
        st.info("No results yet.")
        return

    entries.sort(key=lambda e: (e["likert"] or 0, e["win_rate"] or 0), reverse=True)

    for rank, entry in enumerate(entries, 1):
        col_img, col_info = st.columns([1, 3])
        with col_img:
            if entry["image_path"] and os.path.exists(entry["image_path"]):
                st.image(entry["image_path"], width=200)
            else:
                st.markdown("*No image*")
        with col_info:
            wr = f"{entry['win_rate']:.1%}" if entry['win_rate'] is not None else "—"
            lk = f"{entry['likert']:.2f}/5" if entry['likert'] is not None else "—"

            medal = {1: "1st", 2: "2nd", 3: "3rd"}.get(rank, f"#{rank}")
            st.markdown(f"### {medal}")

            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Win Rate", wr)
            mc2.metric("Likert", lk)
            mc3.metric("Generation", entry["generation"])

            st.markdown(f"*{entry['prompt']}*")
        st.divider()


def panel_evolution_chart(state: RunState) -> None:
    """Win rate trends across rounds, colored by generation."""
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
    )
    fig.update_layout(
        xaxis=dict(dtick=1),
        yaxis=dict(range=[0, 1], tickformat=".0%"),
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)


def panel_lineage_tree(state: RunState) -> None:
    """Treemap showing prompt parent-child relationships."""
    if len(state.variants) < 2:
        st.info("Not enough variants to show lineage.")
        return

    ids = ["root"]
    parents = [""]
    labels = [state.concept]
    values = [0]

    for vid, variant in state.variants.items():
        ids.append(vid)
        parent = variant.parent_id if variant.parent_id and variant.parent_id in state.variants else "root"
        parents.append(parent)
        labels.append(f"G{variant.generation}: {variant.text[:40]}...")

        likert = state.final_likert.get(vid)
        values.append(max(likert.weighted_score, 0.1) if likert else 1)

    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values,
        textinfo="label",
        hovertemplate="<b>%{label}</b><br>Score: %{value:.2f}<extra></extra>",
    ))
    fig.update_layout(height=500, margin=dict(t=30, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)


def panel_match_explorer(state: RunState) -> None:
    """Side-by-side matchup explorer."""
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
        f"{m.winner_id} vs {m.loser_id} ({m.win_margin:.0%})"
        for m in rnd.match_results
    ]
    selected_match = st.selectbox("Select matchup", match_labels)
    match_idx = match_labels.index(selected_match)
    match = rnd.match_results[match_idx]

    col_a, col_b = st.columns(2)

    def _show_side(col, vid: str, label: str, color: str):
        with col:
            st.markdown(f"**{label}**")
            if vid in state.images:
                p = state.images[vid].local_path
                img_path = p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)
                if os.path.exists(img_path):
                    st.image(img_path)
            if vid in state.variants:
                st.caption(state.variants[vid].text)

    _show_side(col_a, match.winner_id, "Winner", "#2ecc71")
    _show_side(col_b, match.loser_id, "Loser", "#e74c3c")

    fig = go.Figure(go.Bar(
        x=["Winner", "Loser"],
        y=[match.win_margin, 1 - match.win_margin],
        text=[f"{match.win_margin:.0%}", f"{1 - match.win_margin:.0%}"],
        textposition="auto",
        marker_color=["#2ecc71", "#e74c3c"],
    ))
    fig.update_layout(
        yaxis_title="Vote Share", height=300,
        margin=dict(t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def panel_feedback(state: RunState) -> None:
    """Free-text feedback with word clouds."""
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

        col_img, col_wc = st.columns(2)
        with col_img:
            if vid in state.images:
                p = state.images[vid].local_path
                img_path = p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)
                if os.path.exists(img_path):
                    st.image(img_path)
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
            for i, resp in enumerate(responses, 1):
                st.markdown(f"**{i}.** {resp}")

        st.divider()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="PromptELO", layout="wide", page_icon="🎯")

    run_id = st.query_params.get("run_id")
    if run_id:
        page_results(run_id)
    else:
        page_start()


if __name__ == "__main__":
    main()
