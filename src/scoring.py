"""Scoring and survivor selection for PromptELO tournaments."""

from __future__ import annotations

from src.state import MatchResult


def compute_win_rates(match_results: list[MatchResult], variant_ids: list[str]) -> dict[str, float]:
    """Compute win rates from match results using weighted wins/losses.

    Each match contributes `win_margin` to the winner and `1 - win_margin` to the loser.
    Win rate = total weighted wins / total matches played.
    """
    wins: dict[str, float] = {vid: 0.0 for vid in variant_ids}
    matches_played: dict[str, int] = {vid: 0 for vid in variant_ids}

    for result in match_results:
        if result.winner_id in wins:
            wins[result.winner_id] += result.win_margin
            matches_played[result.winner_id] += 1
        if result.loser_id in wins:
            wins[result.loser_id] += (1.0 - result.win_margin)
            matches_played[result.loser_id] += 1

    win_rates = {}
    for vid in variant_ids:
        if matches_played[vid] > 0:
            win_rates[vid] = wins[vid] / matches_played[vid]
        else:
            win_rates[vid] = 0.0

    return win_rates


def select_survivors(win_rates: dict[str, float], top_k: int) -> list[str]:
    """Select top-K variant IDs by win rate (descending)."""
    sorted_ids = sorted(win_rates.keys(), key=lambda vid: win_rates[vid], reverse=True)
    return sorted_ids[:top_k]
