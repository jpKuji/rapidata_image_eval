"""Tests for scoring and survivor selection."""

import pytest

from src.scoring import compute_win_rates, select_survivors
from src.state import MatchResult


# --- compute_win_rates ---


def test_compute_win_rates_basic():
    """Test basic win rate computation with 3-way round robin."""
    results = [
        MatchResult(winner_id="a", loser_id="b", win_margin=0.7),
        MatchResult(winner_id="a", loser_id="c", win_margin=0.6),
        MatchResult(winner_id="b", loser_id="c", win_margin=0.8),
    ]
    rates = compute_win_rates(results, ["a", "b", "c"])

    # a: wins 0.7 + 0.6 = 1.3, played 2 => 0.65
    assert abs(rates["a"] - 0.65) < 1e-6
    # b: wins 0.3 (loss to a) + 0.8 = 1.1, played 2 => 0.55
    assert abs(rates["b"] - 0.55) < 1e-6
    # c: wins 0.4 (loss to a) + 0.2 (loss to b) = 0.6, played 2 => 0.3
    assert abs(rates["c"] - 0.30) < 1e-6


def test_compute_win_rates_no_matches():
    """Variants with no matches get 0.0 win rate."""
    rates = compute_win_rates([], ["a", "b"])
    assert rates["a"] == 0.0
    assert rates["b"] == 0.0


def test_compute_win_rates_ignores_unknown_ids():
    """Match results with IDs not in variant_ids are ignored for those IDs."""
    results = [
        MatchResult(winner_id="a", loser_id="x", win_margin=0.9),
    ]
    rates = compute_win_rates(results, ["a", "b"])
    assert rates["a"] == 0.9
    assert rates["b"] == 0.0


def test_compute_win_rates_decisive_win():
    """Win margin of 1.0 means total victory; loser gets 0."""
    results = [
        MatchResult(winner_id="a", loser_id="b", win_margin=1.0),
    ]
    rates = compute_win_rates(results, ["a", "b"])
    assert rates["a"] == 1.0
    assert rates["b"] == 0.0


def test_compute_win_rates_even_split():
    """Win margin of 0.5 means a tie (both get 0.5)."""
    results = [
        MatchResult(winner_id="a", loser_id="b", win_margin=0.5),
    ]
    rates = compute_win_rates(results, ["a", "b"])
    assert abs(rates["a"] - 0.5) < 1e-6
    assert abs(rates["b"] - 0.5) < 1e-6


def test_compute_win_rates_single_variant():
    """A single variant with no matches gets 0.0."""
    rates = compute_win_rates([], ["only"])
    assert rates["only"] == 0.0


def test_compute_win_rates_many_matches():
    """Multiple matches aggregate correctly."""
    results = [
        MatchResult(winner_id="a", loser_id="b", win_margin=0.6),
        MatchResult(winner_id="a", loser_id="c", win_margin=0.7),
        MatchResult(winner_id="a", loser_id="d", win_margin=0.8),
    ]
    rates = compute_win_rates(results, ["a", "b", "c", "d"])
    # a: (0.6 + 0.7 + 0.8) / 3 = 0.7
    assert abs(rates["a"] - 0.7) < 1e-6
    # b: 0.4 / 1 = 0.4
    assert abs(rates["b"] - 0.4) < 1e-6


def test_compute_win_rates_symmetry():
    """Win rates sum correctly across all participants in a match."""
    results = [
        MatchResult(winner_id="a", loser_id="b", win_margin=0.65),
    ]
    rates = compute_win_rates(results, ["a", "b"])
    # Winner gets margin, loser gets 1-margin; both played 1 match
    assert abs(rates["a"] + rates["b"] - 1.0) < 1e-6


# --- select_survivors ---


def test_select_survivors():
    """Test top-K selection by win rate."""
    rates = {"a": 0.8, "b": 0.3, "c": 0.6, "d": 0.9}
    survivors = select_survivors(rates, 2)
    assert survivors == ["d", "a"]


def test_select_survivors_all():
    """Selecting more than available returns all, sorted."""
    rates = {"a": 0.5, "b": 0.7}
    survivors = select_survivors(rates, 3)
    assert survivors == ["b", "a"]


def test_select_survivors_one():
    """Selecting top-1 returns the best."""
    rates = {"x": 0.1, "y": 0.9, "z": 0.5}
    assert select_survivors(rates, 1) == ["y"]


def test_select_survivors_zero():
    """Selecting top-0 returns empty list."""
    rates = {"a": 0.5, "b": 0.7}
    assert select_survivors(rates, 0) == []


def test_select_survivors_equal_rates():
    """With equal rates, all are selected (order is stable per dict iteration)."""
    rates = {"a": 0.5, "b": 0.5, "c": 0.5}
    survivors = select_survivors(rates, 2)
    assert len(survivors) == 2
    # All have equal rate, so any 2 is valid
    assert set(survivors).issubset({"a", "b", "c"})
