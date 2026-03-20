"""Tests for the background worker queue selection."""

from src.state import RunLifecycleStatus, RunState, save_state
from src.worker import pick_next_run


def test_pick_next_run_returns_oldest_queued_run(tmp_path):
    first = RunState(
        run_id="run-oldest",
        config={},
        concept="first",
        lifecycle_status=RunLifecycleStatus.QUEUED,
        requested_at="2026-03-20T10:00:00+00:00",
    )
    second = RunState(
        run_id="run-newer",
        config={},
        concept="second",
        lifecycle_status=RunLifecycleStatus.QUEUED,
        requested_at="2026-03-20T10:05:00+00:00",
    )
    running = RunState(
        run_id="run-running",
        config={},
        concept="running",
        lifecycle_status=RunLifecycleStatus.RUNNING,
        requested_at="2026-03-20T09:00:00+00:00",
    )

    save_state(first, str(tmp_path / first.run_id))
    save_state(second, str(tmp_path / second.run_id))
    save_state(running, str(tmp_path / running.run_id))

    assert pick_next_run(str(tmp_path)) == "run-oldest"
