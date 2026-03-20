"""Background worker that processes queued PromptELO runs."""

from __future__ import annotations

import argparse
import logging
import os
import time

from src.main import run_with_args
from src.state import RunLifecycleStatus, load_state
from src.utils import get_runs_dir

logger = logging.getLogger("promptelo.worker")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PromptELO background worker")
    parser.add_argument("--runs-dir", default=None, help="Directory containing run folders")
    parser.add_argument("--poll-interval", type=float, default=5.0, help="Seconds to wait between queue polls")
    parser.add_argument("--once", action="store_true", help="Process at most one queued run, then exit")
    parser.add_argument("--run-id", default=None, help="Run a specific run ID immediately")
    return parser.parse_args()


def _iter_run_ids(runs_dir: str) -> list[str]:
    if not os.path.isdir(runs_dir):
        return []
    return sorted(name for name in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, name)))


def pick_next_run(runs_dir: str) -> str | None:
    queued_runs: list[tuple[str, str]] = []
    for run_id in _iter_run_ids(runs_dir):
        run_dir = os.path.join(runs_dir, run_id)
        state_path = os.path.join(run_dir, "state.json")
        if not os.path.exists(state_path):
            continue

        try:
            state = load_state(run_dir)
        except Exception:  # noqa: BLE001 - worker should skip bad state files, not crash
            logger.exception("Could not load state for %s", run_id)
            continue

        if state.lifecycle_status != RunLifecycleStatus.QUEUED:
            continue

        sort_key = state.requested_at or state.updated_at or str(os.path.getmtime(state_path))
        queued_runs.append((sort_key, run_id))

    if not queued_runs:
        return None

    queued_runs.sort(key=lambda item: item[0])
    return queued_runs[0][1]


def process_run(run_id: str, runs_dir: str) -> None:
    run_dir = os.path.join(runs_dir, run_id)
    state = load_state(run_dir)
    args = argparse.Namespace(
        config="config.yaml",
        resume=run_id,
        run_id=None,
        rounds=None,
        dry_run=state.dry_run,
    )
    run_with_args(args)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    runs_dir = os.path.abspath(args.runs_dir or get_runs_dir())

    while True:
        run_id = args.run_id or pick_next_run(runs_dir)
        if not run_id:
            if args.once:
                return
            time.sleep(args.poll_interval)
            continue

        try:
            logger.info("Processing run %s", run_id)
            process_run(run_id, runs_dir)
        except Exception:  # noqa: BLE001 - run state is already updated by the runner
            logger.exception("Run %s failed", run_id)
        finally:
            if args.run_id or args.once:
                return


if __name__ == "__main__":
    main()
