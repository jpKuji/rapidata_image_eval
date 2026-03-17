"""Utility functions for PromptELO."""

from __future__ import annotations

import logging
import os

import httpx
import yaml
from dotenv import load_dotenv


def setup_logging(run_id: str, run_dir: str) -> logging.Logger:
    """Set up logging with console (INFO) and file (DEBUG) handlers."""
    os.makedirs(run_dir, exist_ok=True)

    logger = logging.getLogger(f"promptelo.{run_id}")
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(console)

        file_handler = logging.FileHandler(os.path.join(run_dir, "run.log"))
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(file_handler)

    return logger


def download_image(url: str, dest_path: str) -> str:
    """Download an image from URL to local path. Returns dest_path."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    with httpx.Client(timeout=60) as client:
        resp = client.get(url)
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            f.write(resp.content)
    return dest_path


def load_config(path: str) -> dict:
    """Load YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)


def ensure_env_vars(*keys: str) -> None:
    """Ensure required environment variables are set. Loads .env first."""
    load_dotenv()
    missing = [k for k in keys if not os.environ.get(k)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}. "
            f"Set them in .env or your shell environment."
        )
