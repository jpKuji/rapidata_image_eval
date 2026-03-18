"""Helpers for ingesting uploaded and linked creative assets."""

from __future__ import annotations

import logging
import os
from urllib.parse import urlparse

from src.utils import retry_call

logger = logging.getLogger("promptelo")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}


def is_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def is_video_creative_type(creative_type: str) -> bool:
    return creative_type.startswith("video")


def infer_creative_type(reference: str, fallback: str = "image") -> str:
    extension = os.path.splitext(urlparse(reference).path)[1].lower()
    suffix = "_with_text" if fallback.endswith("_with_text") else ""

    if extension in VIDEO_EXTENSIONS:
        return f"video{suffix}"
    if extension in IMAGE_EXTENSIONS:
        return f"image{suffix}"
    return fallback


def is_video_reference(reference: str, fallback: str = "video") -> bool:
    return is_video_creative_type(infer_creative_type(reference, fallback=fallback))


def resolve_source_url(source: dict, run_dir: str) -> dict:
    """Download a public social-media URL into this run and return creative fields."""
    creative_id = source["creative_id"]
    url = source["url"]
    fallback_type = source.get("creative_type", "video")
    imports_dir = os.path.join(run_dir, "imports")
    os.makedirs(imports_dir, exist_ok=True)

    try:
        from yt_dlp import YoutubeDL
    except ImportError as exc:  # pragma: no cover - exercised in runtime, not tests
        raise RuntimeError(
            "yt-dlp is required for source_urls. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    outtmpl = os.path.join(imports_dir, f"{creative_id}.%(ext)s")
    options = {
        "outtmpl": outtmpl,
        "format": "best[ext=mp4]/best",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "restrictfilenames": True,
        "noprogress": True,
    }

    with YoutubeDL(options) as ydl:
        try:
            info = retry_call(
                f"Import social video {url}",
                lambda: ydl.extract_info(url, download=True),
                attempts=2,
                delay_seconds=1.5,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Could not import source URL {url}. Public TikTok/Instagram/YouTube video URLs usually work, "
                f"but private, expired, region-blocked, or platform-blocked links can fail."
            ) from exc

        if isinstance(info, dict) and info.get("entries"):
            entries = [entry for entry in info["entries"] if entry]
            if not entries:
                raise RuntimeError(f"No downloadable media found at {url}")
            info = entries[0]

        downloads = info.get("requested_downloads") or []
        asset_path = None
        if downloads:
            asset_path = downloads[0].get("filepath") or downloads[0].get("_filename")
        if not asset_path:
            asset_path = ydl.prepare_filename(info)
        if not asset_path or not os.path.exists(asset_path):
            raise RuntimeError(f"Downloaded media is missing for {url}")

    creative_type = infer_creative_type(asset_path, fallback=fallback_type)
    title = source.get("title") or info.get("title") or url

    return {
        "creative_id": creative_id,
        "asset_path": asset_path,
        "title": title,
        "creative_type": creative_type,
        "metadata": {
            "original_url": url,
            "source_platform": (urlparse(url).hostname or "").lower(),
            "uploader": str(info.get("uploader") or info.get("channel") or ""),
            "webpage_url": str(info.get("webpage_url") or url),
        },
    }
