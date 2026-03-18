"""Tests for creative ingestion helpers."""

import os
import sys
import tempfile
import types

from src.ingest import infer_creative_type, is_video_creative_type, is_video_reference, resolve_source_url


def test_infer_creative_type_detects_video():
    assert infer_creative_type("https://example.com/clip.mp4", fallback="image") == "video"
    assert infer_creative_type("/tmp/clip.mov", fallback="video_with_text") == "video_with_text"


def test_is_video_helpers():
    assert is_video_creative_type("video")
    assert is_video_reference("/tmp/example.webm")
    assert not is_video_reference("/tmp/example.jpg", fallback="image")


def test_resolve_source_url_downloads_via_ytdlp(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "imports", "vid123.mp4")

        class FakeYoutubeDL:
            def __init__(self, options):
                self.options = options

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def extract_info(self, url, download=True):
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, "wb") as f:
                    f.write(b"fake video")
                return {
                    "title": "Imported clip",
                    "uploader": "creator",
                    "webpage_url": url,
                    "requested_downloads": [{"filepath": output_path}],
                }

            def prepare_filename(self, info):
                return output_path

        monkeypatch.setitem(
            sys.modules,
            "yt_dlp",
            types.SimpleNamespace(YoutubeDL=FakeYoutubeDL),
        )

        resolved = resolve_source_url(
            {
                "creative_id": "vid123",
                "url": "https://www.tiktok.com/@creator/video/123",
                "creative_type": "video",
            },
            run_dir=tmpdir,
        )

        assert resolved["asset_path"] == output_path
        assert resolved["creative_type"] == "video"
        assert resolved["title"] == "Imported clip"
        assert resolved["metadata"]["original_url"].startswith("https://www.tiktok.com/")
