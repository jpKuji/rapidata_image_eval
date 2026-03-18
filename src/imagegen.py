"""Image generation using Grok Imagine via xAI API."""

from __future__ import annotations

import logging
import os

from openai import OpenAI

from src.state import ImageResult, PromptVariant
from src.utils import download_image, retry_call

logger = logging.getLogger("promptelo")


def _get_client(config: dict) -> OpenAI:
    return OpenAI(
        api_key=os.environ["XAI_API_KEY"],
        base_url=config["image_generation"]["base_url"],
    )


def generate_batch(
    variants: list[PromptVariant],
    run_dir: str,
    config: dict,
    existing_images: dict[str, ImageResult] | None = None,
) -> list[ImageResult]:
    """Generate images for variants that don't already have images.

    Skips variants that already have entries in existing_images.
    Downloads images immediately since Grok URLs expire.
    Returns partial results even if a later generation fails.
    """
    existing_images = existing_images or {}
    client = _get_client(config)
    model = config["image_generation"]["model"]
    images_dir = os.path.join(run_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    results = []
    for variant in variants:
        if variant.id in existing_images:
            logger.debug(f"Skipping image generation for {variant.id} (already exists)")
            continue

        logger.info(f"Generating image for variant {variant.id}: {variant.text[:60]}...")
        try:
            response = retry_call(
                f"Image generation for {variant.id}",
                lambda: client.images.generate(
                    model=model,
                    prompt=variant.text,
                ),
            )

            image_url = response.data[0].url
            local_path = os.path.join(images_dir, f"{variant.id}.jpg")
            download_image(image_url, local_path)

            result = ImageResult(variant_id=variant.id, local_path=local_path)
            results.append(result)
            logger.info(f"Image saved: {local_path}")

        except Exception as e:
            logger.error(f"Failed to generate image for {variant.id}: {e}")
            # Return partial results so caller can save progress before re-raising
            if results:
                logger.info(f"Returning {len(results)} successfully generated images before failure")
                raise _PartialBatchError(results, e) from e
            raise

    return results


class _PartialBatchError(Exception):
    """Raised when image generation fails partway through a batch."""

    def __init__(self, partial_results: list[ImageResult], original_error: Exception):
        self.partial_results = partial_results
        self.original_error = original_error
        super().__init__(f"Batch failed after {len(partial_results)} images: {original_error}")
