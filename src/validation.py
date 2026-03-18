"""Validation set creation for Rapidata orders."""

from __future__ import annotations

import logging
import os

from rapidata import RapidataClient

from src.imagegen import _get_client as _get_image_client
from src.utils import download_image, retry_call

logger = logging.getLogger("promptelo")

# Prompts for generating validation images
_GOOD_PROMPTS = [
    "A beautifully lit {concept}, professional photography, sharp detail",
    "Stunning {concept}, golden hour lighting, masterful composition",
    "Award-winning photograph of {concept}, vibrant colors, perfect exposure",
]

_BAD_PROMPTS = [
    "blurry abstract noise, random static, no discernible subject",
    "blank white square with slight gray smudge",
    "random unrelated scene of a parking lot at night, low quality phone photo",
]


def _generate_validation_images(
    concept: str, run_dir: str, config: dict
) -> tuple[list[str], list[str]]:
    """Generate good and bad validation images. Returns (good_paths, bad_paths)."""
    client = _get_image_client(config)
    model = config["image_generation"]["model"]
    val_dir = os.path.join(run_dir, "validation")
    os.makedirs(val_dir, exist_ok=True)

    good_paths = []
    for i, prompt_template in enumerate(_GOOD_PROMPTS):
        prompt = prompt_template.format(concept=concept)
        logger.info(f"Generating good validation image {i + 1}/3...")
        response = retry_call(
            f"Validation image generation good_{i}",
            lambda prompt=prompt: client.images.generate(model=model, prompt=prompt),
        )
        path = os.path.join(val_dir, f"good_{i}.jpg")
        download_image(response.data[0].url, path)
        good_paths.append(path)

    bad_paths = []
    for i, prompt in enumerate(_BAD_PROMPTS):
        logger.info(f"Generating bad validation image {i + 1}/3...")
        response = retry_call(
            f"Validation image generation bad_{i}",
            lambda prompt=prompt: client.images.generate(model=model, prompt=prompt),
        )
        path = os.path.join(val_dir, f"bad_{i}.jpg")
        download_image(response.data[0].url, path)
        bad_paths.append(path)

    return good_paths, bad_paths


def create_compare_validation(
    rapi: RapidataClient, concept: str, run_dir: str, config: dict
) -> str:
    """Create a compare validation set with known good/bad image pairs."""
    good_paths, bad_paths = _generate_validation_images(concept, run_dir, config)

    # Each datapoint is [good, bad] — truth is always the good image
    datapoints = [[good, bad] for good, bad in zip(good_paths, bad_paths)]
    truths = good_paths

    validation_set = rapi.validation.create_compare_set(
        name=f"PromptELO Compare Validation - {concept[:30]}",
        instruction=config["tournament"]["instruction"],
        datapoints=datapoints,
        truths=truths,
        contexts=[concept] * len(datapoints),
    )

    logger.info(f"Created compare validation set: {validation_set.id}")
    return validation_set.id


def create_classification_validation(
    rapi: RapidataClient, concept: str, run_dir: str, config: dict
) -> str:
    """Create a classification validation set for Likert rating."""
    val_dir = os.path.join(run_dir, "validation")
    scale = config["final_rating"]["scale"]

    # Reuse validation images: good_0 should rate high, bad_0 should rate low
    good_path = os.path.join(val_dir, "good_0.jpg")
    bad_path = os.path.join(val_dir, "bad_0.jpg")

    datapoints = [good_path, bad_path]
    # Good image: expect "4: Good" or "5: Excellent"
    # Bad image: expect "1: Poor" or "2: Below average"
    truths = [
        [scale[3], scale[4]],  # "4: Good", "5: Excellent"
        [scale[0], scale[1]],  # "1: Poor", "2: Below average"
    ]

    validation_set = rapi.validation.create_classification_set(
        name=f"PromptELO Classification Validation - {concept[:30]}",
        instruction=config["final_rating"]["instruction"],
        answer_options=scale,
        datapoints=datapoints,
        truths=truths,
        contexts=[concept] * len(datapoints),
    )

    logger.info(f"Created classification validation set: {validation_set.id}")
    return validation_set.id
