"""Prompt generation and mutation using Grok."""

from __future__ import annotations

import json
import logging
import os
import re

from openai import OpenAI

from src.state import PromptVariant
from src.utils import retry_call

logger = logging.getLogger("promptelo")

SYSTEM_PROMPT_SEED = (
    "You are an expert prompt engineer for the Grok Imagine image generation model. "
    "You know exactly what makes Grok Imagine produce stunning, high-quality images. "
    "You craft prompts that leverage Grok Imagine's strengths: vivid detail, "
    "photorealistic rendering, creative compositions, and atmospheric lighting."
)

SYSTEM_PROMPT_MUTATE = (
    "You are an expert prompt engineer for the Grok Imagine image generation model. "
    "You know exactly what makes Grok Imagine produce stunning images — you understand "
    "its strengths with photorealism, artistic styles, lighting, and composition. "
    "Your job is to evolve prompts based on real human preference data to produce "
    "increasingly appealing images."
)


def _get_client(config: dict) -> OpenAI:
    return OpenAI(
        api_key=os.environ["XAI_API_KEY"],
        base_url=config["llm"]["base_url"],
    )


def _parse_json_array(text: str) -> list[str]:
    """Parse a JSON array from LLM output, handling markdown code fences."""
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", text.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    result = json.loads(cleaned)
    if not isinstance(result, list):
        raise ValueError(f"Expected JSON array, got {type(result).__name__}")
    if not all(isinstance(item, str) for item in result):
        raise ValueError("Expected array of strings")
    return result


def _normalize_prompt_list(prompts: list[str], expected_count: int, label: str) -> list[str]:
    """Deduplicate and validate prompt output from the LLM."""
    cleaned = []
    seen = set()
    for prompt in prompts:
        normalized = prompt.strip()
        if not normalized or normalized in seen:
            continue
        cleaned.append(normalized)
        seen.add(normalized)

    if len(cleaned) != expected_count:
        raise ValueError(
            f"{label} returned {len(cleaned)} unique prompts, expected exactly {expected_count}"
        )
    return cleaned


def expand_seed(concept: str, config: dict) -> list[PromptVariant]:
    """Generate diverse initial prompts from a seed concept."""
    n = config["seed"]["num_initial_variants"]
    model = config["llm"]["model"]

    client = _get_client(config)
    response = retry_call(
        "Seed prompt generation",
        lambda: client.chat.completions.create(
            model=model,
            max_tokens=2048,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_SEED},
                {
                    "role": "user",
                    "content": (
                        f"Create {n} diverse image-generation prompts for the Grok Imagine model, "
                        f"all based on this concept: {concept}. "
                        "Explore different styles, lighting, composition, mood, and medium. "
                        "Make each prompt detailed and specific to get the best results from Grok Imagine. "
                        f"Return EXACTLY {n} prompt strings as a JSON array and do not include duplicates."
                    ),
                },
            ],
        ),
    )

    text = response.choices[0].message.content or "[]"
    prompts = _normalize_prompt_list(_parse_json_array(text), n, "Seed generation")
    logger.info(f"Generated {len(prompts)} seed prompts for concept: {concept}")

    return [PromptVariant.create(text=p, generation=0) for p in prompts]


def mutate(
    survivors: list[PromptVariant],
    mutations_per: int,
    concept: str,
    win_rates: dict[str, float],
    config: dict,
) -> list[PromptVariant]:
    """Mutate surviving prompts to create new variants."""
    model = config["llm"]["model"]
    temperature = config["evolution"]["mutation_temperature"]

    # Rank survivors by win rate
    ranked = sorted(survivors, key=lambda v: win_rates.get(v.id, 0), reverse=True)
    ranked_text = "\n".join(
        f"- (win-rate: {win_rates.get(v.id, 0):.2f}) {v.text}" for v in ranked
    )

    n = len(survivors) * mutations_per

    user_prompt = (
        "These prompts were used with Grok Imagine and real humans rated the resulting images. "
        "Higher win-rate = the image was preferred more often:\n\n"
        f"{ranked_text}\n\n"
        f"Create {n} new Grok Imagine prompt variants that:\n"
        "1. Preserve stylistic elements from prompts whose images scored well\n"
        "2. Introduce creative variations in style, composition, or mood\n"
        "3. Occasionally cross-pollinate ideas between different winners\n"
        f'4. Stay grounded in the original concept: "{concept}"\n'
        "5. Use detailed, specific language that plays to Grok Imagine's strengths\n\n"
        "Return ONLY a JSON array of prompt strings, no explanation."
    )

    client = _get_client(config)
    response = retry_call(
        "Prompt mutation",
        lambda: client.chat.completions.create(
            model=model,
            max_tokens=2048,
            temperature=temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_MUTATE},
                {"role": "user", "content": user_prompt},
            ],
        ),
    )

    text = response.choices[0].message.content or "[]"
    prompts = _normalize_prompt_list(_parse_json_array(text), n, "Prompt mutation")
    logger.info(f"Generated {len(prompts)} mutated prompts")

    # Assign parents round-robin among survivors
    mutations = []
    for i, prompt_text in enumerate(prompts):
        parent = ranked[i % len(ranked)]
        mutations.append(
            PromptVariant.create(
                text=prompt_text,
                parent_id=parent.id,
                generation=parent.generation + 1,
            )
        )

    return mutations
