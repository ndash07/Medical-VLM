"""OpenAI-compatible remote VLM session for native CXReasonBench conversations."""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from typing import Any

from openai import OpenAI

from cxreason.modeling.medgemma_session import (
    SYSTEM_MESSAGE,
    HistoryEntry,
    resize_image,
)


def normalize_foundry_base_url(endpoint: str) -> str:
    """Return the API root expected by ``OpenAI(base_url=...)``."""

    value = endpoint.strip().strip('"').strip("'")
    markdown_link = re.fullmatch(r"\[(https?://[^]]+)]\(https?://[^)]+\)", value)
    if markdown_link:
        value = markdown_link.group(1)
    value = value.rstrip("/")
    if value.endswith("/chat/completions"):
        value = value[: -len("/chat/completions")]
    if not value.startswith("https://"):
        raise ValueError("PROJECT_ENDPOINT must be an HTTPS URL")
    return value.rstrip("/")


def image_data_url(path: Path, image_size: int) -> str:
    """Encode one resized RGB image as a self-contained PNG data URL."""

    image = resize_image(path, image_size)
    try:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    finally:
        image.close()
    return f"data:image/png;base64,{payload}"


def build_openai_conversation(
    *,
    query: str,
    image_paths: list[Path],
    history: list[HistoryEntry],
    image_size: int,
    max_images_per_prompt: int = 4,
    system_message: str = SYSTEM_MESSAGE,
) -> list[dict[str, Any]]:
    """Build full text history with the most recent complete image sets.

    Some managed Pixtral templates accept at most four images in one request.
    Image sets are therefore retained from newest to oldest without splitting a
    turn. This keeps the current candidate set intact and makes the previous
    visual evidence available again on following text-only stages.
    """

    if max_images_per_prompt <= 0:
        raise ValueError("max_images_per_prompt must be positive")
    image_turns = [list(old_images) for _, old_images, _ in history]
    image_turns.append(list(image_paths))
    if len(image_turns[-1]) > max_images_per_prompt:
        raise ValueError(
            f"Current turn has {len(image_turns[-1])} images, exceeding the "
            f"deployment limit of {max_images_per_prompt}"
        )
    retained: list[bool] = [False] * len(image_turns)
    remaining = max_images_per_prompt
    for index in range(len(image_turns) - 1, -1, -1):
        count = len(image_turns[index])
        if count <= remaining:
            retained[index] = True
            remaining -= count

    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": system_message}
    ]
    for turn_index, (old_query, old_images, old_response) in enumerate(history):
        attached_images = old_images if retained[turn_index] else []
        conversation.extend(
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": old_query}]
                    + [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_data_url(path, image_size)
                            },
                        }
                        for path in attached_images
                    ],
                },
                {"role": "assistant", "content": old_response},
            ]
        )
    conversation.append(
        {
            "role": "user",
            "content": [{"type": "text", "text": query}]
            + [
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url(path, image_size)},
                }
                for path in (image_paths if retained[-1] else [])
            ],
        }
    )
    return conversation


class OpenAIVLMSession:
    """Persistent client for an OpenAI-compatible multimodal deployment."""

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        deployment: str,
        image_size: int,
        max_new_tokens: int,
        max_images_per_prompt: int = 4,
        timeout_seconds: float = 120.0,
    ) -> None:
        if not api_key:
            raise ValueError("API key is empty")
        if not deployment:
            raise ValueError("Deployment name is empty")
        self.base_url = normalize_foundry_base_url(endpoint)
        self.deployment = deployment
        self.image_size = image_size
        self.max_new_tokens = max_new_tokens
        self.max_images_per_prompt = max_images_per_prompt
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=2,
        )
        self.requests = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def generate(
        self,
        *,
        query: str,
        image_paths: list[Path],
        history: list[HistoryEntry],
    ) -> str:
        conversation = build_openai_conversation(
            query=query,
            image_paths=image_paths,
            history=history,
            image_size=self.image_size,
            max_images_per_prompt=self.max_images_per_prompt,
        )
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=conversation,
            max_tokens=self.max_new_tokens,
            temperature=0.0,
        )
        self.requests += 1
        if response.usage is not None:
            self.prompt_tokens += int(response.usage.prompt_tokens or 0)
            self.completion_tokens += int(response.usage.completion_tokens or 0)
        text = response.choices[0].message.content
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("The deployment returned an empty text response")
        return text.strip()

    @property
    def usage(self) -> dict[str, int]:
        return {
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }
