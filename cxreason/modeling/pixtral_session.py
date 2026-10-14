"""Local Transformers session for Pixtral CXReasonBench conversations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cxreason.modeling.medgemma_session import (
    SYSTEM_MESSAGE,
    HistoryEntry,
    resize_image,
)


def build_pixtral_conversation(
    *,
    query: str,
    image_paths: list[Path],
    history: list[HistoryEntry],
    max_images_per_prompt: int = 4,
    system_message: str = SYSTEM_MESSAGE,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Keep full text history and the newest complete image turn sets."""

    if max_images_per_prompt <= 0:
        raise ValueError("max_images_per_prompt must be positive")
    image_turns = [list(old_images) for _, old_images, _ in history]
    image_turns.append(list(image_paths))
    if len(image_turns[-1]) > max_images_per_prompt:
        raise ValueError(
            f"Current turn has {len(image_turns[-1])} images, exceeding the "
            f"configured limit of {max_images_per_prompt}"
        )

    retained = [False] * len(image_turns)
    remaining = max_images_per_prompt
    for index in range(len(image_turns) - 1, -1, -1):
        count = len(image_turns[index])
        if count <= remaining:
            retained[index] = True
            remaining -= count

    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": system_message}
    ]
    selected_images: list[Path] = []
    for turn_index, (old_query, old_images, old_response) in enumerate(history):
        attached = old_images if retained[turn_index] else []
        selected_images.extend(attached)
        conversation.extend(
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": old_query}]
                    + [{"type": "image"} for _ in attached],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": old_response}],
                },
            ]
        )
    attached = image_paths if retained[-1] else []
    selected_images.extend(attached)
    conversation.append(
        {
            "role": "user",
            "content": [{"type": "text", "text": query}]
            + [{"type": "image"} for _ in attached],
        }
    )
    return conversation, selected_images


class PixtralSession:
    """Persistent local Pixtral model with auditable token accounting."""

    def __init__(
        self,
        *,
        model_id: str,
        image_size: int,
        max_new_tokens: int,
        max_images_per_prompt: int = 4,
        cache_dir: Path | None = None,
    ) -> None:
        import torch
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        self._torch = torch
        self.image_size = image_size
        self.max_new_tokens = max_new_tokens
        self.max_images_per_prompt = max_images_per_prompt
        cache = str(cache_dir) if cache_dir is not None else None
        self.processor = AutoProcessor.from_pretrained(
            model_id, cache_dir=cache, fix_mistral_regex=True
        )
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
            cache_dir=cache,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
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
        torch = self._torch
        conversation, selected_paths = build_pixtral_conversation(
            query=query,
            image_paths=image_paths,
            history=history,
            max_images_per_prompt=self.max_images_per_prompt,
        )
        prompt = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        images = [resize_image(path, self.image_size) for path in selected_paths]
        try:
            if images:
                inputs = self.processor(
                    images=images, text=prompt, return_tensors="pt", padding=False
                )
            else:
                inputs = self.processor(text=prompt, return_tensors="pt", padding=False)
            inputs = inputs.to(self.device)
            input_tokens = int(inputs["input_ids"].shape[1])
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                )
            generated_tokens = int(output.shape[1] - input_tokens)
            response = self.processor.decode(
                output[0][input_tokens:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
        finally:
            for image in images:
                image.close()
        if not response:
            raise RuntimeError("Pixtral returned an empty text response")
        self.requests += 1
        self.prompt_tokens += input_tokens
        self.completion_tokens += generated_tokens
        return response

    @property
    def usage(self) -> dict[str, int]:
        return {
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }
