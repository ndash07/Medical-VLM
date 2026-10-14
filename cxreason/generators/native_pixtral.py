"""Native Path-1 generator backed by a persistent Pixtral session."""

from __future__ import annotations

from cxreason.data.cxreasonbench import NativeStageTurn
from cxreason.modeling.medgemma_session import HistoryEntry
from cxreason.modeling.pixtral_session import PixtralSession
from cxreason.path1.execution import NativeGeneration


class NativePixtralGenerator:
    """Adapt :class:`PixtralSession` to the Path-1 stage-generator protocol."""

    def __init__(self, session: PixtralSession) -> None:
        self.session = session
        self.live_calls = 0
        self.input_tokens = 0
        self.generated_tokens = 0

    def generate(
        self,
        turn: NativeStageTurn,
        accepted_history: list[HistoryEntry],
        repair_feedback: str | None = None,
    ) -> NativeGeneration:
        query = turn.question
        if repair_feedback:
            query = f"{query}\n\nVerification feedback: {repair_feedback}"
        before = self.session.usage
        text = self.session.generate(
            query=query,
            image_paths=list(turn.image_paths),
            history=accepted_history,
        )
        after = self.session.usage
        input_tokens = after["prompt_tokens"] - before["prompt_tokens"]
        generated_tokens = after["completion_tokens"] - before["completion_tokens"]
        self.live_calls += 1
        self.input_tokens += input_tokens
        self.generated_tokens += generated_tokens
        return NativeGeneration(text=text, generated_tokens=generated_tokens)
