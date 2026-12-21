"""The language-model port, as a graph node calls it.

Composition still chooses and meters the model. This adapter calls that port and no
vendor SDK. Each call runs in a worker thread so the host's event loop is not blocked.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from connect.integrations.ports import (
    LanguageModel,
    LlmConversation,
    LlmMessage,
    LlmTextDelta,
    LlmToolSpec,
    LlmTurnEnd,
)


class PortModel:
    """A metered `LanguageModel`, ready for one graph turn at a time."""

    def __init__(self, model: LanguageModel) -> None:
        self._model = model

    async def start(
        self,
        *,
        system: str,
        tools: Sequence[LlmToolSpec],
        messages: Sequence[LlmMessage],
    ) -> LlmConversation:
        return await asyncio.to_thread(
            lambda: self._model.start(system=system, tools=tools, messages=messages)
        )

    async def turn(self, conversation: LlmConversation) -> tuple[str, LlmTurnEnd | None]:
        def read() -> tuple[str, LlmTurnEnd | None]:
            text: list[str] = []
            end: LlmTurnEnd | None = None
            for item in conversation.stream_turn():
                if isinstance(item, LlmTextDelta):
                    text.append(item.text)
                else:
                    end = item
            return "".join(text), end

        return await asyncio.to_thread(read)
