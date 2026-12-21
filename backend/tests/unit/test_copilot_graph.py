"""The copilot graph: the same citations, permission recheck and turn cap as the
hand-written loop, run through LangGraph with the local echo model. No vendor, and the
in-memory checkpoint keeps no prompt or answer text."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
from datetime import UTC, datetime
from uuid import UUID

from connect.ai.copilot.application import Copilot
from connect.ai.copilot.domain import NOT_FOUND, Conversation, Found, Message
from connect.ai.copilot.graph import answer_question, checkpoint_texts
from connect.integrations.llm.local import RecordsEchoModel
from connect.integrations.ports import (
    LanguageModel,
    LlmConversation,
    LlmMessage,
    LlmToolCall,
    LlmToolResult,
    LlmToolSpec,
    LlmTurnEnd,
    LlmUsage,
)

TENANT = UUID("11111111-1111-4111-8111-111111111111")
ME = UUID("33333333-3333-4333-8333-333333333333")
NOW = datetime(2026, 12, 3, 15, tzinfo=UTC)
USAGE = LlmUsage(model="test", input_tokens=0, output_tokens=0)


class MemoryConversations:
    def __init__(self) -> None:
        self.rows: dict[UUID, Conversation] = {}
        self.said: list[Message] = []

    async def conversations(
        self, tenant_id: UUID, user_id: UUID, *, archived: bool
    ) -> list[Conversation]:
        return [c for c in self.rows.values() if c.user_id == user_id and c.archived == archived]

    async def get(self, tenant_id: UUID, conversation_id: UUID) -> Conversation | None:
        return self.rows.get(conversation_id)

    async def add(self, conversation: Conversation) -> None:
        self.rows[conversation.id] = conversation

    save = add

    async def add_message(self, message: Message) -> None:
        self.said.append(message)

    async def messages(self, tenant_id: UUID, conversation_id: UUID) -> list[Message]:
        return [m for m in self.said if m.conversation_id == conversation_id]


class OrdersTool:
    name = "find_orders"
    description = "Find orders."
    permission = "orders.see"

    def __init__(self) -> None:
        self.runs = 0

    async def run(
        self, tenant_id: UUID, user_id: UUID, arguments: Mapping[str, object]
    ) -> list[Found]:
        self.runs += 1
        if "A100" not in str(arguments.get("query", "")):
            return []
        return [Found("order", "o-1", "Order A100", "status delivered")]


class Grants:
    def __init__(self, codes: set[str]) -> None:
        self.codes = codes
        self.calls = 0

    async def allowed(self, tenant_id: UUID, user_id: UUID, permission: str) -> bool:
        self.calls += 1
        return permission in self.codes


class FlipAfterOffer:
    """Allows the tool when it is offered, then refuses it when the graph runs it."""

    def __init__(self) -> None:
        self.calls = 0

    async def allowed(self, tenant_id: UUID, user_id: UUID, permission: str) -> bool:
        self.calls += 1
        return self.calls == 1


class _AlwaysTools:
    def __init__(self) -> None:
        self.turns = 0

    def stream_turn(self) -> Generator[LlmTurnEnd]:
        self.turns += 1
        yield LlmTurnEnd(
            stop_reason="tool_use",
            tool_calls=(
                LlmToolCall(
                    id=f"call-{self.turns}", name="find_orders", arguments={"query": "A100"}
                ),
            ),
            usage=USAGE,
        )

    def add_tool_results(self, results: Sequence[LlmToolResult]) -> None:
        return None


class AlwaysToolsModel:
    def start(
        self,
        *,
        system: str,
        tools: Sequence[LlmToolSpec],
        messages: Sequence[LlmMessage],
    ) -> LlmConversation:
        return _AlwaysTools()


def _copilot(access: Grants | FlipAfterOffer, model: LanguageModel, tool: OrdersTool) -> Copilot:
    return Copilot(
        MemoryConversations(),
        tools=[tool],
        access=access,
        model=model,
        now=lambda: NOW,
    )


async def test_the_graph_cites_the_record_the_echo_model_found() -> None:
    tool = OrdersTool()
    copilot = _copilot(Grants({"orders.see"}), RecordsEchoModel(), tool)
    _conversation, _question, answer = await copilot.ask(TENANT, ME, "What happened to A100")
    assert "[R1]" in answer.text
    assert [(c.record_type, c.record_id) for c in answer.citations] == [("order", "o-1")]
    assert tool.runs == 1


async def test_the_graph_refuses_a_tool_whose_permission_was_taken_away() -> None:
    tool = OrdersTool()
    copilot = _copilot(FlipAfterOffer(), RecordsEchoModel(), tool)
    _conversation, _question, answer = await copilot.ask(TENANT, ME, "What happened to A100")
    assert tool.runs == 0
    assert answer.text == NOT_FOUND
    assert answer.citations == ()


async def test_the_graph_stops_asking_tools_after_four_rounds() -> None:
    tool = OrdersTool()
    model = AlwaysToolsModel()
    copilot = _copilot(Grants({"orders.see"}), model, tool)
    _conversation, _question, answer = await copilot.ask(TENANT, ME, "What happened to A100")
    assert tool.runs == 4
    assert answer.text == NOT_FOUND


async def test_the_checkpoint_keeps_no_prompt_or_answer() -> None:
    tool = OrdersTool()
    question = "What happened to A100"
    text, refs = await answer_question(
        RecordsEchoModel(),
        tenant_id=TENANT,
        user_id=ME,
        tools=[tool],
        access=Grants({"orders.see"}),
        history=[LlmMessage(role="user", content=question)],
        system="You are the copilot.",
    )
    assert "[R1]" in text and "R1" in refs
    saved = checkpoint_texts()
    assert question not in saved
    assert text not in saved
    assert "You are the copilot." not in saved
    assert "Order A100" not in saved
