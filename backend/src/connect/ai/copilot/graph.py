"""The copilot answer as a LangGraph: a model turn, then read-only tools, then the model
again, until the model answers or four tool rounds have run.

The graph receives the `LanguageModel` composition already chose and metered. It imports
no vendor SDK and starts no tracer. Checkpoints stay in memory for this one question, and
the checkpoint holds the round and the phase only: no prompt, no tool result and no answer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypedDict
from uuid import UUID, uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from connect.ai.copilot.domain import MAX_TURNS, Found, facts_for_model
from connect.ai.runtime.language_model import PortModel
from connect.integrations.ports import (
    LanguageModel,
    LlmConversation,
    LlmMessage,
    LlmToolCall,
    LlmToolResult,
    LlmToolSpec,
)

MAX_FOUND = 10
SCHEMA: Mapping[str, object] = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "Words to search for."}},
    "required": ["query"],
}

_checkpoint_text: ContextVar[str] = ContextVar("copilot_checkpoint_text", default="")


class GraphTool(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def permission(self) -> str: ...

    async def run(
        self, tenant_id: UUID, user_id: UUID, arguments: Mapping[str, object]
    ) -> list[Found]: ...


class GraphAccess(Protocol):
    async def allowed(self, tenant_id: UUID, user_id: UUID, permission: str) -> bool: ...


class _State(TypedDict):
    round: int
    phase: Literal["model", "tools", "done"]


@dataclass
class _Run:
    model: PortModel
    tenant_id: UUID
    user_id: UUID
    tools: Mapping[str, GraphTool]
    access: GraphAccess
    conversation: LlmConversation | None = None
    text: str = ""
    pending: tuple[LlmToolCall, ...] = ()
    refs: dict[str, Found] = field(default_factory=dict)


def checkpoint_texts() -> str:
    """The last question's checkpoint, as text. Tests use this to see that no prompt or
    answer was stored. Empty when no graph has run in this context."""
    return _checkpoint_text.get()


def _saved(saver: InMemorySaver, thread_id: str) -> str:
    chunks: list[str] = []
    for item in saver.list({"configurable": {"thread_id": thread_id}}):
        checkpoint = item.checkpoint
        values = checkpoint.get("channel_values", {})
        chunks.append(repr(values))
    return "\n".join(chunks)


async def answer_question(
    model: LanguageModel,
    *,
    tenant_id: UUID,
    user_id: UUID,
    tools: Sequence[GraphTool],
    access: GraphAccess,
    history: Sequence[LlmMessage],
    system: str,
) -> tuple[str, dict[str, Found]]:
    """One copilot answer. The returned text is still checked by `cite` in the caller."""
    by_name = {tool.name: tool for tool in tools}
    run = _Run(
        model=PortModel(model),
        tenant_id=tenant_id,
        user_id=user_id,
        tools=by_name,
        access=access,
    )
    specs = [LlmToolSpec(tool.name, tool.description, SCHEMA) for tool in tools]

    async def model_node(state: _State) -> _State:
        if run.conversation is None:
            run.conversation = await run.model.start(system=system, tools=specs, messages=history)
        text, end = await run.model.turn(run.conversation)
        run.text = text
        if end is None or end.stop_reason != "tool_use" or state["round"] >= MAX_TURNS:
            run.pending = ()
            return {"round": state["round"], "phase": "done"}
        run.pending = end.tool_calls
        return {"round": state["round"], "phase": "tools"}

    async def tools_node(state: _State) -> _State:
        if run.conversation is None:
            return {"round": state["round"], "phase": "done"}
        results: list[LlmToolResult] = []
        for call in run.pending:
            results.append(await _run_tool(run, call))
        run.conversation.add_tool_results(results)
        run.pending = ()
        return {"round": state["round"] + 1, "phase": "model"}

    def route(state: _State) -> str:
        if state["phase"] == "tools":
            return "tools"
        if state["phase"] == "done":
            return END
        return "model"

    builder: StateGraph[_State] = StateGraph(_State)
    builder.add_node("model", model_node)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route, {"tools": "tools", END: END, "model": "model"})
    builder.add_edge("tools", "model")
    saver = InMemorySaver()
    graph = builder.compile(checkpointer=saver)
    thread_id = str(uuid4())
    await graph.ainvoke(
        {"round": 0, "phase": "model"},
        {"configurable": {"thread_id": thread_id}},
    )
    _checkpoint_text.set(_saved(saver, thread_id))
    return run.text, run.refs


async def _run_tool(run: _Run, call: LlmToolCall) -> LlmToolResult:
    tool = run.tools.get(call.name)
    # Checked again before it runs: the permission may have changed mid-answer.
    if tool is None or not await run.access.allowed(run.tenant_id, run.user_id, tool.permission):
        return LlmToolResult(call.id, "That tool is not available.", is_error=True)
    found = (await tool.run(run.tenant_id, run.user_id, call.arguments))[:MAX_FOUND]
    marked: list[tuple[str, Found]] = []
    for item in found:
        ref = f"R{len(run.refs) + 1}"
        run.refs[ref] = item
        marked.append((ref, item))
    return LlmToolResult(call.id, facts_for_model(marked))
