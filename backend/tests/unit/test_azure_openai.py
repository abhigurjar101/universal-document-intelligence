"""The Azure OpenAI adapter against a fake Azure: the request it makes, how it reads the
answers, how every failure is explained, and that a key never leaks."""

import json

import httpx
import pytest

from connect.composition.ai.wiring import build_writer, outreach_provider
from connect.integrations.llm.azure.client import (
    AzureOpenAiLanguageModel,
    clean_endpoint,
)
from connect.integrations.ports import (
    LlmMalformedOutput,
    LlmMessage,
    LlmRateLimited,
    LlmTextDelta,
    LlmToolResult,
    LlmToolSpec,
    LlmTurnEnd,
)
from connect.modules.outreach.application.ports import WriterError
from connect.modules.outreach.infrastructure.writer import LlmWriter
from connect.platform.common.errors import IntegrationNotConfigured
from connect.platform.config.settings import Settings

ENDPOINT = "https://acme.openai.azure.com/"
KEY = "azure-secret-key-1234567890"


def _model(
    *, handler: httpx.MockTransport | None = None, changes: dict[str, str] | None = None
) -> tuple[AzureOpenAiLanguageModel, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Hello."}, "finish_reason": "stop"}]}
        )

    transport = handler or httpx.MockTransport(respond)
    values = {"endpoint": ENDPOINT, "api_key": KEY, "deployment": "gpt-4o-mini"}
    values.update(changes or {})
    return AzureOpenAiLanguageModel(client=httpx.Client(transport=transport), **values), seen


def _ask(model: AzureOpenAiLanguageModel) -> str:
    return LlmWriter(model).complete(system="Be brief.", user="Hi")


def _always(response: httpx.Response) -> httpx.MockTransport:
    return httpx.MockTransport(lambda request: response)


def test_the_request_goes_to_the_deployment_with_the_key_in_a_header() -> None:
    model, seen = _model()
    assert _ask(model) == "Hello."
    [request] = seen
    assert request.method == "POST"
    assert str(request.url) == (
        "https://acme.openai.azure.com/openai/deployments/gpt-4o-mini/chat/completions"
        "?api-version=2024-10-21"
    )
    assert request.headers["api-key"] == KEY
    # The key is never in the address or the body.
    assert KEY not in str(request.url) and KEY.encode() not in request.content
    body = json.loads(request.content)
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]
    assert "max_completion_tokens" in body and "tools" not in body


def test_only_https_endpoints_and_safe_names_are_accepted() -> None:
    assert clean_endpoint("https://acme.openai.azure.com/") == "https://acme.openai.azure.com"
    for bad in (
        "http://acme.openai.azure.com",
        "ftp://x",
        "acme.openai.azure.com",
        "",
        "https://u:p@x.com",
    ):
        assert clean_endpoint(bad) == ""
    for changes in (
        {"endpoint": "http://acme.openai.azure.com"},
        {"api_key": ""},
        {"deployment": ""},
        {"deployment": "../../admin"},
        {"deployment": "name/with/slash"},
        {"api_version": "latest"},
    ):
        model, seen = _model(changes=changes)
        assert not model.configured
        with pytest.raises(WriterError, match="not switched on"):
            _ask(model)
        assert seen == []


def test_tools_are_sent_and_a_tool_call_is_read_back() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if any(message.get("role") == "tool" for message in body["messages"]):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Order A100 [R1]."}, "finish_reason": "stop"}
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "find_orders",
                                        "arguments": '{"query": "A100"}',
                                    },
                                }
                            ],
                        },
                    }
                ]
            },
        )

    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return respond(request)

    model, _ = _model(handler=httpx.MockTransport(record))
    spec = LlmToolSpec(
        name="find_orders",
        description="Find orders.",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
    )
    conversation = model.start(
        system="s", tools=[spec], messages=[LlmMessage(role="user", content="A100")]
    )
    first = list(conversation.stream_turn())
    end = first[-1]
    assert isinstance(end, LlmTurnEnd)
    assert end.stop_reason == "tool_use"
    assert end.tool_calls[0].name == "find_orders"
    assert end.tool_calls[0].arguments == {"query": "A100"}
    sent = json.loads(seen[0].content)
    assert sent["tools"][0]["function"]["name"] == "find_orders"
    assert sent["tool_choice"] == "auto"
    conversation.add_tool_results([LlmToolResult("call-1", "[R1] Order A100: delivered")])
    second = list(conversation.stream_turn())
    assert second[0] == LlmTextDelta("Order A100 [R1].")
    follow = json.loads(seen[1].content)
    assert follow["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": "[R1] Order A100: delivered",
    }
    assert KEY.encode() not in seen[0].content and KEY.encode() not in seen[1].content


def test_a_tool_call_that_is_not_json_is_refused() -> None:
    model, _ = _model(
        handler=_always(
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "function": {"name": "find_orders", "arguments": "{no"},
                                    }
                                ],
                            },
                        }
                    ]
                },
            )
        )
    )
    conversation = model.start(
        system="s",
        tools=[LlmToolSpec(name="find_orders", description="Find orders.", input_schema={})],
        messages=[LlmMessage(role="user", content="A100")],
    )
    with pytest.raises(LlmMalformedOutput):
        list(conversation.stream_turn())


def test_a_model_that_is_not_configured_says_so() -> None:
    model, _ = _model(changes={"api_key": ""})
    with pytest.raises(IntegrationNotConfigured):
        model.start(system="s", tools=[], messages=[])


@pytest.mark.parametrize(
    ("response", "words"),
    [
        (httpx.Response(429, json={}), "busy"),
        (httpx.Response(401, json={"error": {"message": KEY}}), "did not answer"),
        (httpx.Response(404, json={}), "did not answer"),
        (httpx.Response(500, text="boom"), "did not answer"),
        (httpx.Response(200, text="not json"), "did not answer"),
        (httpx.Response(200, json=["a list"]), "did not answer"),
        (httpx.Response(200, json={"choices": []}), "did not answer"),
        (
            httpx.Response(
                200, json={"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}
            ),
            "did not answer",
        ),
        (
            httpx.Response(
                200, json={"choices": [{"message": {"content": None}, "finish_reason": "stop"}]}
            ),
            "did not answer",
        ),
    ],
)
def test_every_failure_becomes_a_plain_message_that_never_shows_the_key(
    response: httpx.Response, words: str
) -> None:
    model, _ = _model(handler=_always(response))
    with pytest.raises(WriterError, match=words) as caught:
        _ask(model)
    assert KEY not in str(caught.value)


def test_a_filtered_or_cut_off_answer_is_refused_not_used() -> None:
    for reason in ("content_filter", "length"):
        model, _ = _model(
            handler=_always(
                httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "partial"}, "finish_reason": reason}]
                    },
                )
            )
        )
        with pytest.raises(WriterError, match="could not answer"):
            _ask(model)


def test_a_connection_failure_is_explained() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    model, _ = _model(handler=httpx.MockTransport(refuse))
    with pytest.raises(WriterError, match="did not answer"):
        _ask(model)


def test_rate_limits_are_told_apart() -> None:
    model, _ = _model(handler=_always(httpx.Response(429)))
    conversation = model.start(
        system="s", tools=[], messages=[LlmMessage(role="user", content="x")]
    )
    with pytest.raises(LlmRateLimited):
        list(conversation.stream_turn())


# Choosing the model


def _settings(**changes: str) -> Settings:
    return Settings(_env_file=None, env="local", **changes)  # type: ignore[call-arg]


def test_azure_is_used_when_all_three_are_set_and_wins_over_anthropic() -> None:
    both = _settings(
        azure_openai_endpoint=ENDPOINT,
        azure_openai_api_key=KEY,
        azure_openai_deployment="gpt-4o-mini",
        anthropic_api_key="sk-ant-x",
    )
    assert outreach_provider(both) == "azure"
    assert build_writer(both) is not None


def test_anthropic_is_the_fallback_and_nothing_means_no_ai() -> None:
    assert outreach_provider(_settings(anthropic_api_key="sk-ant-x")) == "anthropic"
    assert outreach_provider(_settings()) == "none"
    assert build_writer(_settings()) is None
    # A half-set Azure configuration is not used.
    half = _settings(azure_openai_endpoint=ENDPOINT, azure_openai_api_key=KEY)
    assert outreach_provider(half) == "none"
    assert build_writer(half) is None


def test_a_reasoning_deployment_gets_room_to_think_and_a_low_effort() -> None:
    model, seen = _model(changes={"deployment": "gpt-5"})
    _ask(model)
    body = json.loads(seen[0].content)
    assert body["max_completion_tokens"] == 16000
    assert body["reasoning_effort"] == "low"


def test_a_regular_deployment_has_no_reasoning_settings() -> None:
    model, seen = _model()
    _ask(model)
    body = json.loads(seen[0].content)
    assert body["max_completion_tokens"] == 4000
    assert "reasoning_effort" not in body


def test_the_plain_azure_names_and_an_endpoint_path_are_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://acme.openai.azure.com/openai/v1")
    monkeypatch.setenv("AZURE_OPENAI_KEY", KEY)
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
    settings = Settings(_env_file=None, env="local")  # type: ignore[call-arg]
    assert outreach_provider(settings) == "azure"
    assert settings.azure_openai_api_version == "2025-04-01-preview"
