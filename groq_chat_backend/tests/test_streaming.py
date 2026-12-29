import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest

from app.core.config import get_settings
from app.llm.groq_client import GroqService

BASE_URL = "/api/v1/chat"


@pytest.fixture
def mock_stream(monkeypatch):
    """Mock Groq streaming without making external API calls."""

    monkeypatch.setenv("GROQ_API_KEY", "test-api-key")
    get_settings.cache_clear()

    async def fake_create(**kwargs):
        async def chunks():
            for text in ["Hello", " from", " Groq", "."]:
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
                )

        return chunks()

    create = AsyncMock(side_effect=fake_create)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    with patch.object(
        GroqService,
        "client",
        new_callable=PropertyMock,
        return_value=fake_client,
    ):
        yield create

    get_settings.cache_clear()


def parse_events(response):
    """Convert SSE data lines into JSON objects."""

    return [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]


def send_message(client, message="Hello", **kwargs):
    payload = {
        "message": message,
        "temperature": 0.7,
        "max_tokens": 1024,
        "use_tools": False,
    }

    payload.update(kwargs)

    return client.post(
        f"{BASE_URL}/stream",
        json=payload,
    )


def test_stream_success(client, mock_stream):
    response = send_message(client)

    assert response.status_code == 200

    events = parse_events(response)

    assert events
    assert not any("error" in event for event in events)

    mock_stream.assert_awaited_once()


def test_stream_response_headers(client, mock_stream):
    response = send_message(client)

    assert response.status_code == 200

    assert response.headers["content-type"].startswith("text/event-stream")

    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"


def test_stream_token_chunks(client, mock_stream):
    response = send_message(client)

    events = parse_events(response)

    chunks = [event["delta"] for event in events if "delta" in event]

    assert chunks == ["Hello", " from", " Groq", "."]
    assert "".join(chunks) == "Hello from Groq."


def test_stream_completion_event(client, mock_stream):
    response = send_message(client)

    events = parse_events(response)

    assert events[-1]["done"] is True
    assert events[-1]["conversation_id"]

    assert sum(event.get("done") is True for event in events) == 1


def test_stream_conversation_id_consistency(client, mock_stream):
    response = send_message(client)

    events = parse_events(response)

    conversation_ids = {event["conversation_id"] for event in events if "conversation_id" in event}

    assert len(conversation_ids) == 1


def test_stream_conversation_persistence(client, mock_stream):
    response = send_message(
        client,
        message="Explain Python",
    )

    events = parse_events(response)
    conversation_id = events[-1]["conversation_id"]

    history = client.get(f"/api/v1/conversations/{conversation_id}")

    assert history.status_code == 200

    messages = history.json()["messages"]

    assert len(messages) == 2

    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Explain Python"

    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == "Hello from Groq."


def test_stream_followup_conversation(client, mock_stream):
    first = send_message(
        client,
        message="Explain Python",
    )

    conversation_id = parse_events(first)[-1]["conversation_id"]

    second = send_message(
        client,
        message="Explain its advantages",
        conversation_id=conversation_id,
    )

    assert second.status_code == 200

    events = parse_events(second)

    assert events[-1]["conversation_id"] == conversation_id

    history = client.get(f"/api/v1/conversations/{conversation_id}")

    assert history.status_code == 200

    messages = history.json()["messages"]

    assert len(messages) == 4

    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    assert messages[2]["content"] == ("Explain its advantages")

    assert mock_stream.await_count == 2

    # Verify previous messages were sent to Groq.
    second_request = mock_stream.await_args.kwargs
    groq_messages = second_request["messages"]

    assert groq_messages[1]["content"] == "Explain Python"
    assert groq_messages[2]["content"] == "Hello from Groq."
    assert groq_messages[3]["content"] == ("Explain its advantages")


def test_stream_empty_message_rejected(client, mock_stream):
    response = send_message(client, message="")

    assert response.status_code == 422
    mock_stream.assert_not_called()


def test_stream_custom_system_prompt(client, mock_stream):
    response = send_message(
        client,
        system_prompt="You are a Python tutor.",
    )

    assert response.status_code == 200

    kwargs = mock_stream.await_args.kwargs

    assert kwargs["messages"][0] == {
        "role": "system",
        "content": "You are a Python tutor.",
    }


def test_stream_generation_parameters(client, mock_stream):
    response = send_message(
        client,
        temperature=0.2,
        max_tokens=512,
    )

    assert response.status_code == 200

    kwargs = mock_stream.await_args.kwargs

    assert kwargs["temperature"] == 0.2
    assert kwargs["max_tokens"] == 512
    assert kwargs["stream"] is True


def test_stream_groq_failure(client, mock_stream):
    mock_stream.side_effect = RuntimeError("Groq streaming failed")

    response = send_message(client)

    # SSE errors are returned inside the event stream.
    assert response.status_code == 200

    events = parse_events(response)

    assert events[-1]["error"] == "Groq streaming failed"

    assert not any(event.get("done") is True for event in events)


def test_stream_missing_api_key(client, mock_stream, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    get_settings.cache_clear()

    try:
        response = send_message(client)

        assert response.status_code == 200

        events = parse_events(response)

        assert "GROQ_API_KEY is not configured" in (events[-1]["error"])

        mock_stream.assert_not_called()

    finally:
        get_settings.cache_clear()


def test_stream_empty_delta_ignored(client, mock_stream):
    async def fake_create(**kwargs):
        async def chunks():
            for text in [None, "", "Hello", None]:
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
                )

        return chunks()

    mock_stream.side_effect = fake_create

    response = send_message(client)

    events = parse_events(response)

    deltas = [event["delta"] for event in events if "delta" in event]

    assert deltas == ["Hello"]
    assert events[-1]["done"] is True


def test_stream_tools_flag_current_behavior(client, mock_stream):
    response = send_message(
        client,
        use_tools=True,
    )

    assert response.status_code == 200

    kwargs = mock_stream.await_args.kwargs

    # Current implementation supports text-only streaming.
    assert "tools" not in kwargs
    assert "tool_choice" not in kwargs

    events = parse_events(response)

    assert events[-1]["done"] is True


def test_stream_failure_during_iteration(client, mock_stream):
    async def fake_create(**kwargs):
        async def chunks():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="Partial response"))]
            )

            raise RuntimeError("Stream interrupted")

        return chunks()

    mock_stream.side_effect = fake_create

    response = send_message(client)

    assert response.status_code == 200

    events = parse_events(response)

    assert events[0]["delta"] == "Partial response"
    assert events[-1]["error"] == "Stream interrupted"

    assert not any(event.get("done") is True for event in events)

    conversation_id = events[0]["conversation_id"]

    history = client.get(f"/api/v1/conversations/{conversation_id}")

    assert history.status_code == 200
    assert history.json()["messages"] == []
