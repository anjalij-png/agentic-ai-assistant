from app.tools.builtin import calculator, clock


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_root_and_openapi(client):
    assert client.get("/").status_code == 200
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    assert schema.json()["openapi"].startswith("3.")


def test_tool_list(client):
    response = client.get("/api/v1/tools")
    assert response.status_code == 200
    names = {t["function"]["name"] for t in response.json()["tools"]}
    assert {
        "calculator",
        "clock",
        "python_exec",
        "news_search",
        "memory_get",
        "memory_set",
        "image_generate",
    } <= names


def test_execute_calculator(client):
    response = client.post(
        "/api/v1/tools/calculator/execute", json={"arguments": {"expression": "2 * (3 + 4)"}}
    )
    assert response.status_code == 200
    assert response.json()["result"]["result"] == 14


def test_calculator_rejects_code():
    import pytest

    with pytest.raises((ValueError, TypeError, SyntaxError)):
        calculator("__import__('os').system('whoami')")


def test_clock():
    assert clock("UTC")["timezone"] == "UTC"


def test_memory_roundtrip(client):
    put = client.put("/api/v1/memory", json={"key": "language", "value": "Python"})
    assert put.status_code == 200
    get = client.get("/api/v1/memory/language")
    assert get.status_code == 200
    assert get.json()["value"] == "Python"


def test_conversation_not_found(client):
    assert client.get("/api/v1/conversations/missing").status_code == 404


def test_file_upload_and_text(client):
    response = client.post(
        "/api/v1/files/upload", files={"file": ("note.txt", b"hello from backend", "text/plain")}
    )
    assert response.status_code == 200
    file_id = response.json()["file_id"]
    extracted = client.get(f"/api/v1/files/{file_id}/text")
    assert extracted.status_code == 200
    assert "hello from backend" in extracted.json()["text"]


def test_upload_rejects_unsupported(client):
    response = client.post(
        "/api/v1/files/upload", files={"file": ("malware.exe", b"abc", "application/octet-stream")}
    )
    assert response.status_code == 400


def test_groq_tool_call_loop_and_conversation_persistence(client):
    from types import SimpleNamespace

    from app.services.chat_service import ChatService

    service = ChatService()
    calls = 0

    async def fake_complete(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            tool_call = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(name="calculator", arguments='{"expression":"7 * 8"}'),
                model_dump=lambda **_: {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": '{"expression":"7 * 8"}'},
                },
            )
            message = SimpleNamespace(content=None, tool_calls=[tool_call])
        else:
            message = SimpleNamespace(content="7 times 8 is 56.", tool_calls=None)
        return SimpleNamespace(
            model="test-model",
            choices=[SimpleNamespace(message=message)],
        )

    service.llm.complete = fake_complete

    import asyncio

    result = asyncio.run(service.chat("What is 7 times 8?", use_tools=True))
    assert result["message"] == "7 times 8 is 56."
    assert result["tool_calls"][0]["result"]["result"] == 56
    assert calls == 2
    history = client.get(f"/api/v1/conversations/{result['conversation_id']}")
    assert history.status_code == 200
    assert [m["role"] for m in history.json()["messages"]] == ["user", "assistant"]
