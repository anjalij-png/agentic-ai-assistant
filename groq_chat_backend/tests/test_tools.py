import subprocess
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.tools.builtin import execute_python
from app.tools.registry import ToolRegistry

BASE_URL = "/api/v1/tools"


def execute_tool(client, name, arguments):
    return client.post(
        f"{BASE_URL}/{name}/execute",
        json={"arguments": arguments},
    )


# ==========================================
# PYTHON EXECUTION TESTS
# ==========================================


def test_python_execution_success(client):
    response = execute_tool(
        client,
        "python_exec",
        {"code": "print(sum(range(1, 11)))"},
    )

    assert response.status_code == 200

    result = response.json()["result"]

    assert result["stdout"].strip() == "55"
    assert result["stderr"] == ""
    assert result["return_code"] == 0


def test_python_syntax_error(client):
    response = execute_tool(
        client,
        "python_exec",
        {"code": "print("},
    )

    assert response.status_code == 200

    result = response.json()["result"]

    assert result["return_code"] != 0
    assert "SyntaxError" in result["stderr"]


def test_python_runtime_error(client):
    response = execute_tool(
        client,
        "python_exec",
        {"code": "print(10 / 0)"},
    )

    assert response.status_code == 200

    result = response.json()["result"]

    assert result["return_code"] != 0
    assert "ZeroDivisionError" in result["stderr"]


def test_python_stderr_capture(client):
    response = execute_tool(
        client,
        "python_exec",
        {"code": ("import sys\nprint('Test error', file=sys.stderr)")},
    )

    assert response.status_code == 200

    result = response.json()["result"]

    assert "Test error" in result["stderr"]
    assert result["return_code"] == 0


def test_python_execution_timeout(client):
    with patch(
        "app.tools.builtin.subprocess.run",
        side_effect=subprocess.TimeoutExpired(
            cmd="python",
            timeout=5,
        ),
    ):
        response = execute_tool(
            client,
            "python_exec",
            {"code": "print('Timeout test')"},
        )

    assert response.status_code == 400
    assert "exceeded" in response.json()["detail"]


def test_python_code_length_limit(client):
    response = execute_tool(
        client,
        "python_exec",
        {"code": "a" * 10001},
    )

    assert response.status_code == 400
    assert "10,000" in response.json()["detail"]


def test_python_empty_output():
    result = execute_python("pass")

    assert result["stdout"] == ""
    assert result["stderr"] == ""
    assert result["return_code"] == 0


# ==========================================
# NEWS SEARCH TESTS
# ==========================================


SAMPLE_RSS = """
<rss version="2.0">
    <channel>
        <title>Test News</title>
        <item>
            <title>Artificial Intelligence Update</title>
            <link>https://example.com/ai</link>
            <pubDate>Mon, 14 Dec 2026 10:00:00 GMT</pubDate>
        </item>
        <item>
            <title>Python Development News</title>
            <link>https://example.com/python</link>
            <pubDate>Mon, 14 Dec 2026 11:00:00 GMT</pubDate>
        </item>
        <item>
            <title>Machine Learning Research</title>
            <link>https://example.com/ml</link>
            <pubDate>Mon, 14 Dec 2026 12:00:00 GMT</pubDate>
        </item>
    </channel>
</rss>
"""


def create_news_response(content):
    return httpx.Response(
        status_code=200,
        text=content,
        request=httpx.Request(
            "GET",
            "https://news.google.com/rss/search",
        ),
    )


def test_news_search_success(client):
    mock_response = create_news_response(SAMPLE_RSS)

    with patch(
        "app.tools.builtin.httpx.AsyncClient.get",
        new_callable=AsyncMock,
        return_value=mock_response,
    ) as mock_get:
        response = execute_tool(
            client,
            "news_search",
            {"query": "Artificial Intelligence", "limit": 3},
        )

    assert response.status_code == 200

    result = response.json()["result"]

    assert result["query"] == "Artificial Intelligence"
    assert len(result["articles"]) == 3

    first = result["articles"][0]

    assert first["title"] == "Artificial Intelligence Update"
    assert first["link"] == "https://example.com/ai"
    assert first["published"]

    mock_get.assert_awaited_once()


def test_news_result_limit(client):
    with patch(
        "app.tools.builtin.httpx.AsyncClient.get",
        new_callable=AsyncMock,
        return_value=create_news_response(SAMPLE_RSS),
    ):
        response = execute_tool(
            client,
            "news_search",
            {"query": "Python", "limit": 1},
        )

    assert response.status_code == 200
    assert len(response.json()["result"]["articles"]) == 1


@pytest.mark.parametrize("limit", [0, 11, -1])
def test_invalid_news_limit(client, limit):
    with patch(
        "app.tools.builtin.httpx.AsyncClient.get",
        new_callable=AsyncMock,
    ) as mock_get:
        response = execute_tool(
            client,
            "news_search",
            {"query": "AI", "limit": limit},
        )

    assert response.status_code == 400
    assert "between 1 and 10" in response.json()["detail"]

    mock_get.assert_not_called()


def test_empty_news_results(client):
    empty_rss = "<rss><channel></channel></rss>"

    with patch(
        "app.tools.builtin.httpx.AsyncClient.get",
        new_callable=AsyncMock,
        return_value=create_news_response(empty_rss),
    ):
        response = execute_tool(
            client,
            "news_search",
            {"query": "Unknown topic", "limit": 5},
        )

    assert response.status_code == 200
    assert response.json()["result"]["articles"] == []


def test_news_api_failure(client):
    with patch(
        "app.tools.builtin.httpx.AsyncClient.get",
        new_callable=AsyncMock,
        side_effect=httpx.ConnectError("Network unavailable"),
    ):
        response = execute_tool(
            client,
            "news_search",
            {"query": "AI", "limit": 5},
        )

    assert response.status_code == 400
    assert "Network unavailable" in response.json()["detail"]


def test_news_invalid_xml(client):
    with patch(
        "app.tools.builtin.httpx.AsyncClient.get",
        new_callable=AsyncMock,
        return_value=create_news_response("Invalid XML"),
    ):
        response = execute_tool(
            client,
            "news_search",
            {"query": "AI", "limit": 5},
        )

    assert response.status_code == 400


# ==========================================
# TOOL API VALIDATION TESTS
# ==========================================


def test_unknown_tool(client):
    response = execute_tool(
        client,
        "nonexistent_tool",
        {},
    )

    assert response.status_code == 404
    assert "Unknown tool" in response.json()["detail"]


def test_missing_tool_arguments(client):
    response = execute_tool(
        client,
        "calculator",
        {},
    )

    assert response.status_code == 400


def test_invalid_argument_type(client):
    response = execute_tool(
        client,
        "calculator",
        {"expression": 123},
    )

    assert response.status_code == 400


def test_unexpected_tool_argument(client):
    response = execute_tool(
        client,
        "calculator",
        {
            "expression": "2 + 2",
            "unexpected": True,
        },
    )

    assert response.status_code == 400


def test_tool_schemas_hide_handlers(client):
    response = client.get(BASE_URL)

    assert response.status_code == 200

    for tool in response.json()["tools"]:
        assert tool["type"] == "function"
        assert "handler" not in tool
        assert "name" in tool["function"]
        assert "parameters" in tool["function"]


# ==========================================
# TOOL REGISTRY UNIT TESTS
# ==========================================


def test_duplicate_tool_registration():
    registry = ToolRegistry()

    registry.register(
        "sample",
        "Sample tool",
        {"type": "object"},
        lambda: "success",
    )

    with pytest.raises(
        ValueError,
        match="Tool already registered",
    ):
        registry.register(
            "sample",
            "Duplicate tool",
            {"type": "object"},
            lambda: "duplicate",
        )


def test_registry_names():
    registry = ToolRegistry()

    registry.register(
        "sample",
        "Sample tool",
        {"type": "object"},
        lambda: "success",
    )

    assert registry.names() == ["sample"]


@pytest.mark.asyncio
async def test_registry_sync_execution():
    registry = ToolRegistry()

    registry.register(
        "add",
        "Add two numbers",
        {"type": "object"},
        lambda a, b: a + b,
    )

    result = await registry.execute(
        "add",
        {"a": 10, "b": 20},
    )

    assert result == 30


@pytest.mark.asyncio
async def test_registry_async_execution():
    registry = ToolRegistry()

    async def handler(value):
        return value * 2

    registry.register(
        "double",
        "Double a number",
        {"type": "object"},
        handler,
    )

    result = await registry.execute(
        "double",
        {"value": 10},
    )

    assert result == 20


@pytest.mark.asyncio
async def test_registry_unknown_tool():
    registry = ToolRegistry()

    with pytest.raises(KeyError, match="Unknown tool"):
        await registry.execute("missing", {})
