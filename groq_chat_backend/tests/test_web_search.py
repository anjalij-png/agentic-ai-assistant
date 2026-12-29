"""Offline tests for the DDGS web search tool."""

from unittest.mock import patch

import pytest

from app.tools.builtin import build_registry, web_search


def item(
    url: str = "https://example.org/article", title: str = "Article", body: str = "Description"
) -> dict[str, str]:
    return {"href": url, "title": title, "body": body}


def test_success():
    with patch("app.tools.builtin.DDGS") as ddgs:
        ddgs.return_value.text.return_value = [item()]
        result = web_search("  AI  ", limit=1)
        assert result == {
            "source": "DDGS",
            "query": "AI",
            "region": "in-en",
            "result_count": 1,
            "results": [
                {
                    "title": "Article",
                    "url": "https://example.org/article",
                    "description": "Description",
                }
            ],
            "warning": None,
        }
        ddgs.return_value.text.assert_called_once_with(
            "AI", region="in-en", safesearch="moderate", max_results=1, backend="auto"
        )


@pytest.mark.parametrize("query", ["", " ", "\n\t"])
def test_empty_query(query: str):
    with pytest.raises(ValueError, match="cannot be empty"):
        web_search(query)


def test_long_query():
    with pytest.raises(ValueError, match="too long"):
        web_search("a" * 501)


@pytest.mark.parametrize("limit", [-1, 0, 11])
def test_invalid_limit(limit: int):
    with pytest.raises(ValueError, match="limit must be between"):
        web_search("AI", limit=limit)


@pytest.mark.parametrize(
    "url",
    [
        "/go/v1/token",
        "",
        "ftp://example.org",
        "https://",
        "https://user:pass@example.org",
        "https://example.org/a b",
        "https://[invalid",
    ],
)
def test_invalid_url(url: str):
    with patch("app.tools.builtin.DDGS") as ddgs:
        ddgs.return_value.text.return_value = [item(url), item()]
        result = web_search("AI", limit=1)
        assert result["result_count"] == 1
        assert result["results"][0]["url"] == "https://example.org/article"


def test_duplicate_removal():
    with patch("app.tools.builtin.DDGS") as ddgs:
        ddgs.return_value.text.return_value = [item(), item(), item("https://example.org/other")]
        result = web_search("AI", limit=2)
        assert result["result_count"] == 2
        assert len({entry["url"] for entry in result["results"]}) == 2


def test_text_cleaning_and_truncation():
    with patch("app.tools.builtin.DDGS") as ddgs:
        ddgs.return_value.text.return_value = [
            item(title="  A\n  " + "x" * 400, body="  B\t  " + "y" * 1200)
        ]
        entry = web_search("AI", limit=1)["results"][0]
        assert entry["title"] == ("A " + "x" * 400)[:300]
        assert entry["description"] == ("B " + "y" * 1200)[:1000]


def test_result_limit():
    with patch("app.tools.builtin.DDGS") as ddgs:
        ddgs.return_value.text.return_value = [item(f"https://example.org/{i}") for i in range(5)]
        assert web_search("AI", limit=2)["result_count"] == 2


def test_provider_fallback():
    with patch("app.tools.builtin.DDGS") as ddgs:
        search = ddgs.return_value.text
        search.side_effect = [RuntimeError("Unavailable"), [], [item()]]
        assert web_search("AI", limit=1)["result_count"] == 1
        assert [call.kwargs["backend"] for call in search.call_args_list] == [
            "auto",
            "duckduckgo",
            "bing",
        ]


def test_partial_results_across_backends():
    with patch("app.tools.builtin.DDGS") as ddgs:
        search = ddgs.return_value.text
        search.side_effect = [[item()], [item(), item("https://example.org/other")]]
        result = web_search("AI", limit=2)
        assert result["result_count"] == 2
        assert search.call_count == 2


def test_empty_results():
    with patch("app.tools.builtin.DDGS") as ddgs:
        ddgs.return_value.text.return_value = []
        result = web_search("AI")
        assert result["results"] == []
        assert result["result_count"] == 0
        assert result["warning"] == "No usable search results were retrieved."
        assert ddgs.return_value.text.call_count == 3


def test_all_providers_fail():
    with patch("app.tools.builtin.DDGS") as ddgs:
        ddgs.return_value.text.side_effect = RuntimeError("Internal provider error")
        result = web_search("AI")
        assert result["result_count"] == 0
        assert result["warning"] == "No usable search results were retrieved."
        assert ddgs.return_value.text.call_count == 3


def test_tool_registered():
    assert "web_search" in build_registry().names()


@pytest.mark.asyncio
async def test_registry_execution():
    with patch("app.tools.builtin.DDGS") as ddgs:
        ddgs.return_value.text.return_value = [item()]
        result = await build_registry().execute("web_search", {"query": "AI", "limit": 1})
        assert result["result_count"] == 1
