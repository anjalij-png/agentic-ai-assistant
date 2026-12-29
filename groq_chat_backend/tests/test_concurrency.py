import asyncio
import threading
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from app.main import app
from app.tools.registry import ToolRegistry

TOOL_URL = "/api/v1/tools"
FILE_URL = "/api/v1/files"


def register_tool(registry, name, handler):
    registry.register(
        name,
        f"Test tool: {name}",
        {"type": "object"},
        handler,
    )


async def wait_until_started(event):
    started = await asyncio.to_thread(event.wait, 5)
    assert started, "Slow operation did not start"


# ==========================================
# TOOL REGISTRY CONCURRENCY TESTS
# ==========================================


@pytest.mark.asyncio
async def test_sync_tool_runs_in_worker_thread():
    registry = ToolRegistry()

    main_thread = threading.get_ident()

    def handler():
        return threading.get_ident()

    register_tool(registry, "sync_tool", handler)

    worker_thread = await registry.execute(
        "sync_tool",
        {},
    )

    assert worker_thread != main_thread


@pytest.mark.asyncio
async def test_async_tool_runs_on_event_loop():
    registry = ToolRegistry()

    main_thread = threading.get_ident()
    main_loop = asyncio.get_running_loop()

    async def handler():
        return (
            threading.get_ident(),
            asyncio.get_running_loop(),
        )

    register_tool(registry, "async_tool", handler)

    thread_id, event_loop = await registry.execute(
        "async_tool",
        {},
    )

    assert thread_id == main_thread
    assert event_loop is main_loop


@pytest.mark.asyncio
async def test_slow_tool_does_not_block_fast_tool():
    registry = ToolRegistry()

    started = threading.Event()
    release = threading.Event()

    def slow_handler():
        started.set()

        if not release.wait(timeout=5):
            raise TimeoutError("Slow tool was not released")

        return "slow completed"

    def fast_handler():
        return "fast completed"

    register_tool(registry, "slow", slow_handler)
    register_tool(registry, "fast", fast_handler)

    slow_task = asyncio.create_task(registry.execute("slow", {}))

    try:
        await wait_until_started(started)

        fast_result = await asyncio.wait_for(
            registry.execute("fast", {}),
            timeout=3,
        )

        assert fast_result == "fast completed"
        assert not slow_task.done()

    finally:
        release.set()
        await asyncio.gather(
            slow_task,
            return_exceptions=True,
        )

    assert slow_task.result() == "slow completed"


@pytest.mark.asyncio
async def test_multiple_sync_tools_execute_concurrently():
    registry = ToolRegistry()

    barrier = threading.Barrier(3)

    def handler(value):
        barrier.wait(timeout=5)
        return value * 2

    register_tool(registry, "double", handler)

    results = await asyncio.gather(
        registry.execute("double", {"value": 10}),
        registry.execute("double", {"value": 20}),
        registry.execute("double", {"value": 30}),
    )

    assert results == [20, 40, 60]


@pytest.mark.asyncio
async def test_sync_tool_exception_propagates():
    registry = ToolRegistry()

    def handler():
        raise ValueError("Synchronous tool failed")

    register_tool(registry, "failure", handler)

    with pytest.raises(
        ValueError,
        match="Synchronous tool failed",
    ):
        await registry.execute("failure", {})


@pytest.mark.asyncio
async def test_sync_handler_returning_awaitable():
    registry = ToolRegistry()

    async def async_result():
        return "awaitable completed"

    def handler():
        return async_result()

    register_tool(registry, "awaitable_tool", handler)

    result = await registry.execute(
        "awaitable_tool",
        {},
    )

    assert result == "awaitable completed"


# ==========================================
# API CONCURRENCY TESTS
# ==========================================


@pytest.mark.asyncio
async def test_concurrent_calculator_requests(client):
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as async_client:

        async def calculate(value):
            return await async_client.post(
                f"{TOOL_URL}/calculator/execute",
                json={"arguments": {"expression": f"{value} * 2"}},
            )

        responses = await asyncio.gather(*(calculate(value) for value in range(10)))

    assert all(response.status_code == 200 for response in responses)

    results = [response.json()["result"]["result"] for response in responses]

    assert results == [value * 2 for value in range(10)]


# ==========================================
# FILE PROCESSING CONCURRENCY TESTS
# ==========================================


@pytest.mark.parametrize(
    ("operation", "method", "patch_target"),
    [
        (
            "text",
            "GET",
            "app.api.routes.files.extract_text",
        ),
        (
            "ocr",
            "POST",
            "app.api.routes.files.run_ocr",
        ),
    ],
)
@pytest.mark.asyncio
async def test_file_processing_does_not_block_health(
    client,
    operation,
    method,
    patch_target,
):
    started = threading.Event()
    release = threading.Event()

    def slow_processing(file_id):
        started.set()

        if not release.wait(timeout=5):
            raise TimeoutError("Processing was not released")

        return {
            "filename": "test.pdf",
            "text": "Processing completed",
            "pages": 1,
        }

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as async_client:
        with patch(
            patch_target,
            side_effect=slow_processing,
        ):
            processing_task = asyncio.create_task(
                async_client.request(
                    method,
                    f"{FILE_URL}/test-file/{operation}",
                )
            )

            try:
                await wait_until_started(started)

                health_response = await asyncio.wait_for(
                    async_client.get("/health"),
                    timeout=3,
                )

                assert health_response.status_code == 200
                assert not processing_task.done()

            finally:
                release.set()
                await asyncio.gather(
                    processing_task,
                    return_exceptions=True,
                )

            response = processing_task.result()

    assert response.status_code == 200
    assert response.json()["text"] == "Processing completed"


@pytest.mark.asyncio
async def test_file_upload_does_not_block_health(client):
    started = threading.Event()
    release = threading.Event()

    original_write_bytes = Path.write_bytes

    def slow_write(path, data):
        started.set()

        if not release.wait(timeout=5):
            raise TimeoutError("File write was not released")

        return original_write_bytes(path, data)

    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as async_client:
        with patch.object(
            Path,
            "write_bytes",
            new=slow_write,
        ):
            upload_task = asyncio.create_task(
                async_client.post(
                    f"{FILE_URL}/upload",
                    files={
                        "file": (
                            "concurrency.txt",
                            b"Concurrent file upload",
                            "text/plain",
                        )
                    },
                )
            )

            try:
                await wait_until_started(started)

                health_response = await asyncio.wait_for(
                    async_client.get("/health"),
                    timeout=3,
                )

                assert health_response.status_code == 200
                assert not upload_task.done()

            finally:
                release.set()
                await asyncio.gather(
                    upload_task,
                    return_exceptions=True,
                )

            response = upload_task.result()

    assert response.status_code == 200
    assert response.json()["filename"] == "concurrency.txt"
