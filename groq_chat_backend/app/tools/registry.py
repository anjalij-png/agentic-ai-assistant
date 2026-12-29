import asyncio
import inspect
from collections.abc import Callable
from typing import Any


class ToolRegistry:
    """Register and execute named application tools."""

    def __init__(self) -> None:
        self._tools: dict[str, dict[str, Any]] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable,
    ):
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")

        self._tools[name] = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
            "handler": handler,
        }

    def groq_schemas(self) -> list[dict[str, Any]]:
        return [{k: v for k, v in item.items() if k != "handler"} for item in self._tools.values()]

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> Any:
        """Execute tools without blocking the event loop."""

        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")

        handler = self._tools[name]["handler"]

        if inspect.iscoroutinefunction(handler):
            return await handler(**arguments)

        result = await asyncio.to_thread(
            handler,
            **arguments,
        )

        if inspect.isawaitable(result):
            return await result

        return result

    def names(self) -> list[str]:
        return list(self._tools)
