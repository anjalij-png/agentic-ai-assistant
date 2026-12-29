from typing import Any

from groq import AsyncGroq, BadRequestError

from app.core.config import get_settings


class ToolUseError(RuntimeError):
    """Raised when Groq attempts an invalid tool call."""


class GroqService:
    """Lazy async wrapper around Groq chat completions."""

    def __init__(self) -> None:
        settings = get_settings()
        self.model = settings.groq_model
        self._client: AsyncGroq | None = None

    @property
    def client(self) -> AsyncGroq:
        if self._client is None:
            self._client = AsyncGroq(
                api_key=get_settings().groq_api_key or "missing-api-key",
                timeout=get_settings().groq_timeout_seconds,
            )

        return self._client

    async def complete(self, **kwargs: Any):
        if not get_settings().groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured. Set it in your .env file.")

        try:
            return await self.client.chat.completions.create(
                model=self.model,
                **kwargs,
            )

        except BadRequestError as exc:
            if "tool_use_failed" in str(exc):
                raise ToolUseError(
                    "The model attempted an unavailable or invalid tool call."
                ) from exc

            raise
