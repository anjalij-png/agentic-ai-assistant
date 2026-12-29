import json
from typing import Any, cast

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from groq import AsyncStream
from groq.types.chat import ChatCompletionChunk, ChatCompletionMessageParam

from app.core.config import get_settings
from app.db.database import connect
from app.llm.groq_client import GroqService
from app.models.schemas import ChatRequest, ChatResponse
from app.services.chat_service import ChatService

router = APIRouter(
    prefix="/api/v1/chat",
    tags=["Chat"],
)


@router.post(
    "",
    response_model=ChatResponse,
    summary="Send a chat message",
)
async def chat(body: ChatRequest):
    """Create or continue a conversation."""

    try:
        return await ChatService().chat(**body.model_dump())

    except Exception as exc:
        raise HTTPException(
            status_code=502 if isinstance(exc, RuntimeError) else 500,
            detail=str(exc),
        ) from exc


@router.post(
    "/stream",
    summary="Stream a chat completion using Server-Sent Events",
)
async def stream_chat(body: ChatRequest):
    """Stream text deltas and persist completed conversations."""

    async def events():
        try:
            service = ChatService()

            cid = await service._ensure_conversation(
                body.conversation_id,
                body.message,
            )

            async with connect() as db:
                cur = await db.execute(
                    """
                    SELECT role, content
                    FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id
                    LIMIT 100
                    """,
                    (cid,),
                )

                history = [dict(row) for row in await cur.fetchall()]

            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (body.system_prompt or "You are a helpful assistant."),
                }
            ]

            messages.extend(history)

            messages.append(
                {
                    "role": "user",
                    "content": body.message,
                }
            )

            if not get_settings().groq_api_key:
                raise RuntimeError("GROQ_API_KEY is not configured")

            # Streaming currently supports text only.
            # Use /api/v1/chat for tool execution.

            response = await service.llm.client.chat.completions.create(
                model=service.llm.model,
                messages=cast(
                    list[ChatCompletionMessageParam],
                    messages,
                ),
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                stream=True,
            )

            stream = cast(
                AsyncStream[ChatCompletionChunk],
                response,
            )

            chunks: list[str] = []

            async for chunk in stream:
                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta.content or ""

                if delta:
                    chunks.append(delta)

                    payload: dict[str, Any] = {
                        "delta": delta,
                        "conversation_id": cid,
                    }

                    yield f"data: {json.dumps(payload)}\n\n"

            answer = "".join(chunks)

            await service._save(
                cid,
                "user",
                body.message,
            )

            await service._save(
                cid,
                "assistant",
                answer,
            )

            payload = {
                "done": True,
                "conversation_id": cid,
            }

            yield f"data: {json.dumps(payload)}\n\n"

        except Exception as exc:  # noqa: BLE001
            payload = {
                "error": str(exc),
            }

            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/models",
    summary="Get configured Groq model",
)
async def get_model():
    """Return the configured model identifier."""

    return {
        "model": GroqService().model,
    }
