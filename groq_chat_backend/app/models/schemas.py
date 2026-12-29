from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1, max_length=100_000, examples=["Explain Python async programming."]
    )
    conversation_id: str | None = None
    system_prompt: str | None = Field(default=None, max_length=10_000)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=2048, ge=1, le=32768)
    use_tools: bool = True


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    created_at: str


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[MessageOut] = []


class ChatResponse(BaseModel):
    conversation_id: str
    message: str
    model: str
    tool_calls: list[dict[str, Any]] = []


class ToolRequest(BaseModel):
    arguments: dict[str, Any] = Field(
        default_factory=dict, examples=[{"expression": "12 * (5 + 3)"}]
    )


class ToolResponse(BaseModel):
    tool: str
    result: Any


class UploadOut(BaseModel):
    file_id: str
    filename: str
    content_type: str
    size_bytes: int
    stored_path: str


class OCRResponse(BaseModel):
    filename: str
    text: str
    pages: int | None = None


class ImageGenerationRequest(BaseModel):
    prompt: str = Field(
        min_length=1, max_length=4000, examples=["A minimalist mountain landscape at sunrise"]
    )
    size: str | None = None


class ImageGenerationResponse(BaseModel):
    provider: str
    model: str
    image_url: str | None = None
    revised_prompt: str | None = None
    local_path: str | None = None


class MemoryRequest(BaseModel):
    key: str = Field(min_length=1, max_length=200, examples=["preferred_language"])
    value: str = Field(min_length=1, max_length=10_000, examples=["English"])


class MemoryItem(BaseModel):
    key: str
    value: str
    updated_at: str
