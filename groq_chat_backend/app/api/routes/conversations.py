from fastapi import APIRouter, HTTPException

from app.services.chat_service import ChatService

router = APIRouter(prefix="/api/v1/conversations", tags=["Conversations"])


@router.get("", summary="List conversations")
async def list_conversations():
    """Return conversations ordered by most recently updated."""
    return {"items": await ChatService().list_conversations()}


@router.get("/{conversation_id}", summary="Get conversation history")
async def get_conversation(conversation_id: str):
    """Return a conversation and all persisted messages."""
    result = await ChatService().history(conversation_id)
    if result is None:
        raise HTTPException(404, "Conversation not found")
    return result


@router.delete("/{conversation_id}", summary="Delete a conversation")
async def delete_conversation(conversation_id: str):
    """Delete a conversation and its messages."""
    if not await ChatService().delete_conversation(conversation_id):
        raise HTTPException(404, "Conversation not found")
    return {"deleted": True, "conversation_id": conversation_id}
