from fastapi import APIRouter, HTTPException

from app.models.schemas import MemoryRequest
from app.services.memory_service import memory_get, memory_list, memory_set

router = APIRouter(prefix="/api/v1/memory", tags=["Memory"])


@router.get("", summary="List stored memory items")
async def list_memory():
    """List key/value memory items stored in SQLite."""
    return {"items": await memory_list()}


@router.get("/{key}", summary="Get a memory item")
async def get_memory(key: str):
    """Get one memory item by key."""
    result = await memory_get(key)
    if result is None:
        raise HTTPException(404, "Memory item not found")
    return result


@router.put("", summary="Create or update a memory item")
async def put_memory(body: MemoryRequest):
    """Create or replace one key/value memory item."""
    return await memory_set(body.key, body.value)
