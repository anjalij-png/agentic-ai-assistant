from fastapi import APIRouter, HTTPException

from app.models.schemas import ToolRequest, ToolResponse
from app.tools.builtin import build_registry

router = APIRouter(prefix="/api/v1/tools", tags=["Tools"])


@router.get("", summary="List available tools")
async def list_tools():
    """List built-in tools and their function schemas."""
    registry = build_registry()
    return {"tools": registry.groq_schemas()}


@router.post("/{tool_name}/execute", response_model=ToolResponse, summary="Execute a built-in tool")
async def execute_tool(tool_name: str, body: ToolRequest):
    """Execute one named tool with JSON arguments."""
    try:
        result = await build_registry().execute(tool_name, body.arguments)
        return {"tool": tool_name, "result": result}
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc
