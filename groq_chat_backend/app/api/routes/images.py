from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.core.config import get_settings
from app.models.schemas import ImageGenerationRequest, ImageGenerationResponse
from app.services.image_service import generate_image

router = APIRouter(prefix="/api/v1/images", tags=["Image generation"])


@router.post(
    "/generate",
    response_model=ImageGenerationResponse,
    summary="Generate an image through configured image provider",
)
async def create_image(body: ImageGenerationRequest):
    """Generate an image using the separately configured OpenAI-compatible image provider."""
    try:
        return await generate_image(body.prompt, body.size)
    except Exception as exc:
        raise HTTPException(502, str(exc)) from exc


@router.get("/generated/{filename}", summary="Retrieve an image generated and saved locally")
async def get_generated_image(filename: str):
    """Serve generated PNG files from the private generated-image filename namespace."""
    if (
        not filename.startswith("generated-")
        or Path(filename).name != filename
        or not filename.endswith(".png")
    ):
        raise HTTPException(404, "Generated image not found")
    path = (get_settings().upload_dir / filename).resolve()
    if path.parent != get_settings().upload_dir.resolve() or not path.is_file():
        raise HTTPException(404, "Generated image not found")
    return FileResponse(path, media_type="image/png", filename=filename)
