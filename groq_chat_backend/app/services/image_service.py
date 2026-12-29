"""Local image generation using SD-Turbo and OpenVINO."""

import asyncio
import threading
import uuid
from pathlib import Path

from optimum.intel.openvino import OVStableDiffusionPipeline  # type: ignore[import-untyped]

from app.core.config import get_settings

MODEL_PATH = Path("./models/sd-turbo-openvino")

_pipeline = None
_lock = threading.Lock()


def _load_pipeline():
    global _pipeline

    if _pipeline is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("Local OpenVINO model not found.")

        _pipeline = OVStableDiffusionPipeline.from_pretrained(
            str(MODEL_PATH),
            device="CPU",
        )

    return _pipeline


def _generate_local_image(
    prompt: str,
    width: int,
    height: int,
    path: Path,
) -> None:

    with _lock:
        pipeline = _load_pipeline()

        image = pipeline(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=1,
            guidance_scale=0.0,
        ).images[0]

        image.save(path, format="PNG")


async def generate_image(
    prompt: str,
    size: str | None = None,
) -> dict:

    settings = get_settings()

    if not prompt.strip():
        raise ValueError("Image prompt cannot be empty.")

    image_size = size or settings.image_size

    if image_size != "512x512":
        raise ValueError("Currently supported image size is 512x512.")

    width, height = 512, 512

    await asyncio.to_thread(
        settings.upload_dir.mkdir,
        parents=True,
        exist_ok=True,
    )

    filename = f"generated-{uuid.uuid4()}.png"
    path = settings.upload_dir / filename

    try:
        await asyncio.to_thread(
            _generate_local_image,
            prompt,
            width,
            height,
            path,
        )

    except Exception as exc:
        raise RuntimeError(f"Local image generation failed: {exc}") from exc

    return {
        "provider": "local-openvino",
        "model": settings.image_model,
        "image_url": f"/api/v1/images/generated/{filename}",
        "revised_prompt": None,
    }
