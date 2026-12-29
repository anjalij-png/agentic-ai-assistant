import asyncio
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.schemas import OCRResponse, UploadOut
from app.services.file_service import extract_text, run_ocr, save_upload

router = APIRouter(
    prefix="/api/v1/files",
    tags=["Files and OCR"],
)


@router.post(
    "/upload",
    response_model=UploadOut,
    summary="Upload a supported file",
)
async def upload_file(
    file: Annotated[UploadFile, File(...)],
):
    """Upload PDF, DOCX, TXT, CSV or supported image files to local storage."""

    try:
        return await save_upload(file)

    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get(
    "/{file_id}/text",
    response_model=OCRResponse,
    summary="Extract text from an uploaded document",
)
async def get_file_text(file_id: str):
    """Extract embedded text from PDF, DOCX, TXT or CSV; this is not RAG."""

    try:
        return await asyncio.to_thread(
            extract_text,
            file_id,
        )

    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post(
    "/{file_id}/ocr",
    response_model=OCRResponse,
    summary="Run OCR on an uploaded image or PDF",
)
async def ocr_file(file_id: str):
    """Run Tesseract OCR on an image or rasterized PDF pages."""

    try:
        return await asyncio.to_thread(
            run_ocr,
            file_id,
        )

    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc
