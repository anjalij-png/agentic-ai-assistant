import asyncio
import csv
import threading
import uuid
from pathlib import Path

import pytesseract  # type: ignore[import-untyped]
from docx import Document
from fastapi import UploadFile
from pypdf import PdfReader

from app.core.config import get_settings

_PDF_OCR_LOCK = threading.Lock()

ALLOWED = {
    ".pdf": {"application/pdf"},
    ".docx": {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
    ".txt": {"text/plain"},
    ".csv": {
        "text/csv",
        "application/vnd.ms-excel",
        "application/octet-stream",
    },
    ".png": {"image/png"},
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".tif": {"image/tiff"},
    ".tiff": {"image/tiff"},
    ".bmp": {"image/bmp"},
}


async def save_upload(file: UploadFile) -> dict:
    settings = get_settings()
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in ALLOWED:
        raise ValueError(
            "Unsupported file extension. Allowed: PDF, DOCX, TXT, CSV and common images."
        )

    if file.content_type not in ALLOWED[suffix]:
        raise ValueError(f"Content type {file.content_type!r} does not match {suffix}")

    data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)

    if not data:
        raise ValueError("Uploaded file is empty")

    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"File exceeds {settings.max_upload_mb} MB limit")

    if suffix == ".pdf" and not data.startswith(b"%PDF"):
        raise ValueError("Invalid PDF signature")

    if suffix == ".png" and not data.startswith(b"\x89PNG"):
        raise ValueError("Invalid PNG signature")

    if suffix in {".jpg", ".jpeg"} and not data.startswith(b"\xff\xd8"):
        raise ValueError("Invalid JPEG signature")

    await asyncio.to_thread(
        settings.upload_dir.mkdir,
        parents=True,
        exist_ok=True,
    )

    file_id = str(uuid.uuid4())
    target = settings.upload_dir / f"{file_id}{suffix}"

    await asyncio.to_thread(
        target.write_bytes,
        data,
    )

    return {
        "file_id": file_id,
        "filename": Path(file.filename or target.name).name,
        "content_type": (file.content_type or "application/octet-stream"),
        "size_bytes": len(data),
        "stored_path": str(target),
    }


def _locate(file_id: str) -> Path:
    directory = get_settings().upload_dir.resolve()

    matches = list(directory.glob(f"{file_id}.*"))

    if not matches:
        raise FileNotFoundError("Uploaded file not found")

    path = matches[0].resolve()

    if path.parent != directory:
        raise ValueError("Invalid file path")

    return path


def extract_text(file_id: str) -> dict:
    path = _locate(file_id)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(path))

        return {
            "filename": path.name,
            "text": "\n".join(page.extract_text() or "" for page in reader.pages),
            "pages": len(reader.pages),
        }

    if suffix == ".docx":
        doc = Document(str(path))

        return {
            "filename": path.name,
            "text": "\n".join(paragraph.text for paragraph in doc.paragraphs),
            "pages": None,
        }

    if suffix == ".txt":
        return {
            "filename": path.name,
            "text": path.read_text(
                encoding="utf-8",
                errors="replace",
            ),
            "pages": None,
        }

    if suffix == ".csv":
        with path.open(
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            rows = list(csv.reader(handle))

        return {
            "filename": path.name,
            "text": "\n".join(", ".join(row) for row in rows),
            "pages": None,
        }

    raise ValueError("Text extraction supports PDF, DOCX, TXT and CSV")


def run_ocr(file_id: str) -> dict:
    from PIL import Image

    settings = get_settings()

    if settings.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    path = _locate(file_id)

    # PDF OCR
    if path.suffix.lower() == ".pdf":
        import pymupdf

        texts: list[str] = []

        # Serialize PDF OCR because PyMuPDF does not support
        # concurrent multithreaded document processing.
        with _PDF_OCR_LOCK, pymupdf.open(path) as pdf:
            for page in pdf:
                pix = page.get_pixmap(
                    matrix=pymupdf.Matrix(2, 2),
                    alpha=False,
                )

                with Image.frombytes(
                    "RGB",
                    (pix.width, pix.height),
                    pix.samples,
                ) as image:
                    texts.append(pytesseract.image_to_string(image))

            pages = len(pdf)

        return {
            "filename": path.name,
            "text": "\n".join(texts),
            "pages": pages,
        }

    # Image OCR
    with Image.open(path) as image:
        if image.width * image.height > settings.max_image_pixels:
            raise ValueError("Image dimensions exceed configured pixel limit")

        return {
            "filename": path.name,
            "text": pytesseract.image_to_string(image),
            "pages": None,
        }
