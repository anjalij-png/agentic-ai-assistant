import io
from unittest.mock import patch

from PIL import Image, ImageDraw

from app.core.config import get_settings

BASE_URL = "/api/v1/files"


def create_test_image():
    image = Image.new("RGB", (800, 200), "white")
    draw = ImageDraw.Draw(image)

    draw.text(
        (20, 80),
        "Artificial Intelligence and Python",
        fill="black",
    )

    return image


def upload_file(client, filename, content, content_type):
    response = client.post(
        f"{BASE_URL}/upload",
        files={"file": (filename, content, content_type)},
    )

    assert response.status_code == 200
    return response.json()["file_id"]


def test_image_ocr(client):
    buffer = io.BytesIO()
    create_test_image().save(buffer, format="PNG")

    file_id = upload_file(
        client,
        "test.png",
        buffer.getvalue(),
        "image/png",
    )

    with patch(
        "pytesseract.image_to_string",
        return_value="Artificial Intelligence and Python",
    ) as mock_ocr:
        response = client.post(f"{BASE_URL}/{file_id}/ocr")

    assert response.status_code == 200
    assert response.json()["text"] == ("Artificial Intelligence and Python")
    assert response.json()["pages"] is None
    mock_ocr.assert_called_once()


def test_scanned_pdf_ocr(client):
    buffer = io.BytesIO()
    create_test_image().save(buffer, format="PDF")

    file_id = upload_file(
        client,
        "scanned.pdf",
        buffer.getvalue(),
        "application/pdf",
    )

    with patch(
        "pytesseract.image_to_string",
        return_value="Artificial Intelligence and Python",
    ) as mock_ocr:
        response = client.post(f"{BASE_URL}/{file_id}/ocr")

    assert response.status_code == 200
    assert "Artificial Intelligence" in response.json()["text"]
    assert response.json()["pages"] == 1
    mock_ocr.assert_called_once()


def test_multipage_pdf_ocr(client):
    buffer = io.BytesIO()

    first = create_test_image()
    second = create_test_image()

    first.save(
        buffer,
        format="PDF",
        save_all=True,
        append_images=[second],
    )

    file_id = upload_file(
        client,
        "multipage.pdf",
        buffer.getvalue(),
        "application/pdf",
    )

    with patch(
        "pytesseract.image_to_string",
        side_effect=["First page", "Second page"],
    ) as mock_ocr:
        response = client.post(f"{BASE_URL}/{file_id}/ocr")

    assert response.status_code == 200
    assert response.json()["pages"] == 2
    assert response.json()["text"] == "First page\nSecond page"
    assert mock_ocr.call_count == 2


def test_missing_file_ocr(client):
    response = client.post(f"{BASE_URL}/nonexistent-file/ocr")

    assert response.status_code == 404


def test_unsupported_file_ocr(client):
    file_id = upload_file(
        client,
        "test.txt",
        b"This is a text document",
        "text/plain",
    )

    response = client.post(f"{BASE_URL}/{file_id}/ocr")

    assert response.status_code == 400


def test_ocr_image_pixel_limit(client, monkeypatch):
    monkeypatch.setenv("MAX_IMAGE_PIXELS", "10000")
    get_settings.cache_clear()

    try:
        buffer = io.BytesIO()
        create_test_image().save(buffer, format="PNG")

        file_id = upload_file(
            client,
            "large.png",
            buffer.getvalue(),
            "image/png",
        )

        with patch("pytesseract.image_to_string") as mock_ocr:
            response = client.post(f"{BASE_URL}/{file_id}/ocr")

        assert response.status_code == 400
        assert "pixel limit" in response.json()["detail"].lower()
        mock_ocr.assert_not_called()

    finally:
        get_settings.cache_clear()


def test_ocr_engine_failure(client):
    buffer = io.BytesIO()
    create_test_image().save(buffer, format="PNG")

    file_id = upload_file(
        client,
        "test.png",
        buffer.getvalue(),
        "image/png",
    )

    with patch(
        "pytesseract.image_to_string",
        side_effect=RuntimeError("OCR engine failed"),
    ):
        response = client.post(f"{BASE_URL}/{file_id}/ocr")

    assert response.status_code == 400
    assert "OCR engine failed" in response.json()["detail"]


def test_empty_ocr_result(client):
    buffer = io.BytesIO()
    Image.new("RGB", (200, 200), "white").save(buffer, format="PNG")

    file_id = upload_file(
        client,
        "blank.png",
        buffer.getvalue(),
        "image/png",
    )

    with patch(
        "pytesseract.image_to_string",
        return_value="",
    ):
        response = client.post(f"{BASE_URL}/{file_id}/ocr")

    assert response.status_code == 200
    assert response.json()["text"] == ""
