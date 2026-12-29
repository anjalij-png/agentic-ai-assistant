import io

from docx import Document
from reportlab.pdfgen import canvas

BASE_URL = "/api/v1/files"


def upload_file(client, filename, content, content_type):
    return client.post(
        f"{BASE_URL}/upload",
        files={"file": (filename, content, content_type)},
    )


def test_csv_upload_and_extraction(client):
    content = b"id,name,department\n1,Annu,Engineering\n2,Rahul,Finance\n"

    response = upload_file(client, "employees.csv", content, "text/csv")

    assert response.status_code == 200

    file_id = response.json()["file_id"]

    extracted = client.get(f"{BASE_URL}/{file_id}/text")

    assert extracted.status_code == 200
    assert "Annu" in extracted.json()["text"]
    assert "Engineering" in extracted.json()["text"]
    assert "Finance" in extracted.json()["text"]
    assert extracted.json()["pages"] is None


def test_docx_upload_and_extraction(client):
    buffer = io.BytesIO()

    document = Document()
    document.add_heading("AI Test Document", level=1)
    document.add_paragraph("Python is widely used for Artificial Intelligence.")
    document.save(buffer)

    response = upload_file(
        client,
        "test.docx",
        buffer.getvalue(),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    assert response.status_code == 200

    file_id = response.json()["file_id"]
    extracted = client.get(f"{BASE_URL}/{file_id}/text")

    assert extracted.status_code == 200
    assert "AI Test Document" in extracted.json()["text"]
    assert "Artificial Intelligence" in extracted.json()["text"]
    assert extracted.json()["pages"] is None


def test_pdf_upload_and_extraction(client):
    buffer = io.BytesIO()

    pdf = canvas.Canvas(buffer)
    pdf.drawString(100, 750, "Artificial Intelligence and Python")
    pdf.showPage()
    pdf.save()

    response = upload_file(
        client,
        "test.pdf",
        buffer.getvalue(),
        "application/pdf",
    )

    assert response.status_code == 200

    file_id = response.json()["file_id"]
    extracted = client.get(f"{BASE_URL}/{file_id}/text")

    assert extracted.status_code == 200
    assert "Artificial Intelligence" in extracted.json()["text"]
    assert extracted.json()["pages"] == 1


def test_empty_file_rejected(client):
    response = upload_file(client, "empty.txt", b"", "text/plain")

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_invalid_content_type_rejected(client):
    response = upload_file(client, "test.txt", b"Hello", "application/pdf")

    assert response.status_code == 400
    assert "content type" in response.json()["detail"].lower()


def test_invalid_pdf_signature(client):
    response = upload_file(client, "invalid.pdf", b"Not a PDF", "application/pdf")

    assert response.status_code == 400
    assert "Invalid PDF signature" in response.json()["detail"]


def test_invalid_png_signature(client):
    response = upload_file(client, "invalid.png", b"Not an image", "image/png")

    assert response.status_code == 400
    assert "Invalid PNG signature" in response.json()["detail"]


def test_invalid_jpeg_signature(client):
    response = upload_file(client, "invalid.jpg", b"Not an image", "image/jpeg")

    assert response.status_code == 400
    assert "Invalid JPEG signature" in response.json()["detail"]


def test_missing_file_extraction(client):
    response = client.get(f"{BASE_URL}/nonexistent-file/text")

    assert response.status_code == 404


def test_upload_metadata(client):
    content = b"Testing file metadata"

    response = upload_file(client, "metadata.txt", content, "text/plain")

    assert response.status_code == 200

    data = response.json()

    assert data["file_id"]
    assert data["filename"] == "metadata.txt"
    assert data["content_type"] == "text/plain"
    assert data["size_bytes"] == len(content)


def test_unique_file_ids(client):
    first = upload_file(client, "same.txt", b"First file", "text/plain")

    second = upload_file(client, "same.txt", b"Second file", "text/plain")

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["file_id"] != second.json()["file_id"]


def test_file_size_limit(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()

    try:
        content = b"a" * (1024 * 1024 + 1)

        response = upload_file(client, "large.txt", content, "text/plain")

        assert response.status_code == 400
        assert "exceeds" in response.json()["detail"].lower()
    finally:
        get_settings.cache_clear()
