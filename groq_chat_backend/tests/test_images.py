from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from app.services import image_service

BASE_URL = "/api/v1/images"


def fake_generate(prompt, width, height, path):
    """Generate a test image without loading OpenVINO."""
    with Image.new("RGB", (width, height), "blue") as image:
        image.save(path, format="PNG")


@pytest.fixture
def mock_generation(monkeypatch):
    mock = Mock(side_effect=fake_generate)

    monkeypatch.setattr(
        image_service,
        "_generate_local_image",
        mock,
    )

    return mock


def test_generate_image_success(client, mock_generation):
    response = client.post(
        f"{BASE_URL}/generate",
        json={
            "prompt": "A beautiful mountain landscape",
            "size": "512x512",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["provider"] == "local-openvino"
    assert data["model"]
    assert data["image_url"].startswith(f"{BASE_URL}/generated/generated-")
    assert data["image_url"].endswith(".png")

    mock_generation.assert_called_once()


def test_generated_image_retrieval(client, mock_generation):
    response = client.post(
        f"{BASE_URL}/generate",
        json={
            "prompt": "A sunset",
            "size": "512x512",
        },
    )

    assert response.status_code == 200

    image_url = response.json()["image_url"]
    retrieved = client.get(image_url)

    assert retrieved.status_code == 200
    assert retrieved.headers["content-type"] == "image/png"
    assert retrieved.content.startswith(b"\x89PNG")


def test_empty_prompt_rejected(client, mock_generation):
    response = client.post(
        f"{BASE_URL}/generate",
        json={
            "prompt": "",
            "size": "512x512",
        },
    )

    assert response.status_code == 422
    mock_generation.assert_not_called()


def test_whitespace_prompt_rejected(client, mock_generation):
    response = client.post(
        f"{BASE_URL}/generate",
        json={
            "prompt": "   ",
            "size": "512x512",
        },
    )

    assert response.status_code == 502
    assert "prompt cannot be empty" in (response.json()["detail"].lower())

    mock_generation.assert_not_called()


def test_unsupported_image_size(client, mock_generation):
    response = client.post(
        f"{BASE_URL}/generate",
        json={
            "prompt": "A mountain",
            "size": "1024x1024",
        },
    )

    assert response.status_code == 502
    assert "512x512" in response.json()["detail"]

    mock_generation.assert_not_called()


def test_missing_generated_image(client):
    response = client.get(f"{BASE_URL}/generated/generated-missing.png")

    assert response.status_code == 404


def test_invalid_generated_filename(client):
    response = client.get(f"{BASE_URL}/generated/private.txt")

    assert response.status_code == 404


def test_model_loading_failure(client, monkeypatch):
    monkeypatch.setattr(
        image_service,
        "_pipeline",
        None,
    )

    with patch.object(
        image_service,
        "MODEL_PATH",
        Path("nonexistent-openvino-model"),
    ):
        response = client.post(
            f"{BASE_URL}/generate",
            json={
                "prompt": "A forest",
                "size": "512x512",
            },
        )

    assert response.status_code == 502
    assert "model not found" in (response.json()["detail"].lower())


def test_image_inference_failure(client, monkeypatch):
    mock = Mock(side_effect=RuntimeError("Inference failed"))

    monkeypatch.setattr(
        image_service,
        "_generate_local_image",
        mock,
    )

    response = client.post(
        f"{BASE_URL}/generate",
        json={
            "prompt": "A river",
            "size": "512x512",
        },
    )

    assert response.status_code == 502
    assert "Inference failed" in response.json()["detail"]


def test_unique_generated_filenames(client, mock_generation):
    payload = {
        "prompt": "A mountain",
        "size": "512x512",
    }

    first = client.post(
        f"{BASE_URL}/generate",
        json=payload,
    )

    second = client.post(
        f"{BASE_URL}/generate",
        json=payload,
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["image_url"] != second.json()["image_url"]


def test_image_tool_registered(client):
    response = client.get("/api/v1/tools")

    assert response.status_code == 200

    names = {tool["function"]["name"] for tool in response.json()["tools"]}

    assert "image_generate" in names


def test_image_tool_execution(client, mock_generation):
    response = client.post(
        "/api/v1/tools/image_generate/execute",
        json={
            "arguments": {
                "prompt": "A beautiful garden",
                "size": "512x512",
            }
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["tool"] == "image_generate"
    assert data["result"]["provider"] == "local-openvino"
    assert data["result"]["image_url"].endswith(".png")

    mock_generation.assert_called_once()


def test_pipeline_reuse(monkeypatch, tmp_path):
    fake_pipeline = Mock()

    monkeypatch.setattr(
        image_service,
        "_pipeline",
        None,
    )

    monkeypatch.setattr(
        image_service,
        "MODEL_PATH",
        tmp_path,
    )

    with patch.object(
        image_service.OVStableDiffusionPipeline,
        "from_pretrained",
        return_value=fake_pipeline,
    ) as loader:
        first = image_service._load_pipeline()
        second = image_service._load_pipeline()

    assert first is second
    assert first is fake_pipeline

    loader.assert_called_once_with(
        str(tmp_path),
        device="CPU",
    )


def test_local_inference_parameters(monkeypatch, tmp_path):
    fake_image = Mock()

    fake_pipeline = Mock(return_value=SimpleNamespace(images=[fake_image]))

    monkeypatch.setattr(
        image_service,
        "_load_pipeline",
        lambda: fake_pipeline,
    )

    output_path = tmp_path / "test.png"

    image_service._generate_local_image(
        "A mountain landscape",
        512,
        512,
        output_path,
    )

    fake_pipeline.assert_called_once_with(
        prompt="A mountain landscape",
        width=512,
        height=512,
        num_inference_steps=1,
        guidance_scale=0.0,
    )

    fake_image.save.assert_called_once_with(
        output_path,
        format="PNG",
    )
