
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Groq Chat Backend"
    environment: str = "development"
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = 8000

    # IBM integration security
    integration_mode: bool = False
    backend_api_key: str = ""
    enable_python_execution: bool = True

    # Groq configuration
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_timeout_seconds: float = 90

    # Database and file storage
    database_path: Path = Path("./data/chat.db")
    upload_dir: Path = Path("./data/uploads")
    max_upload_mb: int = 25
    max_image_pixels: int = 25_000_000

    # News configuration
    news_api_key: str = ""

    # Image generation configuration
    image_api_base_url: str = "https://api.openai.com/v1"
    image_api_key: str = ""
    image_model: str = "gpt-image-1"
    image_size: str = "1024x1024"

    # OCR configuration
    tesseract_cmd: str = ""

    # Python execution configuration
    code_execution_timeout_seconds: int = 5


@lru_cache
def get_settings() -> Settings:
    return Settings()
