"""Environment-specific Ollama connection settings."""

import os


def get_ollama_base_url() -> str:
    """Resolve the configured Ollama server address."""
    return os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    ).rstrip("/")
