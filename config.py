
"""Application settings. Environment variables override the project .env file."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True, repr=False)
class Settings:
    """Credentials, inference backend, and on-disk cache location."""

    backend: str
    model: str
    openai_key: str
    scholar_key: str
    cache_dir: Path
    groq_key: str = ""


def load_settings() -> Settings:
    """Read configuration when the app starts."""
    load_dotenv(ROOT / ".env")

    backend = os.getenv("LLM_BACKEND", "openai").lower().strip()

    if backend not in {"openai", "groq", "local"}:
        raise ValueError("LLM_BACKEND must be openai, groq, or local.")

    if backend == "groq":
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    else:
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    return Settings(
        backend=backend,
        model=model,
        openai_key=os.getenv("OPENAI_API_KEY", ""),
        scholar_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY", ""),
        cache_dir=ROOT / os.getenv("CACHE_DIR", ".cache"),
        groq_key=os.getenv("GROQ_API_KEY", ""),
    )
