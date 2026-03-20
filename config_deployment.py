"""
Configuration and security utilities for the Clinical AI Assistant.
"""

from __future__ import annotations

import base64
import hashlib
import os
from functools import lru_cache
from typing import Optional

try:
    from cryptography.fernet import Fernet
except ImportError:  # pragma: no cover - optional dependency
    Fernet = None

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    APP_NAME: str = "Clinical AI Assistant"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    FHIR_BASE_URL: str = Field(
        default="https://example-fhir.test/fhir",
        description="Base URL for the upstream FHIR server",
    )
    FHIR_API_KEY: Optional[str] = Field(
        default=None, description="FHIR server API key or bearer token"
    )

    VECTOR_INDEX_NAME: str = Field(default="clinical-guidelines")
    USE_FAISS: bool = Field(default=True)

    GOOGLE_API_KEY: str = Field(
        default="",
        description="Google Gemini API key (required for phi agents)",
    )
    GEMINI_MODEL: str = Field(default="gemini-1.5-flash")

    DEFAULT_PATIENT_NAME: str = Field(default="Patient")
    ENCRYPTION_KEY: str = Field(
        default_factory=lambda: base64.urlsafe_b64encode(os.urandom(32)).decode("utf-8")
    )

    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance."""

    return Settings()  # type: ignore[arg-type]


settings = get_settings()


class EncryptionManager:
    """Simple symmetric encryption manager with Fernet fallback."""

    def __init__(self, secret: str):
        normalized = hashlib.sha256(secret.encode("utf-8")).digest()
        if Fernet:
            self._key = base64.urlsafe_b64encode(normalized)
            self._fernet = Fernet(self._key)
        else:
            # Fall back to XOR + base64 if cryptography is unavailable.
            self._key = normalized
            self._fernet = None

    def encrypt(self, plaintext: str) -> str:
        """Encrypt plaintext, returning a base64 string."""

        if not plaintext:
            return ""

        if self._fernet:
            return self._fernet.encrypt(plaintext.encode("utf-8")).decode("utf-8")

        # Fallback reversible encoding
        data = plaintext.encode("utf-8")
        xored = bytes(b ^ self._key[i % len(self._key)] for i, b in enumerate(data))
        return base64.urlsafe_b64encode(xored).decode("utf-8")

    def decrypt(self, ciphertext: str) -> str:
        """Decrypt ciphertext produced by encrypt()."""

        if not ciphertext:
            return ""

        if self._fernet:
            return self._fernet.decrypt(ciphertext.encode("utf-8")).decode("utf-8")

        raw = base64.urlsafe_b64decode(ciphertext.encode("utf-8"))
        data = bytes(
            b ^ self._key[i % len(self._key)] for i, b in enumerate(raw)
        )
        return data.decode("utf-8")


__all__ = ["settings", "EncryptionManager", "Settings"]
