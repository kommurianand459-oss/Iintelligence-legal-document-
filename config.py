"""
================================================================================
Intelligent Legal Document Answering - Configuration & Security Module
DevOps Component: Secure Configuration & Environment Variables Management
================================================================================
"""

import os
from typing import Optional
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load environment variables from .env file if present
ENV_PATH = os.path.join(BASE_DIR, ".env")
load_dotenv(ENV_PATH, override=True)


class AppConfig:
    """
    Centralized, secure configuration management for the Legal Document RAG System.
    Ensures safe fallbacks, type enforcement, and secret masking to prevent credentials leaks.
    """

    def __init__(self):
        # Environment & Execution mode
        self.ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development").lower()
        self.DEBUG: bool = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes")

        # LLM API Settings
        self.LLM_API_KEY: str = os.getenv("LLM_API_KEY", "").strip()
        self.LLM_API_URL: str = os.getenv(
            "LLM_API_URL", "https://api.groq.com/openai/v1/chat/completions"
        ).strip()
        self.LLM_MODEL: str = os.getenv("LLM_MODEL", "llama-3.1-8b-instant").strip()
        self.LLM_TIMEOUT: int = int(os.getenv("LLM_TIMEOUT", "45"))
        self.LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
        self.LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1200"))

        # ChromaDB & Embeddings Settings
        default_chroma_path = os.path.join(BASE_DIR, "chroma_db")
        self.CHROMA_PATH: str = os.getenv("CHROMA_PATH", default_chroma_path)
        self.COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "legal_documents")
        self.EMBEDDING_MODEL_NAME: str = os.getenv(
            "EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2"
        )

        # Chunking Hyperparameters
        self.CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
        self.CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
        self.TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "5"))

        # Logging & Monitoring Settings
        default_log_dir = os.path.join(BASE_DIR, "logs")
        self.LOG_DIR: str = os.getenv("LOG_DIR", default_log_dir)
        self.LOG_FILE: str = os.path.join(self.LOG_DIR, "app.log")
        self.LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

    @property
    def has_valid_api_key(self) -> bool:
        """Check if an actual API key is present and not the placeholder."""
        return bool(
            self.LLM_API_KEY
            and self.LLM_API_KEY != "your_api_key_here"
            and len(self.LLM_API_KEY) > 5
        )

    def get_masked_api_key(self, custom_key: Optional[str] = None) -> str:
        """
        DevSecOps practice: Safely mask the API key for UI or logs
        Example: 'gsk_...9a12' instead of raw sensitive credential
        """
        key_to_mask = custom_key if custom_key is not None else self.LLM_API_KEY
        if not key_to_mask or key_to_mask == "your_api_key_here":
            return "Not Configured"
        if len(key_to_mask) <= 8:
            return "****"
        return f"{key_to_mask[:4]}...{key_to_mask[-4:]}"

    def to_dict(self, mask_secrets: bool = True) -> dict:
        """Export config for logging and health diagnostics."""
        return {
            "ENVIRONMENT": self.ENVIRONMENT,
            "LLM_MODEL": self.LLM_MODEL,
            "LLM_API_URL": self.LLM_API_URL,
            "API_KEY_STATUS": "CONFIGURED" if self.has_valid_api_key else "MISSING",
            "MASKED_API_KEY": self.get_masked_api_key() if mask_secrets else self.LLM_API_KEY,
            "CHROMA_PATH": self.CHROMA_PATH,
            "COLLECTION_NAME": self.COLLECTION_NAME,
            "EMBEDDING_MODEL": self.EMBEDDING_MODEL_NAME,
            "CHUNK_SIZE": self.CHUNK_SIZE,
            "CHUNK_OVERLAP": self.CHUNK_OVERLAP,
            "TOP_K": self.TOP_K_RETRIEVAL,
        }


# Singleton config instance
config = AppConfig()
