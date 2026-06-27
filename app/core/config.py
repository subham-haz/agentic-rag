"""
Centralized Configuration Module
=================================

This module loads ALL application settings from environment variables (or a .env file).
Using pydantic-settings ensures that every config value is:
    - Typed (str, int, float, bool) so invalid values are caught early
    - Validated at startup, not at runtime when it's too late
    - Documented in one place (this file) rather than scattered across the codebase

How it works:
    1. Pydantic reads from the .env file (if present) and environment variables
    2. Each field has a sensible default so the app can run locally with minimal setup
    3. The @lru_cache on get_settings() ensures we only parse the config ONCE and
       reuse the same Settings object everywhere (singleton pattern)

Usage anywhere in the codebase:
    from app.core.config import get_settings
    settings = get_settings()
    print(settings.llm_model)  # e.g. "gpt-4o-mini"
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application-wide configuration.

    All fields map to environment variables via their `alias` parameter.
    For example, `openai_api_key` reads from the env var `OPENAI_API_KEY`.

    The `model_config` tells pydantic-settings to:
        - Load variables from a `.env` file in the project root
        - Use UTF-8 encoding for the .env file
        - Ignore any extra env vars that don't match a field (instead of crashing)
    """

    # This tells pydantic-settings WHERE to find the .env file and how to handle it
    model_config = SettingsConfigDict(
        env_file=".env",            # Path to the .env file
        env_file_encoding="utf-8",  # Encoding of the .env file
        extra="ignore",             # Don't crash on unknown env vars
    )

    # -------------------------------------------------------------------------
    # LLM (Large Language Model) Provider Settings
    # These control which AI model is used and how it behaves
    # -------------------------------------------------------------------------

    # Your OpenAI API key - required for embeddings and chat completions
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")

    # Which chat model to use (e.g., "gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo")
    llm_model: str = Field(default="gpt-4o-mini", alias="LLM_MODEL")

    # Which embedding model to use for converting text -> vectors
    # "text-embedding-3-small" is cheap and fast; "text-embedding-3-large" is more accurate
    embedding_model: str = Field(
        default="text-embedding-3-small", alias="EMBEDDING_MODEL"
    )

    # Controls randomness: 0.0 = deterministic (always same answer), 1.0 = very creative
    # For RAG, 0.0 is preferred because we want factual, consistent answers
    llm_temperature: float = Field(default=0.0, alias="LLM_TEMPERATURE")

    # -------------------------------------------------------------------------
    # Vector Store (pgvector) Settings
    # pgvector is a PostgreSQL extension that stores and searches vector embeddings
    # -------------------------------------------------------------------------

    # PostgreSQL connection details
    pg_host: str = Field(default="localhost", alias="PG_HOST")
    pg_port: int = Field(default=5432, alias="PG_PORT")         # Default PostgreSQL port
    pg_user: str = Field(default="postgres", alias="PG_USER")
    pg_password: str = Field(default="postgres", alias="PG_PASSWORD")
    pg_database: str = Field(default="ragdb", alias="PG_DATABASE")

    # Name of the collection (like a "table") in pgvector to store document embeddings
    collection_name: str = Field(default="documents", alias="COLLECTION_NAME")

    # -------------------------------------------------------------------------
    # Retrieval Settings
    # These tune HOW documents are retrieved and ranked
    # -------------------------------------------------------------------------

    # How many top results to fetch from each retrieval method (vector + BM25)
    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")

    # Balance between vector search (semantic) and BM25 (keyword) scores:
    #   alpha=1.0 -> 100% vector (semantic only)
    #   alpha=0.0 -> 100% BM25 (keyword only)
    #   alpha=0.5 -> 50/50 blend (recommended starting point)
    hybrid_alpha: float = Field(default=0.5, alias="HYBRID_ALPHA")

    # After fusion, the cross-encoder reranker keeps only the top N most relevant chunks
    rerank_top_n: int = Field(default=3, alias="RERANK_TOP_N")

    # Size of each text chunk in characters when splitting documents
    # Smaller chunks = more precise retrieval but less context per chunk
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE")

    # How many characters overlap between consecutive chunks
    # Overlap prevents important sentences from being split across chunk boundaries
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")

    # -------------------------------------------------------------------------
    # Langfuse Observability Settings
    # Langfuse is an open-source platform for tracing and monitoring LLM applications
    # -------------------------------------------------------------------------

    # API keys from your Langfuse dashboard (https://cloud.langfuse.com)
    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", alias="LANGFUSE_SECRET_KEY")

    # Langfuse server URL (use default for cloud-hosted, or your self-hosted URL)
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com", alias="LANGFUSE_HOST"
    )

    # Master switch to enable/disable all Langfuse tracing
    langfuse_enabled: bool = Field(default=True, alias="LANGFUSE_ENABLED")

    # -------------------------------------------------------------------------
    # Application Settings
    # -------------------------------------------------------------------------

    # Current deployment environment - affects logging verbosity and behavior
    environment: Literal["dev", "staging", "prod"] = Field(
        default="dev", alias="ENVIRONMENT"
    )

    # Logging level: DEBUG (most verbose) -> INFO -> WARNING -> ERROR -> CRITICAL (least verbose)
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def pg_connection_string(self) -> str:
        """
        Build a PostgreSQL connection string from individual settings.

        Returns a SQLAlchemy-compatible connection URL like:
            postgresql+psycopg://postgres:postgres@localhost:5432/ragdb

        The 'psycopg' driver is the modern async-capable PostgreSQL adapter for Python.
        """
        return (
            f"postgresql+psycopg://{self.pg_user}:{self.pg_password}"
            f"@{self.pg_host}:{self.pg_port}/{self.pg_database}"
        )


@lru_cache
def get_settings() -> Settings:
    """
    Create and return the application settings (singleton).

    The @lru_cache decorator ensures this function only creates the Settings object
    ONCE. Every subsequent call returns the same cached instance. This is important
    because parsing environment variables and reading .env files should only happen
    once at startup, not on every request.

    Returns:
        Settings: The fully validated application configuration object.
    """
    return Settings()
