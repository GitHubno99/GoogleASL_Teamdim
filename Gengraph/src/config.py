"""Application configuration loaded from environment variables.

Supports a hybrid mode:
  - Vertex AI for Gemini generation (no rate limits with GCP project)
  - Google AI Studio (API key) for embeddings (correct vectors)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Neo4jConfig:
    uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    username: str = field(default_factory=lambda: os.getenv("NEO4J_USERNAME", "neo4j"))
    password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", ""))


@dataclass(frozen=True)
class GeminiConfig:
    """Hybrid config: Vertex AI for generation, AI Studio for embeddings."""

    # AI Studio (for embeddings)
    api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))

    # Vertex AI (for generation)
    project: str = field(default_factory=lambda: os.getenv("GOOGLE_CLOUD_PROJECT", ""))
    location: str = field(default_factory=lambda: os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"))

    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    )
    embedding_dimension: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "3072"))
    )

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def has_vertex(self) -> bool:
        return bool(self.project)


@dataclass(frozen=True)
class AppConfig:
    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", "data/knowledge"))
    )

    # Search parameters (from .env)
    vector_search_top_k: int = field(
        default_factory=lambda: int(os.getenv("VECTOR_SEARCH_TOP_K", "5"))
    )
    graph_traversal_depth: int = field(
        default_factory=lambda: int(os.getenv("GRAPH_TRAVERSAL_DEPTH", "2"))
    )
    llm_temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.3"))
    )

    @property
    def vertex(self) -> GeminiConfig:
        return self.gemini


def load_config() -> AppConfig:
    return AppConfig()


def create_genai_client_vertex(config: GeminiConfig):
    """Create a Vertex AI client for generation (no rate limits)."""
    from google import genai
    from google.genai import types

    return genai.Client(
        vertexai=True,
        project=config.project,
        location=config.location,
        http_options=types.HttpOptions(timeout=120_000),
    )


def create_genai_client_aistudio(config: GeminiConfig):
    """Create an AI Studio client for embeddings (correct vectors)."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=config.api_key,
        http_options=types.HttpOptions(api_version="v1beta", timeout=120_000),
    )


def create_genai_client(config: GeminiConfig):
    """Create the best available client (prefers Vertex AI, falls back to AI Studio)."""
    if config.has_vertex:
        return create_genai_client_vertex(config)
    elif config.has_api_key:
        return create_genai_client_aistudio(config)
    else:
        raise ValueError("Either GOOGLE_CLOUD_PROJECT or GOOGLE_API_KEY must be set")


def create_embedding_fn(config: GeminiConfig):
    """Create an embedding function that returns correct vectors.

    Uses Vertex AI's text-multilingual-embedding-002 via the aiplatform SDK
    (the genai SDK returns broken embeddings on some GCP projects).
    """
    if config.has_vertex and "multilingual" in config.embedding_model:
        # Use aiplatform SDK directly — works correctly on all GCP projects
        import vertexai
        from vertexai.language_models import TextEmbeddingModel, TextEmbeddingInput

        vertexai.init(project=config.project, location=config.location)
        model = TextEmbeddingModel.from_pretrained(config.embedding_model)

        def embed(text: str) -> list[float]:
            inputs = [TextEmbeddingInput(text=text, task_type="RETRIEVAL_DOCUMENT")]
            result = model.get_embeddings(inputs)
            return result[0].values

        return embed

    elif config.has_api_key:
        # Fallback: AI Studio via genai SDK
        client = create_genai_client_aistudio(config)

        def embed(text: str) -> list[float]:
            result = call_with_retry(
                client.models.embed_content,
                model=config.embedding_model,
                contents=text,
            )
            return result.embeddings[0].values

        return embed

    else:
        raise ValueError("Either GOOGLE_CLOUD_PROJECT or GOOGLE_API_KEY must be set for embeddings")


def call_with_retry(fn, *args, max_retries: int = 3, **kwargs):
    """Call a Gemini API function with retry on 429 rate limit errors."""
    import time
    import logging
    import re

    logger = logging.getLogger(__name__)

    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg and attempt < max_retries:
                match = re.search(r"retry in (\d+)", error_msg, re.IGNORECASE)
                wait = int(match.group(1)) + 2 if match else 35
                logger.warning(
                    "Rate limited (429). Waiting %ds before retry (%d/%d)...",
                    wait, attempt + 1, max_retries,
                )
                time.sleep(wait)
            else:
                raise
