"""Vector similarity search against Neo4j vector index."""

from __future__ import annotations

import logging

from src.config import GeminiConfig, create_embedding_fn, call_with_retry
from src.graph.client import Neo4jClient

logger = logging.getLogger(__name__)


class VectorSearcher:
    """Embeds a query and finds the most similar KG nodes."""

    def __init__(
        self,
        neo4j_client: Neo4jClient,
        gemini_config: GeminiConfig,
    ) -> None:
        self._neo4j = neo4j_client
        self._embed = create_embedding_fn(gemini_config)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return the top-k most relevant nodes for *query*."""
        embedding = call_with_retry(self._embed, query)

        hits = self._neo4j.vector_search(embedding, top_k=top_k)
        logger.info("Vector search returned %d hits for: %s", len(hits), query[:60])
        return hits
