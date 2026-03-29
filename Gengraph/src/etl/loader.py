"""Load extracted entities and relations into Neo4j, including embeddings."""

from __future__ import annotations

import logging

from src.config import GeminiConfig, create_embedding_fn, call_with_retry
from src.etl.extractor import ExtractionResult, _sanitize_label, _sanitize_rel_type
from src.graph.client import Neo4jClient

logger = logging.getLogger(__name__)


class KnowledgeLoader:
    """Loads ExtractionResult into Neo4j with vector embeddings."""

    def __init__(
        self,
        neo4j_client: Neo4jClient,
        gemini_config: GeminiConfig,
    ) -> None:
        self._neo4j = neo4j_client
        self._embed = create_embedding_fn(gemini_config)

    def load(self, extraction: ExtractionResult) -> None:
        """Persist all nodes and relationships into Neo4j."""
        # -- nodes --
        for node in extraction.nodes:
            embed_text = f"{node.name}: {node.description}"
            embedding = call_with_retry(self._embed, embed_text)

            self._neo4j.merge_node(
                label=node.label,
                name=node.name,
                description=node.description,
                embedding=embedding,
            )
        logger.info("Loaded %d nodes", len(extraction.nodes))

        # -- relationships --
        for rel in extraction.relationships:
            props: dict = {}
            if rel.logic:
                props["logic"] = rel.logic
            if rel.context:
                props["context"] = rel.context

            self._neo4j.merge_relationship(
                src_label=_sanitize_label(rel.source_label),
                src_name=rel.source_name,
                rel_type=_sanitize_rel_type(rel.rel_type),
                tgt_label=_sanitize_label(rel.target_label),
                tgt_name=rel.target_name,
                properties=props,
            )
        logger.info("Loaded %d relationships", len(extraction.relationships))
