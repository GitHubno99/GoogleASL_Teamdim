"""Graph traversal retrieval: expand context by walking the KG."""

from __future__ import annotations

import logging

from src.graph.client import Neo4jClient

logger = logging.getLogger(__name__)


class GraphTraverser:
    """Walks the knowledge graph from seed nodes to gather relational context."""

    def __init__(self, neo4j_client: Neo4jClient, depth: int = 2) -> None:
        self._neo4j = neo4j_client
        self._depth = depth

    def traverse(self, node_names: list[str]) -> list[dict]:
        """Given seed node names, return all relationships within *depth* hops."""
        all_rels: list[dict] = []
        seen: set[tuple] = set()

        for name in node_names:
            rels = self._neo4j.traverse_neighbors(name, depth=self._depth)
            for r in rels:
                key = (r["source"], r["relationship"], r["target"])
                if key not in seen:
                    seen.add(key)
                    all_rels.append(r)

        logger.info(
            "Traversal from %d seeds returned %d unique relationships",
            len(node_names),
            len(all_rels),
        )
        return all_rels
