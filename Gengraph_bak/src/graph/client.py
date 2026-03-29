"""Neo4j client wrapper with connection management."""

from __future__ import annotations

import logging
from typing import Any

from neo4j import GraphDatabase, ManagedTransaction

from src.graph.schema import ALL_NODE_LABELS, SCHEMA_INIT_CYPHER, VECTOR_INDEX_CYPHERS

logger = logging.getLogger(__name__)


class Neo4jClient:
    """Thin wrapper around the Neo4j Python driver."""

    def __init__(self, config) -> None:
        self._driver = GraphDatabase.driver(
            config.uri,
            auth=(config.username, config.password),
        )

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        self._driver.close()

    def verify_connectivity(self) -> None:
        self._driver.verify_connectivity()
        logger.info("Neo4j connection verified")

    # -- schema -----------------------------------------------------------

    def init_schema(self, embedding_dimension: int = 768) -> None:
        """Create constraints and per-label vector indexes."""
        with self._driver.session() as session:
            for stmt in SCHEMA_INIT_CYPHER:
                session.run(stmt)
            for stmt in VECTOR_INDEX_CYPHERS:
                session.run(stmt, parameters={"dimension": embedding_dimension})
        logger.info("Schema initialized (dim=%d, %d vector indexes)", embedding_dimension, len(VECTOR_INDEX_CYPHERS))

    # -- generic query helpers -------------------------------------------

    def execute_write(self, cypher: str, **params: Any) -> list[dict]:
        with self._driver.session() as session:
            result = session.execute_write(
                lambda tx: self._run(tx, cypher, params)
            )
        return result

    def execute_read(self, cypher: str, **params: Any) -> list[dict]:
        with self._driver.session() as session:
            result = session.execute_read(
                lambda tx: self._run(tx, cypher, params)
            )
        return result

    @staticmethod
    def _run(tx: ManagedTransaction, cypher: str, params: dict) -> list[dict]:
        result = tx.run(cypher, parameters=params)
        return [record.data() for record in result]

    # -- node CRUD -------------------------------------------------------

    def merge_node(
        self,
        label: str,
        name: str,
        description: str = "",
        embedding: list[float] | None = None,
    ) -> None:
        """MERGE a node by name, handling label mismatches.

        If a node with the same name already exists under a different label,
        use the existing label (don't create a duplicate).
        """
        props: dict[str, Any] = {"description": description}
        if embedding is not None:
            props["embedding"] = embedding

        # Check if a node with this name already exists under any KG label
        existing = self.execute_read(
            """
            MATCH (n {name: $name})
            WHERE n:Phenomenon OR n:Formula OR n:Variable
               OR n:MaterialProperty OR n:Metric OR n:BuildingElement
            RETURN labels(n) AS labels LIMIT 1
            """,
            name=name,
        )

        if existing:
            # Use the existing label to avoid duplicates
            existing_labels = existing[0]["labels"]
            actual_label = next(
                (l for l in existing_labels if l in (
                    "Phenomenon", "Formula", "Variable",
                    "MaterialProperty", "Metric", "BuildingElement"
                )),
                label,
            )
            if actual_label != label:
                logger.debug(
                    "Node '%s': using existing label '%s' instead of '%s'",
                    name, actual_label, label,
                )
            label = actual_label

        set_clause = ", ".join(f"n.{k} = ${k}" for k in props)
        cypher = f"MERGE (n:{label} {{name: $name}}) SET {set_clause}"
        self.execute_write(cypher, name=name, **props)

    def merge_relationship(
        self,
        src_label: str,
        src_name: str,
        rel_type: str,
        tgt_label: str,
        tgt_name: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        """MERGE a relationship between two existing nodes."""
        props = properties or {}
        set_clause = ""
        if props:
            assignments = ", ".join(f"r.{k} = ${k}" for k in props)
            set_clause = f"SET {assignments}"

        cypher = (
            f"MATCH (a:{src_label} {{name: $src_name}}) "
            f"MATCH (b:{tgt_label} {{name: $tgt_name}}) "
            f"MERGE (a)-[r:{rel_type}]->(b) {set_clause}"
        )
        self.execute_write(cypher, src_name=src_name, tgt_name=tgt_name, **props)

    # -- vector search ---------------------------------------------------

    def vector_search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[dict]:
        """Search across all per-label vector indexes and merge results."""
        all_hits: list[dict] = []

        for label in ALL_NODE_LABELS:
            index_name = f"vec_{label.lower()}"
            cypher = f"""
            CALL db.index.vector.queryNodes('{index_name}', $top_k, $embedding)
            YIELD node, score
            RETURN node.name AS name,
                   labels(node) AS labels,
                   node.description AS description,
                   score
            ORDER BY score DESC
            """
            try:
                hits = self.execute_read(cypher, embedding=query_embedding, top_k=top_k)
                all_hits.extend(hits)
            except Exception:
                # Index may not exist yet for this label
                pass

        # Sort by score and deduplicate, take top_k
        seen: set[str] = set()
        unique: list[dict] = []
        for hit in sorted(all_hits, key=lambda h: h["score"], reverse=True):
            if hit["name"] not in seen:
                seen.add(hit["name"])
                unique.append(hit)
            if len(unique) >= top_k:
                break
        return unique

    # -- graph traversal -------------------------------------------------

    def traverse_neighbors(
        self, node_name: str, depth: int = 2
    ) -> list[dict]:
        """Return paths from *node_name* up to *depth* hops."""
        cypher = f"""
        MATCH path = (start {{name: $name}})-[*1..{int(depth)}]-(neighbor)
        UNWIND relationships(path) AS rel
        WITH startNode(rel) AS src, rel, endNode(rel) AS tgt
        RETURN DISTINCT
            src.name AS source,
            type(rel) AS relationship,
            tgt.name AS target,
            rel.logic AS logic,
            rel.context AS context
        """
        return self.execute_read(cypher, name=node_name)

    # -- community / cluster retrieval -----------------------------------

    def get_community_summary(self, community_id: int) -> list[dict]:
        """Retrieve pre-computed community summary."""
        cypher = """
        MATCH (c:Community {id: $community_id})
        RETURN c.summary AS summary, c.member_count AS member_count
        """
        return self.execute_read(cypher, community_id=community_id)

    def get_all_communities(self) -> list[dict]:
        cypher = """
        MATCH (c:Community)
        RETURN c.id AS id, c.summary AS summary, c.member_count AS member_count
        ORDER BY c.member_count DESC
        """
        return self.execute_read(cypher)
