"""Native engine — wraps the existing custom implementation."""

from __future__ import annotations

from src.config import AppConfig, load_config
from src.engines import BaseIngestor, BaseQueryEngine, IngestResult, QueryResult
from src.etl.extractor import KnowledgeExtractor
from src.etl.loader import KnowledgeLoader
from src.etl.resolver import EntityResolver
from src.graph.client import Neo4jClient
from src.graph.schema import get_schema_for_domain
from src.agent.orchestrator import GraphRAGOrchestrator


class NativeIngestor(BaseIngestor):
    """Ingestor using the custom ETL pipeline."""

    def __init__(self, config: AppConfig, domain=None) -> None:
        self._neo4j = Neo4jClient(config.neo4j)
        self._neo4j.verify_connectivity()

        # Initialize schema for the domain
        if domain:
            constraints, vec_indexes, labels = get_schema_for_domain(domain)
            with self._neo4j._driver.session() as session:
                for stmt in constraints:
                    try:
                        session.run(stmt)
                    except Exception:
                        pass
                for stmt in vec_indexes:
                    try:
                        session.run(stmt, parameters={"dimension": config.gemini.embedding_dimension})
                    except Exception:
                        pass
        else:
            self._neo4j.init_schema(config.gemini.embedding_dimension)

        self._extractor = KnowledgeExtractor(config.gemini, domain=domain)
        self._resolver = EntityResolver(config.gemini, neo4j_client=self._neo4j)
        self._loader = KnowledgeLoader(self._neo4j, config.gemini)

    def ingest_chunk(self, title: str, text: str) -> IngestResult:
        result = self._extractor.extract(text)
        result = self._resolver.resolve(result)
        self._loader.load(result)
        return IngestResult(nodes=len(result.nodes), relationships=len(result.relationships))

    def close(self) -> None:
        self._neo4j.close()


class NativeQueryEngine(BaseQueryEngine):
    """Query engine using the custom orchestrator."""

    def __init__(self, config: AppConfig) -> None:
        self._orchestrator = GraphRAGOrchestrator(config)

    def query(self, question: str) -> QueryResult:
        result = self._orchestrator.query(question)
        ctx = result.context
        return QueryResult(
            answer=result.answer,
            vector_hits=ctx.vector_hits if ctx else [],
            graph_relations=ctx.graph_relations if ctx else [],
            query=question,
        )

    def close(self) -> None:
        self._orchestrator.close()
