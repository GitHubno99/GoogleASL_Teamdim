"""Engine abstraction layer.

Two engines are available:
- native: Custom implementation (default)
- langchain: LangChain/LangGraph-based implementation
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class IngestResult:
    """Result of ingesting a single chunk."""
    nodes: int
    relationships: int


@dataclass
class QueryResult:
    """Result of a query, with answer and retrieval trace."""
    answer: str
    vector_hits: list[dict]
    graph_relations: list[dict]
    query: str = ""


class BaseIngestor(ABC):
    """Interface for knowledge ingestion engines."""

    @abstractmethod
    def ingest_chunk(self, title: str, text: str) -> IngestResult:
        """Extract entities from text and load into Neo4j."""
        ...

    @abstractmethod
    def close(self) -> None:
        ...


class BaseQueryEngine(ABC):
    """Interface for query engines."""

    @abstractmethod
    def query(self, question: str) -> QueryResult:
        """Answer a question using the knowledge graph."""
        ...

    @abstractmethod
    def close(self) -> None:
        ...
