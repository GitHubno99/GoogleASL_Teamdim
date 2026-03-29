"""Factory for creating ingestor and query engine instances."""

from __future__ import annotations

from src.config import AppConfig
from src.engines import BaseIngestor, BaseQueryEngine


def create_ingestor(config: AppConfig, engine: str = "native", domain=None) -> BaseIngestor:
    """Create an ingestor for the specified engine and domain."""
    if engine == "native":
        from src.engines.native import NativeIngestor
        return NativeIngestor(config, domain=domain)
    elif engine == "langchain":
        from src.engines.langchain import LangChainIngestor
        return LangChainIngestor(config)  # LangChain ingestor uses allowed_nodes from domain if needed
    else:
        raise ValueError(f"Unknown engine: {engine}. Choose 'native' or 'langchain'.")


def create_query_engine(config: AppConfig, engine: str = "native") -> BaseQueryEngine:
    """Create a query engine for the specified engine."""
    if engine == "native":
        from src.engines.native import NativeQueryEngine
        return NativeQueryEngine(config)
    elif engine == "langchain":
        from src.engines.langchain import LangChainQueryEngine
        return LangChainQueryEngine(config)
    else:
        raise ValueError(f"Unknown engine: {engine}. Choose 'native' or 'langchain'.")
