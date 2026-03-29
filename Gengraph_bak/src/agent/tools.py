"""Function-calling tools exposed to Gemini for graph search."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.retrieval.hybrid import HybridRetriever, RetrievalContext

from src.retrieval.hybrid import RetrievalContext

logger = logging.getLogger(__name__)

# Tool declarations for Gemini Function Calling
TOOL_DECLARATIONS = [
    {
        "name": "search_graph",
        "description": (
            "建物エネルギー効率に関するナレッジグラフを検索します。"
            "ユーザーの質問に関連する物理的概念、公式、因果関係を取得します。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "検索クエリ（日本語の自然言語）",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返す結果の上限数（デフォルト: 5）",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_graph_overview",
        "description": (
            "ナレッジグラフ全体の概要（コミュニティサマリー）を取得します。"
            "広範な質問（例: エネルギー効率全体に影響する要因は？）に使用します。"
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
]


class GraphTools:
    """Implements the tool functions that Gemini can call."""

    def __init__(self, retriever: HybridRetriever) -> None:
        self._retriever = retriever

    def search_graph(
        self, query: str, top_k: int = 5
    ) -> tuple[str, RetrievalContext]:
        """Execute a hybrid search and return formatted context + trace."""
        context = self._retriever.retrieve(query, top_k=top_k)
        return context.to_prompt_text(), context

    def get_graph_overview(self) -> tuple[str, None]:
        """Return community summaries as an overview."""
        communities = self._retriever._neo4j.get_all_communities()
        if not communities:
            return "(コミュニティサマリーが未生成です)", None
        lines = ["## ナレッジグラフ全体のサマリー"]
        for c in communities:
            lines.append(
                f"- コミュニティ {c['id']} (ノード数={c['member_count']}): {c['summary']}"
            )
        return "\n".join(lines), None

    def dispatch(self, function_name: str, args: dict) -> str:
        """Route a function call from Gemini to the appropriate method (text only)."""
        text, _ = self.dispatch_with_context(function_name, args)
        return text

    def dispatch_with_context(
        self, function_name: str, args: dict
    ) -> tuple[str, RetrievalContext | None]:
        """Route a function call and also return the retrieval context."""
        if function_name == "search_graph":
            return self.search_graph(**args)
        elif function_name == "get_graph_overview":
            return self.get_graph_overview()
        else:
            return f"Unknown function: {function_name}", None
