"""Agent orchestrator: coordinates query analysis, retrieval, and response generation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from google.genai import types

from src.config import create_genai_client, call_with_retry

from src.agent.query_analyzer import QueryAnalyzer
from src.agent.tools import TOOL_DECLARATIONS, GraphTools
from src.config import AppConfig
from src.graph.client import Neo4jClient
from src.retrieval.graph_traversal import GraphTraverser
from src.retrieval.hybrid import HybridRetriever, RetrievalContext
from src.retrieval.vector_search import VectorSearcher

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    """Wraps an LLM answer together with the retrieval trace."""

    answer: str
    context: RetrievalContext | None = None


SYSTEM_INSTRUCTION = """\
あなたは建物エネルギー効率の専門家アシスタントです。
ナレッジグラフから取得した因果関係チェーンを根拠に回答してください。

## 回答フォーマット（必ずこの構成で回答すること）

### 1. グラフ探索経路（必須）
まず、回答の根拠となるナレッジグラフの経路を明示してください。
以下のようにノードとエッジを矢印で繋いで示すこと:

```
[起点ノード] --関係名(相関)--> [中間ノード] --関係名(相関)--> [終点ノード]
```

例:
```
[断熱材] --REDUCES(負の相関)--> [熱貫流率(U値)] --INFLUENCES(正の相関)--> [冷房負荷]
```

複数の経路がある場合は全て列挙してください。

### 2. 回答（必須）
上記のグラフ経路に基づいて、物理法則と因果関係を説明してください。
- 「グラフから〜の経路が見つかりました」のように根拠を明示する
- 関連する公式がある場合はそれを示す

**補足（任意）:**                                                                                                
グラフに含まれない補足情報がある場合のみ、小さく記載。                                                           
グラフの根拠がない推測は「※グラフ外の補足:」に続けて書くこと。見出しにせず控えめに
"""


class GraphRAGOrchestrator:
    """Main orchestrator that ties everything together."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config

        # Neo4j
        self._neo4j = Neo4jClient(config.neo4j)
        self._neo4j.verify_connectivity()

        # Retrieval components
        self._vector_searcher = VectorSearcher(self._neo4j, config.vertex)
        self._graph_traverser = GraphTraverser(
            self._neo4j, depth=config.graph_traversal_depth
        )
        self._retriever = HybridRetriever(
            self._vector_searcher, self._graph_traverser, self._neo4j
        )

        # Agent components
        self._query_analyzer = QueryAnalyzer(config.vertex)
        self._tools = GraphTools(self._retriever)

        # Gemini client
        self._genai = create_genai_client(config.gemini)
        self._model = config.vertex.gemini_model

    def query(self, user_query: str) -> QueryResult:
        """Process a user query through the full GraphRAG pipeline.

        Flow:
        1. Query Analysis: extract entities and determine search type
        2. Hybrid Retrieval: vector search + graph traversal + community summaries
        3. Context Augmentation: inject KG context into prompt
        4. Response Generation: Gemini generates the final answer

        Returns a QueryResult containing both the answer and the retrieval trace
        (for visualization).
        """
        # Step 1: Analyze
        analysis = self._query_analyzer.analyze(user_query)

        # Step 2: Retrieve
        context = self._retriever.retrieve(
            analysis.reformulated_query,
            top_k=self._config.vector_search_top_k,
        )
        context_text = context.to_prompt_text()

        # Step 3-4: Generate with augmented context
        augmented_prompt = (
            f"## ナレッジグラフから取得したコンテキスト\n{context_text}\n\n"
            f"## ユーザーの質問\n{user_query}"
        )

        response = call_with_retry(
            self._genai.models.generate_content,
            model=self._model,
            contents=augmented_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=self._config.llm_temperature,
            ),
        )

        return QueryResult(answer=response.text, context=context)

    def query_with_function_calling(self, user_query: str) -> QueryResult:
        """Alternative flow using Gemini Function Calling.

        Gemini decides when to call search_graph or get_graph_overview,
        enabling more autonomous retrieval decisions.
        """
        tools = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(**decl)
                for decl in TOOL_DECLARATIONS
            ]
        )

        # Initial call with tools
        response = self._genai.models.generate_content(
            model=self._model,
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[tools],
                temperature=self._config.llm_temperature,
            ),
        )

        # Handle function calls in a loop
        max_turns = 5
        contents = [types.Content(role="user", parts=[types.Part(text=user_query)])]
        contents.append(response.candidates[0].content)

        # Collect retrieval contexts from tool calls
        collected_contexts: list[RetrievalContext] = []

        for _ in range(max_turns):
            # Check if there are function calls in the response
            function_calls = [
                part.function_call
                for part in response.candidates[0].content.parts
                if part.function_call
            ]
            if not function_calls:
                break

            # Execute each function call
            function_responses = []
            for fc in function_calls:
                result_text, ctx = self._tools.dispatch_with_context(
                    fc.name, dict(fc.args) if fc.args else {}
                )
                if ctx is not None:
                    collected_contexts.append(ctx)
                function_responses.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            name=fc.name,
                            response={"result": result_text},
                        )
                    )
                )

            contents.append(types.Content(role="user", parts=function_responses))

            # Continue conversation
            response = self._genai.models.generate_content(
                model=self._model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=[tools],
                    temperature=self._config.llm_temperature,
                ),
            )
            contents.append(response.candidates[0].content)

        # Extract final text
        final_text = ""
        for part in response.candidates[0].content.parts:
            if part.text:
                final_text += part.text

        # Merge all collected contexts into one for visualization
        merged_context = self._merge_contexts(collected_contexts, user_query)
        return QueryResult(answer=final_text, context=merged_context)

    @staticmethod
    def _merge_contexts(
        contexts: list[RetrievalContext], query: str
    ) -> RetrievalContext | None:
        """Merge multiple retrieval contexts from function calling turns."""
        if not contexts:
            return None
        all_hits: list[dict] = []
        all_rels: list[dict] = []
        all_comms: list[dict] = []
        seen_hit_names: set[str] = set()
        seen_rel_keys: set[tuple] = set()
        seen_comm_ids: set = set()

        for ctx in contexts:
            for h in ctx.vector_hits:
                if h["name"] not in seen_hit_names:
                    seen_hit_names.add(h["name"])
                    all_hits.append(h)
            for r in ctx.graph_relations:
                key = (r["source"], r["relationship"], r["target"])
                if key not in seen_rel_keys:
                    seen_rel_keys.add(key)
                    all_rels.append(r)
            for c in ctx.community_summaries:
                cid = c.get("id")
                if cid not in seen_comm_ids:
                    seen_comm_ids.add(cid)
                    all_comms.append(c)

        return RetrievalContext(
            vector_hits=all_hits,
            graph_relations=all_rels,
            community_summaries=all_comms,
            query=query,
        )

    def close(self) -> None:
        self._neo4j.close()
