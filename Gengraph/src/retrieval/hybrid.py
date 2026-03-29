"""Hybrid retrieval: combine vector search, graph traversal, and community summaries."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from src.graph.client import Neo4jClient
from src.retrieval.graph_traversal import GraphTraverser
from src.retrieval.vector_search import VectorSearcher

logger = logging.getLogger(__name__)


@dataclass
class RetrievalContext:
    """Aggregated retrieval result ready for prompt injection."""

    vector_hits: list[dict]
    graph_relations: list[dict]
    community_summaries: list[dict]
    query: str = ""  # the query that produced this context

    def to_prompt_text(self) -> str:
        """Format retrieval context for LLM prompt, emphasizing graph paths."""
        sections: list[str] = []

        # 1. Seed nodes (search starting points)
        if self.vector_hits:
            lines = ["## 検索起点ノード（ベクトル検索ヒット）"]
            for i, hit in enumerate(self.vector_hits, 1):
                labels = [l for l in hit.get("labels", []) if l != "KGNode"]
                label_str = labels[0] if labels else "?"
                lines.append(
                    f"- 起点{i}: [{hit['name']}] (タイプ: {label_str}, "
                    f"類似度: {hit['score']:.3f}) — {hit.get('description', '')}"
                )
            sections.append("\n".join(lines))

        # 2. Causal chains from graph traversal
        if self.graph_relations:
            lines = ["## グラフ上の因果関係チェーン"]
            lines.append("以下はナレッジグラフ上で発見された因果関係です。")
            lines.append("回答では必ずこれらの経路を引用してください。")
            lines.append("")

            # Group relations into chains starting from seeds
            seed_names = {h["name"] for h in self.vector_hits}
            seed_rels = []
            other_rels = []
            for rel in self.graph_relations:
                if rel["source"] in seed_names or rel["target"] in seed_names:
                    seed_rels.append(rel)
                else:
                    other_rels.append(rel)

            # Show seed-connected relations first
            if seed_rels:
                lines.append("### 起点ノードからの直接関係:")
                for rel in seed_rels:
                    logic = f"({rel['logic']})" if rel.get("logic") else ""
                    ctx = f" ※条件: {rel['context']}" if rel.get("context") else ""
                    lines.append(
                        f"  [{rel['source']}] --{rel['relationship']}{logic}--> "
                        f"[{rel['target']}]{ctx}"
                    )

            if other_rels:
                lines.append("")
                lines.append("### さらに辿った関係:")
                for rel in other_rels:
                    logic = f"({rel['logic']})" if rel.get("logic") else ""
                    ctx = f" ※条件: {rel['context']}" if rel.get("context") else ""
                    lines.append(
                        f"  [{rel['source']}] --{rel['relationship']}{logic}--> "
                        f"[{rel['target']}]{ctx}"
                    )

            sections.append("\n".join(lines))

        # 3. Community summaries
        if self.community_summaries:
            lines = ["## グラフ全体のサマリー"]
            for cs in self.community_summaries:
                lines.append(
                    f"- コミュニティ {cs.get('id', '?')} "
                    f"(ノード数={cs.get('member_count', '?')}): "
                    f"{cs.get('summary', '')}"
                )
            sections.append("\n".join(lines))

        return "\n\n".join(sections) if sections else "(検索結果なし)"


class HybridRetriever:
    """Orchestrates the three-stage hybrid retrieval pipeline."""

    def __init__(
        self,
        vector_searcher: VectorSearcher,
        graph_traverser: GraphTraverser,
        neo4j_client: Neo4jClient,
    ) -> None:
        self._vector = vector_searcher
        self._graph = graph_traverser
        self._neo4j = neo4j_client

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalContext:
        """Run full hybrid retrieval for a user query."""
        # Step 1: Vector search
        vector_hits = self._vector.search(query, top_k=top_k)

        # Step 2: Graph traversal from top hits
        seed_names = [h["name"] for h in vector_hits]
        graph_relations = self._graph.traverse(seed_names) if seed_names else []

        # Step 3: Community summaries (broad context, may not exist)
        try:
            community_summaries = self._neo4j.get_all_communities()
        except Exception:
            community_summaries = []

        context = RetrievalContext(
            vector_hits=vector_hits,
            graph_relations=graph_relations,
            community_summaries=community_summaries,
            query=query,
        )
        logger.info(
            "Hybrid retrieval: %d vector hits, %d relations, %d communities",
            len(vector_hits),
            len(graph_relations),
            len(community_summaries),
        )
        return context
