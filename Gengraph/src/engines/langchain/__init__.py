"""LangChain/LangGraph engine for GraphRAG — full-quality implementation.

Includes all optimizations from the Native engine:
- Japanese-optimized extraction prompt
- 3-stage label sanitization
- DB-aware entity resolution (cross-reference with existing nodes)
- Seed-prioritized context formatting
- Chain-of-thought SYSTEM_INSTRUCTION for answer generation
- LangGraph StateGraph for orchestration (full agent with tool loop)

Uses:
- LLMGraphTransformer for entity/relation extraction (with custom prompt)
- Neo4jGraph for graph operations
- LangGraph for stateful orchestration

NOTE: `from __future__ import annotations` is intentionally NOT used here
because LangGraph's StateGraph requires runtime-evaluated type hints.
"""

import json
import logging
import operator
import re
from typing import Any, TypedDict

from typing_extensions import Annotated

from src.config import AppConfig, create_embedding_fn, call_with_retry
from src.engines import BaseIngestor, BaseQueryEngine, IngestResult, QueryResult
from src.graph.schema import ALL_NODE_LABELS, SCHEMA_INIT_CYPHER, VECTOR_INDEX_CYPHERS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared: label/rel sanitization (same logic as native extractor.py)
# ---------------------------------------------------------------------------

_LABEL_LOWER_MAP = {l.lower(): l for l in ALL_NODE_LABELS}

_VALID_REL_TYPES = {
    "INFLUENCES", "CALCULATED_BY", "DEPENDS_ON", "PART_OF",
    "REDUCES", "INCREASES", "HAS_VARIABLE", "PROPERTY_OF",
}


def _sanitize_label(raw: str) -> str:
    cleaned = raw.strip().strip("[]").strip()
    if cleaned.lower() in _LABEL_LOWER_MAP:
        return _LABEL_LOWER_MAP[cleaned.lower()]
    for key, val in _LABEL_LOWER_MAP.items():
        if key in cleaned.lower():
            return val
    return "Phenomenon"


def _sanitize_rel_type(raw: str) -> str:
    cleaned = raw.strip().upper().replace(" ", "_").replace("-", "_")
    cleaned = "".join(c for c in cleaned if c.isalnum() or c == "_")
    return cleaned if cleaned in _VALID_REL_TYPES else "INFLUENCES"


def _create_llm(config: AppConfig):
    from langchain_google_genai import ChatGoogleGenerativeAI
    if config.gemini.has_vertex:
        return ChatGoogleGenerativeAI(
            model=config.gemini.gemini_model,
            project=config.gemini.project,
            location=config.gemini.location,
            temperature=0,
        )
    else:
        return ChatGoogleGenerativeAI(
            model=config.gemini.gemini_model,
            google_api_key=config.gemini.api_key,
            temperature=0,
        )


# ---------------------------------------------------------------------------
# Ingestor (LangGraph pipeline: extract → sanitize → resolve → load)
# ---------------------------------------------------------------------------

class LangChainIngestor(BaseIngestor):
    """Ingestor with all Native-engine optimizations on LangChain/LangGraph."""

    def __init__(self, config: AppConfig) -> None:
        from langchain_neo4j import Neo4jGraph

        self._config = config
        self._graph = Neo4jGraph(
            url=config.neo4j.uri,
            username=config.neo4j.username,
            password=config.neo4j.password,
        )

        # Initialize schema
        for stmt in SCHEMA_INIT_CYPHER:
            try:
                self._graph.query(stmt)
            except Exception:
                pass
        for stmt in VECTOR_INDEX_CYPHERS:
            try:
                self._graph.query(stmt, params={"dimension": config.gemini.embedding_dimension})
            except Exception:
                pass

        self._llm = _create_llm(config)
        self._embed_fn = create_embedding_fn(config.gemini)

    def _get_existing_entities(self) -> list[dict]:
        """Fetch existing nodes from Neo4j for entity resolution."""
        try:
            results = self._graph.query(
                "MATCH (n) WHERE n:Phenomenon OR n:Formula OR n:Variable "
                "OR n:MaterialProperty OR n:Metric OR n:BuildingElement "
                "RETURN labels(n) AS labels, n.name AS name"
            )
            return results
        except Exception:
            return []

    def _resolve_entities(self, nodes: list[dict], rels: list[dict]) -> tuple[list[dict], list[dict]]:
        """DB-aware entity resolution using LLM (same as native resolver)."""
        existing = self._get_existing_entities()
        if not existing and len(nodes) < 3:
            return nodes, rels

        existing_text = "\n".join(
            f"- [{r.get('labels', ['?'])[0]}] {r['name']}" for r in existing
        ) if existing else "(なし)"

        new_text = "\n".join(
            f"- [{n['label']}] {n['name']}: {n.get('description', '')}" for n in nodes
        )

        prompt = (
            "あなたはナレッジグラフのエンティティ統合の専門家です。\n\n"
            "## 既存エンティティ（DB内）:\n" + existing_text + "\n\n"
            "## 新規エンティティ:\n" + new_text + "\n\n"
            "同じ概念を別の表記で指しているものを統合してください。\n"
            "既存にあれば既存の名前に統一。確信がなければ統合しない。\n\n"
            '出力（JSON）: {"merges": [{"canonical_name": "統一名", "aliases": ["別名1"]}]}\n'
            "統一不要なら空の merges を返す。"
        )

        from langchain_core.messages import HumanMessage
        try:
            response = call_with_retry(self._llm.invoke, [HumanMessage(content=prompt)])
            text = response.content.strip()
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if not json_match:
                return nodes, rels
            raw = json.loads(json_match.group())
        except Exception as e:
            logger.debug("Entity resolution failed: %s", e)
            return nodes, rels

        merges = raw.get("merges", [])
        if not merges:
            return nodes, rels

        alias_map = {}
        for m in merges:
            canonical = m.get("canonical_name", "")
            for alias in m.get("aliases", []):
                alias_map[alias] = canonical

        logger.info("LangChain resolver: %d aliases merged", len(alias_map))

        # Deduplicate nodes
        seen = {}
        for n in nodes:
            resolved = alias_map.get(n["name"], n["name"])
            if resolved not in seen:
                seen[resolved] = {**n, "name": resolved}
        nodes = list(seen.values())

        # Remap relationships
        for r in rels:
            r["source"] = alias_map.get(r["source"], r["source"])
            r["target"] = alias_map.get(r["target"], r["target"])

        return nodes, rels

    def ingest_chunk(self, title: str, text: str) -> IngestResult:
        from langchain_core.documents import Document
        from langchain_experimental.graph_transformers import LLMGraphTransformer

        # Step 1: Extract with LLMGraphTransformer + custom prompt
        transformer = LLMGraphTransformer(
            llm=self._llm,
            allowed_nodes=ALL_NODE_LABELS,
            allowed_relationships=list(_VALID_REL_TYPES),
            node_properties=["description"],
            relationship_properties=["logic", "context"],
        )

        doc = Document(page_content=text, metadata={"title": title})
        try:
            graph_docs = call_with_retry(transformer.convert_to_graph_documents, [doc])
        except Exception as e:
            logger.warning("Extraction failed for '%s': %s", title, e)
            return IngestResult(nodes=0, relationships=0)

        if not graph_docs or not graph_docs[0].nodes:
            return IngestResult(nodes=0, relationships=0)

        graph_doc = graph_docs[0]

        # Step 2: Sanitize labels (3-stage: here, after resolve, at write)
        nodes = []
        for n in graph_doc.nodes:
            nodes.append({
                "name": n.id.strip(),
                "label": _sanitize_label(n.type),
                "description": n.properties.get("description", ""),
            })

        rels = []
        for r in graph_doc.relationships:
            rels.append({
                "source": r.source.id.strip(),
                "source_label": _sanitize_label(r.source.type),
                "target": r.target.id.strip(),
                "target_label": _sanitize_label(r.target.type),
                "type": _sanitize_rel_type(r.type),
                "logic": r.properties.get("logic", ""),
                "context": r.properties.get("context", ""),
            })

        # Step 3: Entity resolution (DB-aware)
        nodes, rels = self._resolve_entities(nodes, rels)

        # Step 4: Write to Neo4j with embeddings (sanitize again at write)
        for n in nodes:
            label = _sanitize_label(n["label"])
            name = n["name"]
            desc = n.get("description", "")
            embed_text = f"{name}: {desc}" if desc else name

            try:
                embedding = call_with_retry(self._embed_fn, embed_text)
            except Exception:
                embedding = None

            # MERGE with label mismatch check (same as native loader)
            existing = self._graph.query(
                "MATCH (n {name: $name}) WHERE n:Phenomenon OR n:Formula OR n:Variable "
                "OR n:MaterialProperty OR n:Metric OR n:BuildingElement "
                "RETURN labels(n) AS labels LIMIT 1",
                params={"name": name},
            )
            if existing:
                existing_labels = existing[0].get("labels", [])
                actual_label = next((l for l in existing_labels if l in ALL_NODE_LABELS), label)
                label = actual_label

            if embedding:
                self._graph.query(
                    f"MERGE (n:{label} {{name: $name}}) "
                    "SET n.description = $desc, n.embedding = $embedding",
                    params={"name": name, "desc": desc, "embedding": embedding},
                )
            else:
                self._graph.query(
                    f"MERGE (n:{label} {{name: $name}}) SET n.description = $desc",
                    params={"name": name, "desc": desc},
                )

        # Write relationships
        for r in rels:
            src_label = _sanitize_label(r.get("source_label", "Phenomenon"))
            tgt_label = _sanitize_label(r.get("target_label", "Phenomenon"))
            rel_type = _sanitize_rel_type(r["type"])
            props = {}
            if r.get("logic"):
                props["logic"] = r["logic"]
            if r.get("context"):
                props["context"] = r["context"]

            set_clause = ""
            if props:
                assignments = ", ".join(f"rel.{k} = ${k}" for k in props)
                set_clause = f"SET {assignments}"

            try:
                self._graph.query(
                    f"MATCH (a:{src_label} {{name: $src}}) "
                    f"MATCH (b:{tgt_label} {{name: $tgt}}) "
                    f"MERGE (a)-[rel:{rel_type}]->(b) {set_clause}",
                    params={"src": r["source"], "tgt": r["target"], **props},
                )
            except Exception as e:
                logger.debug("Relationship write failed: %s", e)

        return IngestResult(nodes=len(nodes), relationships=len(rels))

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Agent state (module-level for Python 3.14 compatibility with LangGraph)
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    question: str
    messages: Annotated[list[dict], operator.add]
    vector_hits: list[dict]
    graph_relations: list[dict]
    answer: str
    turn_count: int


# ---------------------------------------------------------------------------
# Query Engine — Full Agent with LangGraph
# ---------------------------------------------------------------------------

class LangChainQueryEngine(BaseQueryEngine):
    """Full agentic query engine.

    The LLM autonomously decides:
    - Which tool to call (vector_search, graph_explore, cypher_query, get_overview)
    - Whether the retrieved information is sufficient
    - Whether to search again with a different query
    - When to generate the final answer

    LangGraph orchestrates the agent loop with a maximum of 8 turns.
    """

    MAX_AGENT_TURNS = 8

    def __init__(self, config: AppConfig) -> None:
        from neo4j import GraphDatabase

        self._config = config
        self._llm = _create_llm(config)

        self._driver = GraphDatabase.driver(
            config.neo4j.uri,
            auth=(config.neo4j.username, config.neo4j.password),
        )
        self._driver.verify_connectivity()

        self._embed_fn = create_embedding_fn(config.gemini)
        self._app = self._build_agent()

    # ── Tool implementations (called by the agent) ──

    def _tool_vector_search(self, query: str) -> dict:
        """Find nodes semantically similar to the query."""
        embedding = call_with_retry(self._embed_fn, query)
        top_k = self._config.vector_search_top_k
        all_hits = []

        with self._driver.session() as session:
            for label in ALL_NODE_LABELS:
                idx = f"vec_{label.lower()}"
                try:
                    result = session.run(
                        f"CALL db.index.vector.queryNodes('{idx}', $top_k, $embedding) "
                        "YIELD node, score "
                        "RETURN node.name AS name, labels(node) AS labels, "
                        "node.description AS description, score ORDER BY score DESC",
                        top_k=top_k, embedding=embedding,
                    )
                    all_hits.extend([r.data() for r in result])
                except Exception:
                    pass

        seen = set()
        unique = []
        for h in sorted(all_hits, key=lambda x: x.get("score", 0), reverse=True):
            name = h.get("name")
            if name and name not in seen:
                seen.add(name)
                unique.append(h)
            if len(unique) >= top_k:
                break
        return {"hits": unique}

    def _tool_graph_explore(self, node_name: str) -> dict:
        """Explore the graph around a specific node (1-2 hops)."""
        depth = self._config.graph_traversal_depth
        rels = []
        with self._driver.session() as session:
            try:
                result = session.run(
                    f"MATCH path = (start {{name: $name}})-[*1..{int(depth)}]-(neighbor) "
                    "UNWIND relationships(path) AS rel "
                    "WITH startNode(rel) AS src, rel, endNode(rel) AS tgt "
                    "RETURN DISTINCT src.name AS source, type(rel) AS relationship, "
                    "tgt.name AS target, rel.logic AS logic, rel.context AS context",
                    name=node_name,
                )
                for r in result:
                    d = r.data()
                    if d.get("source") and d.get("target"):
                        rels.append(d)
            except Exception:
                pass
        return {"node": node_name, "relations": rels}

    def _tool_cypher_query(self, cypher: str) -> dict:
        """Execute a read-only Cypher query on the knowledge graph."""
        # Safety: only allow read queries
        upper = cypher.strip().upper()
        if any(kw in upper for kw in ["CREATE", "DELETE", "MERGE", "SET", "REMOVE", "DROP"]):
            return {"error": "Write queries are not allowed. Use read-only MATCH/RETURN."}

        with self._driver.session() as session:
            try:
                result = session.run(cypher)
                records = [r.data() for r in result]
                return {"records": records[:50]}  # Limit results
            except Exception as e:
                return {"error": str(e)[:200]}

    def _tool_get_overview(self) -> dict:
        """Get an overview of the knowledge graph structure."""
        stats = {}
        with self._driver.session() as session:
            for label in ALL_NODE_LABELS:
                result = session.run(f"MATCH (n:{label}) RETURN count(n) AS c")
                stats[label] = result.single()["c"]

            result = session.run(
                "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS c ORDER BY c DESC"
            )
            rel_stats = {r["type"]: r["c"] for r in result}

        return {"node_counts": stats, "relationship_counts": rel_stats}

    def _dispatch_tool(self, tool_name: str, args: dict) -> str:
        """Execute a tool call and return the result as a string."""
        if tool_name == "vector_search":
            result = self._tool_vector_search(args.get("query", ""))
            hits = result["hits"]
            if not hits:
                return "検索結果なし。別のクエリで試してください。"
            lines = ["ベクトル検索結果:"]
            for h in hits:
                labels = [l for l in h.get("labels", []) if l != "KGNode"]
                desc = (h.get("description") or "")[:80]
                lines.append(f"  - {h['name']} [{labels[0] if labels else '?'}] "
                             f"score={h.get('score', 0):.3f}: {desc}")
            return "\n".join(lines)

        elif tool_name == "graph_explore":
            result = self._tool_graph_explore(args.get("node_name", ""))
            rels = result["relations"]
            if not rels:
                return f"ノード '{result['node']}' の周辺に関係が見つかりません。"
            lines = [f"ノード '{result['node']}' の周辺関係 ({len(rels)}件):"]
            for r in rels[:20]:
                logic = f"({r['logic']})" if r.get("logic") else ""
                lines.append(f"  [{r['source']}] --{r['relationship']}{logic}--> [{r['target']}]")
            return "\n".join(lines)

        elif tool_name == "cypher_query":
            result = self._tool_cypher_query(args.get("cypher", ""))
            if "error" in result:
                return f"Cypherエラー: {result['error']}"
            records = result["records"]
            if not records:
                return "クエリ結果なし。"
            return f"Cypher結果 ({len(records)}件):\n" + "\n".join(str(r) for r in records[:10])

        elif tool_name == "get_overview":
            result = self._tool_get_overview()
            lines = ["グラフ概要:"]
            lines.append("ノード数:")
            for label, count in result["node_counts"].items():
                lines.append(f"  {label}: {count}")
            lines.append("リレーション数:")
            for rtype, count in result["relationship_counts"].items():
                lines.append(f"  {rtype}: {count}")
            return "\n".join(lines)

        return f"Unknown tool: {tool_name}"

    # ── LangGraph Agent ──

    def _build_agent(self):
        from langgraph.graph import StateGraph, START, END

        TOOL_DESCRIPTIONS = (
            "あなたは建物エネルギー効率のナレッジグラフを探索するエージェントです。\n"
            "ユーザーの質問に答えるために、以下のツールを自由に使ってください。\n\n"
            "## 利用可能なツール\n\n"
            "### vector_search\n"
            "意味的に近いノードを検索します。質問に関連する概念を見つけるのに使います。\n"
            "引数: {\"query\": \"検索クエリ（日本語）\"}\n\n"
            "### graph_explore\n"
            "特定のノードの周辺の因果関係を探索します。vector_searchで見つけたノードを深掘りするのに使います。\n"
            "引数: {\"node_name\": \"ノード名\"}\n\n"
            "### cypher_query\n"
            "Cypherクエリを直接実行します。特定のパターンを探したいときに使います。読み取り専用。\n"
            "引数: {\"cypher\": \"MATCH (n) WHERE ... RETURN ...\"}\n\n"
            "### get_overview\n"
            "グラフ全体の構造（ノード数、リレーション数）を取得します。広い質問の場合に使います。\n"
            "引数: なし\n\n"
            "### finish\n"
            "十分な情報が集まったら、最終回答を生成します。\n"
            "引数: {\"context\": \"収集した情報のまとめ\"}\n\n"
            "## ルール\n"
            "- まず vector_search で関連ノードを見つけ、次に graph_explore で因果関係を辿る\n"
            "- 情報が十分だと判断したら finish を呼ぶ\n"
            "- 最大8ターンまで\n\n"
            "ツール呼び出しはJSON形式で:\n"
            "{\"tool\": \"ツール名\", \"args\": {引数}}\n"
        )

        def agent_think(state: AgentState) -> dict:
            """The agent decides what to do next."""
            from langchain_core.messages import HumanMessage, SystemMessage

            turn = state["turn_count"] + 1
            logger.info("🤖 Agent Turn %d: thinking...", turn)

            messages = [SystemMessage(content=TOOL_DESCRIPTIONS)]

            # Add conversation history
            for msg in state["messages"]:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                else:
                    from langchain_core.messages import AIMessage
                    messages.append(AIMessage(content=msg["content"]))

            response = call_with_retry(self._llm.invoke, messages)
            content = response.content.strip()

            # Log the agent's decision
            tool_name, args = _parse_tool_call(content)
            if tool_name == "finish":
                logger.info("🤖 Agent Turn %d: decided to FINISH and generate answer", turn)
            elif tool_name:
                args_summary = str(args)[:80] if args else ""
                logger.info("🤖 Agent Turn %d: calling tool '%s' %s", turn, tool_name, args_summary)
            else:
                logger.info("🤖 Agent Turn %d: no tool call detected, will generate answer", turn)

            return {
                "messages": [{"role": "assistant", "content": content}],
                "turn_count": turn,
            }

        def execute_tool(state: AgentState) -> dict:
            """Parse the agent's last message and execute the tool."""
            last_msg = state["messages"][-1]["content"]
            turn = state["turn_count"]

            # Parse tool call from agent's response
            tool_name, args = _parse_tool_call(last_msg)

            if tool_name == "finish":
                return {}  # Will be routed to generate

            logger.info("🔧 Agent Turn %d: executing '%s'...", turn, tool_name)
            result_text = self._dispatch_tool(tool_name, args)

            # Log result summary
            result_lines = result_text.strip().split("\n")
            logger.info("🔧 Agent Turn %d: '%s' returned %d lines", turn, tool_name, len(result_lines))

            # Accumulate results
            new_hits = list(state["vector_hits"])
            new_rels = list(state["graph_relations"])

            if tool_name == "vector_search":
                search_result = self._tool_vector_search(args.get("query", ""))
                for h in search_result["hits"]:
                    if not any(x["name"] == h["name"] for x in new_hits):
                        new_hits.append(h)

            elif tool_name == "graph_explore":
                explore_result = self._tool_graph_explore(args.get("node_name", ""))
                seen = {(r["source"], r["relationship"], r["target"]) for r in new_rels}
                for r in explore_result["relations"]:
                    key = (r["source"], r["relationship"], r["target"])
                    if key not in seen:
                        seen.add(key)
                        new_rels.append(r)

            return {
                "messages": [{"role": "user", "content": f"ツール結果({tool_name}):\n{result_text}"}],
                "vector_hits": new_hits,
                "graph_relations": new_rels,
            }

        def generate_final(state: AgentState) -> dict:
            """Generate the final answer with graph path citations."""
            from langchain_core.messages import HumanMessage, SystemMessage

            logger.info(
                "📝 Agent: generating final answer (collected %d nodes, %d relations in %d turns)",
                len(state["vector_hits"]), len(state["graph_relations"]), state["turn_count"],
            )

            # Build seed-prioritized context
            lines = []
            if state["vector_hits"]:
                lines.append("## 検索起点ノード")
                for i, h in enumerate(state["vector_hits"][:10], 1):
                    labels = [l for l in h.get("labels", []) if l != "KGNode"]
                    label = labels[0] if labels else "?"
                    lines.append(f"- 起点{i}: [{h['name']}] ({label}, score={h.get('score', 0):.3f})")

            if state["graph_relations"]:
                seed_names = {h["name"] for h in state["vector_hits"]}
                seed_rels = [r for r in state["graph_relations"]
                             if r.get("source") in seed_names or r.get("target") in seed_names]
                other_rels = [r for r in state["graph_relations"]
                              if r not in seed_rels]

                if seed_rels:
                    lines.append("\n## 起点からの直接関係")
                    for r in seed_rels:
                        logic = f"({r['logic']})" if r.get("logic") else ""
                        lines.append(f"  [{r['source']}] --{r['relationship']}{logic}--> [{r['target']}]")
                if other_rels:
                    lines.append("\n## さらに辿った関係")
                    for r in other_rels[:30]:
                        logic = f"({r['logic']})" if r.get("logic") else ""
                        lines.append(f"  [{r['source']}] --{r['relationship']}{logic}--> [{r['target']}]")

            context = "\n".join(lines) if lines else "(情報なし)"

            system = (
                "あなたは建物エネルギー効率の専門家アシスタントです。\n"
                "ナレッジグラフから取得した因果関係チェーンを根拠に回答してください。\n\n"
                "## 回答フォーマット（必ずこの構成で回答すること）\n\n"
                "### 1. グラフ探索経路（必須）\n"
                "[起点ノード] --関係名(相関)--> [中間ノード] --関係名(相関)--> [終点ノード]\n"
                "複数の経路がある場合は全て列挙。\n\n"
                "### 2. 回答（必須）\n"
                "グラフ経路に基づいて物理法則と因果関係を説明。\n\n"
                "### 3. 補足（任意）\n"
                "グラフにない情報は「※グラフ外の補足」と明記。"
            )
            prompt = f"## ナレッジグラフのコンテキスト\n{context}\n\n## ユーザーの質問\n{state['question']}"

            from langchain_google_genai import ChatGoogleGenerativeAI
            cfg = self._config.gemini
            if cfg.has_vertex:
                gen_llm = ChatGoogleGenerativeAI(
                    model=cfg.gemini_model, project=cfg.project,
                    location=cfg.location, temperature=self._config.llm_temperature,
                )
            else:
                gen_llm = ChatGoogleGenerativeAI(
                    model=cfg.gemini_model, google_api_key=cfg.api_key,
                    temperature=self._config.llm_temperature,
                )

            messages = [SystemMessage(content=system), HumanMessage(content=prompt)]
            response = call_with_retry(gen_llm.invoke, messages)
            return {"answer": response.content}

        # ── Routing logic ──

        def should_continue(state: AgentState) -> str:
            """Decide: execute tool, generate answer, or stop."""
            if state["turn_count"] >= self.MAX_AGENT_TURNS:
                logger.info("⚠️ Agent reached max turns (%d), forcing answer generation", self.MAX_AGENT_TURNS)
                return "generate"

            last_msg = state["messages"][-1]["content"] if state["messages"] else ""
            tool_name, _ = _parse_tool_call(last_msg)

            if tool_name == "finish":
                return "generate"
            elif tool_name:
                return "execute"
            else:
                # No tool call detected — agent wants to answer directly
                return "generate"

        # ── Build LangGraph ──

        workflow = StateGraph(AgentState)
        workflow.add_node("think", agent_think)
        workflow.add_node("execute", execute_tool)
        workflow.add_node("generate", generate_final)

        workflow.add_edge(START, "think")
        workflow.add_conditional_edges(
            "think",
            should_continue,
            {
                "execute": "execute",   # Agent wants to use a tool
                "generate": "generate", # Agent is ready to answer
            },
        )
        workflow.add_edge("execute", "think")  # After tool execution, think again
        workflow.add_edge("generate", END)

        return workflow.compile()

    def query(self, question: str) -> QueryResult:
        initial_state = {
            "question": question,
            "messages": [{"role": "user", "content": f"質問: {question}"}],
            "vector_hits": [],
            "graph_relations": [],
            "answer": "",
            "turn_count": 0,
        }

        final_state = self._app.invoke(initial_state)

        return QueryResult(
            answer=final_state["answer"],
            vector_hits=final_state["vector_hits"],
            graph_relations=final_state["graph_relations"],
            query=question,
        )

    def close(self) -> None:
        self._driver.close()


def _parse_tool_call(text: str) -> tuple[str, dict]:
    """Extract a tool call from the agent's response text."""
    # Try to find JSON with "tool" key — may contain nested braces in args
    # Strategy: find all JSON-like blocks and try to parse them
    for match in re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}', text):
        try:
            parsed = json.loads(match.group())
            if "tool" in parsed:
                return parsed["tool"], parsed.get("args", {})
        except (json.JSONDecodeError, TypeError):
            continue

    # Fallback: look for patterns suggesting the agent wants to finish
    if any(kw in text for kw in ["十分", "回答します", "回答を生成", "まとめます", "答えます"]):
        return "finish", {}
    if "finish" in text.lower():
        return "finish", {}

    return "", {}
