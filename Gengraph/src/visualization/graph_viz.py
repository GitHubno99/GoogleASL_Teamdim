"""Neo4j Browser visualization — zero DB writes.

All views are purely read-only. No QueryTrace nodes are created.
The query text and seed info are shown as Cypher comments.
"""

from __future__ import annotations

import logging
import webbrowser
from urllib.parse import quote

logger = logging.getLogger(__name__)

NEO4J_BROWSER_URL = "http://localhost:7474"


def _node_names_from_hits(vector_hits: list[dict]) -> list[str]:
    return [h["name"] for h in vector_hits]


def _all_node_names(
    vector_hits: list[dict], graph_relations: list[dict]
) -> list[str]:
    names: set[str] = set()
    for h in vector_hits:
        if h.get("name"):
            names.add(h["name"])
    for r in graph_relations:
        if r.get("source"):
            names.add(r["source"])
        if r.get("target"):
            names.add(r["target"])
    return sorted(names)


def _seed_comment(vector_hits: list[dict], query: str) -> str:
    """Build a Cypher comment header showing the query and seeds."""
    lines = [f"// 質問: {query}"] if query else []
    lines.append("// シードノード(検索起点):")
    for i, h in enumerate(vector_hits, 1):
        labels = [l for l in h.get("labels", []) if l != "KGNode"]
        label = labels[0] if labels else "?"
        lines.append(f"//   {i}. {h['name']} [{label}] score={h.get('score', 0):.3f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cypher builders — all read-only
# ---------------------------------------------------------------------------


def build_full_cypher(
    vector_hits: list[dict], graph_relations: list[dict], query: str = ""
) -> str:
    """Full view: all referenced nodes + all KG relationships between them.

    Seed nodes and traversed nodes are shown with their connecting causal edges.
    """
    all_names = _all_node_names(vector_hits, graph_relations)
    if not all_names:
        return "// No nodes to visualize\nRETURN 'empty' AS status"

    seed_names = _node_names_from_hits(vector_hits)
    names_literal = "[" + ", ".join(f"'{n}'" for n in all_names) + "]"
    seeds_literal = "[" + ", ".join(f"'{n}'" for n in seed_names) + "]"
    header = _seed_comment(vector_hits, query)

    return f"""\
{header}
// ★=シード(検索起点), ●=探索で辿ったノード

WITH {names_literal} AS allNames, {seeds_literal} AS seedNames
MATCH (a)-[r]->(b)
WHERE a.name IN allNames AND b.name IN allNames
RETURN a, r, b"""


def build_causal_cypher(
    vector_hits: list[dict], graph_relations: list[dict], query: str = ""
) -> str:
    """Causal chain: only the relationships discovered during traversal."""
    if not graph_relations:
        return "// No causal relations found\nRETURN 'empty' AS status"

    header = _seed_comment(vector_hits, query)
    union_parts: list[str] = []
    for rel in graph_relations:
        src = rel["source"].replace("'", "\\'")
        tgt = rel["target"].replace("'", "\\'")
        rtype = rel["relationship"]
        union_parts.append(
            f"MATCH (a {{name: '{src}'}})-[r:{rtype}]->(b {{name: '{tgt}'}}) RETURN a, r, b"
        )

    return (
        f"{header}\n"
        "// === 因果関係チェーン ===\n\n"
        + "\nUNION\n".join(union_parts)
    )


def build_seeds_cypher(
    vector_hits: list[dict], graph_relations: list[dict], query: str = ""
) -> str:
    """Seed expansion: seed nodes + their immediate KG neighbors."""
    seed_names = _node_names_from_hits(vector_hits)
    if not seed_names:
        return "// No seed nodes\nRETURN 'empty' AS status"

    header = _seed_comment(vector_hits, query)
    names_literal = "[" + ", ".join(f"'{n}'" for n in seed_names) + "]"

    return f"""\
{header}
// === シードノード + 直接の隣接ノード ===

WITH {names_literal} AS seeds
MATCH (seed)-[r]-(neighbor)
WHERE seed.name IN seeds
RETURN seed, r, neighbor"""


def build_path_cypher(
    vector_hits: list[dict], graph_relations: list[dict], query: str = ""
) -> str:
    """Shortest paths between seed nodes through KG relationships."""
    seed_names = _node_names_from_hits(vector_hits)
    if len(seed_names) < 2:
        return build_seeds_cypher(vector_hits, graph_relations, query)

    header = _seed_comment(vector_hits, query)
    names_literal = "[" + ", ".join(f"'{n}'" for n in seed_names) + "]"

    return f"""\
{header}
// === シード間の最短パス ===

WITH {names_literal} AS seedNames
MATCH (s1), (s2)
WHERE s1.name IN seedNames AND s2.name IN seedNames AND id(s1) < id(s2)
MATCH path = shortestPath((s1)-[*..4]-(s2))
RETURN path"""


# ---------------------------------------------------------------------------
# View registry and browser integration
# ---------------------------------------------------------------------------

VIEW_BUILDERS = {
    "full": build_full_cypher,
    "causal": build_causal_cypher,
    "seeds": build_seeds_cypher,
    "path": build_path_cypher,
}

ALL_VIEWS = set(VIEW_BUILDERS.keys())


def open_in_neo4j_browser(cypher: str, browser_url: str = NEO4J_BROWSER_URL) -> str:
    """Open a Cypher query in Neo4j Browser via URL."""
    encoded = quote(cypher)
    url = f"{browser_url}/browser/?cmd=edit&arg={encoded}"
    webbrowser.open(url)
    return url


def visualize_retrieval(
    vector_hits: list[dict],
    graph_relations: list[dict],
    query: str = "",
    browser_url: str = NEO4J_BROWSER_URL,
    auto_open: bool = True,
    view: str = "full",
    **_kwargs,
) -> dict:
    """Visualize retrieval results in Neo4j Browser. No DB writes.

    Views:
        "full"    — all traced nodes + their KG relationships
        "causal"  — only the discovered causal edges
        "seeds"   — seed nodes + immediate neighbors
        "path"    — shortest paths between seeds
    """
    builder = VIEW_BUILDERS.get(view, build_full_cypher)
    cypher = builder(vector_hits, graph_relations, query)

    url = None
    if auto_open:
        url = open_in_neo4j_browser(cypher, browser_url)

    return {"cypher": cypher, "opened_url": url}
