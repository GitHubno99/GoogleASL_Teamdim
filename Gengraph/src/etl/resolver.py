"""Entity resolution: deduplicate new nodes against each other AND existing DB nodes."""

from __future__ import annotations

import json
import logging

from google.genai import types

from src.config import GeminiConfig, create_genai_client, call_with_retry
from src.etl.extractor import ExtractedNode, ExtractionResult, _sanitize_label
from src.graph.client import Neo4jClient

logger = logging.getLogger(__name__)

RESOLUTION_PROMPT = """\
あなたはナレッジグラフのエンティティ統合の専門家です。

## タスク
「新規エンティティ」の中に、「既存エンティティ」と同一概念を指すものがあれば、
既存の名前に統一してください。また、新規同士の重複も統合してください。

## 既存エンティティ（DB内に存在するもの）:
{existing_entities}

## 新規エンティティ（今回抽出されたもの）:
{new_entities}

## ルール
- 同じ物理概念を別の表記で指しているものを統合する（例: 「U値」と「熱貫流率」）
- 既存エンティティに一致するものがあれば、**既存の名前を canonical_name** にする
- 新規同士の重複も統合する
- 確信がないものは統合しない（誤統合よりは重複の方がマシ）

## 出力（JSON）
```json
{{
  "merges": [
    {{
      "canonical_name": "統一名（既存にあればその名前）",
      "canonical_label": "統一先のラベル（既存にあればそのラベル）",
      "aliases": ["別名1", "別名2"]
    }}
  ]
}}
```

統一が不要な場合は空の merges リストを返してください。
"""


class EntityResolver:
    """Detects and merges duplicate entities via LLM, considering existing DB nodes."""

    def __init__(self, config: GeminiConfig, neo4j_client: Neo4jClient | None = None) -> None:
        self._client = create_genai_client(config)
        self._model = config.gemini_model
        self._neo4j = neo4j_client

    def _get_existing_entities(self) -> str:
        """Fetch existing node names from Neo4j for cross-reference."""
        if self._neo4j is None:
            return "(なし — 新規DB)"

        results = self._neo4j.execute_read(
            """
            MATCH (n)
            WHERE n:Phenomenon OR n:Formula OR n:Variable
               OR n:MaterialProperty OR n:Metric OR n:BuildingElement
            RETURN labels(n) AS labels, n.name AS name
            ORDER BY n.name
            """
        )
        if not results:
            return "(なし — 空のDB)"

        lines = []
        for r in results:
            label = next((l for l in r["labels"] if l != "KGNode"), "?")
            lines.append(f"- [{label}] {r['name']}")
        return "\n".join(lines)

    def resolve(self, result: ExtractionResult) -> ExtractionResult:
        """Return a new ExtractionResult with duplicates merged.

        Resolves against:
        1. Other nodes in the same extraction (same JSON chunk)
        2. Existing nodes already in the Neo4j database
        """
        new_entity_text = "\n".join(
            f"- [{n.label}] {n.name}: {n.description}" for n in result.nodes
        )
        existing_entity_text = self._get_existing_entities()

        prompt = RESOLUTION_PROMPT.format(
            existing_entities=existing_entity_text,
            new_entities=new_entity_text,
        )

        response = call_with_retry(
            self._client.models.generate_content,
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )

        raw = json.loads(response.text)
        merges = raw.get("merges", [])
        if not merges:
            return result

        # Build alias -> (canonical_name, canonical_label) mapping
        alias_map: dict[str, str] = {}
        label_map: dict[str, str] = {}
        for m in merges:
            canonical = m["canonical_name"]
            canonical_label = m.get("canonical_label", "")
            if canonical_label:
                label_map[canonical] = _sanitize_label(canonical_label)
            for alias in m.get("aliases", []):
                alias_map[alias] = canonical

        logger.info("Resolved %d aliases into canonical names", len(alias_map))

        # Deduplicate nodes
        seen: dict[str, ExtractedNode] = {}
        for node in result.nodes:
            resolved_name = alias_map.get(node.name, node.name)
            if resolved_name not in seen:
                resolved_label = label_map.get(resolved_name, node.label)
                seen[resolved_name] = ExtractedNode(
                    label=resolved_label,
                    name=resolved_name,
                    description=node.description,
                )
        nodes = list(seen.values())

        # Remap relationships
        relationships = []
        for rel in result.relationships:
            rel.source_name = alias_map.get(rel.source_name, rel.source_name)
            rel.target_name = alias_map.get(rel.target_name, rel.target_name)
            if rel.source_name in label_map:
                rel.source_label = label_map[rel.source_name]
            if rel.target_name in label_map:
                rel.target_label = label_map[rel.target_name]
            relationships.append(rel)

        return ExtractionResult(nodes=nodes, relationships=relationships)
