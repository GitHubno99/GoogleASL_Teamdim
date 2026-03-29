"""Extract entities and relations from knowledge chunks using Gemini."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from google.genai import types

from src.config import GeminiConfig, create_genai_client, call_with_retry
from src.graph.schema import ALL_NODE_LABELS

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """\
あなたは建物エネルギー効率の専門家です。
以下のテキストから、ナレッジグラフ用のエンティティとリレーションを抽出してください。

## ノードタイプ（label）
- Phenomenon: 物理現象（例: 熱伝導, 日射取得, 換気）
- Formula: 公式（例: 熱貫流率計算式）
- Variable: 変数・パラメータ（例: 熱伝導率λ, 壁面積）
- MaterialProperty: 建材特性（例: 断熱材の熱伝導率）
- Metric: 評価指標（例: 冷房負荷, 暖房負荷, U値）
- BuildingElement: 建物要素（例: 壁, 屋根, 窓, 庇）

## リレーションタイプ（type）
- INFLUENCES: 影響を与える
- CALCULATED_BY: 〜で計算される
- DEPENDS_ON: 〜に依存する
- PART_OF: 構成要素
- REDUCES: 低減する
- INCREASES: 増大させる
- HAS_VARIABLE: 公式が変数を持つ
- PROPERTY_OF: 〜の特性

## 重要な注意点
- 表記揺れを統一してください（例: 「熱伝導」と「熱伝導率」が同じ概念を指す場合は統一）
- 各ノードに日本語の name と description を付与してください
- リレーションには logic（正の相関/負の相関/構成要素）と context（前提条件）を付与してください

## 出力フォーマット（JSON）
```json
{{
  "nodes": [
    {{"label": "...", "name": "...", "description": "..."}}
  ],
  "relationships": [
    {{
      "source_name": "...",
      "source_label": "...",
      "type": "...",
      "target_name": "...",
      "target_label": "...",
      "logic": "正の相関 | 負の相関 | 構成要素",
      "context": "..."
    }}
  ]
}}
```

---
テキスト:
{text}
"""


@dataclass
class ExtractedNode:
    label: str
    name: str
    description: str


@dataclass
class ExtractedRelation:
    source_name: str
    source_label: str
    rel_type: str
    target_name: str
    target_label: str
    logic: str
    context: str


@dataclass
class ExtractionResult:
    nodes: list[ExtractedNode]
    relationships: list[ExtractedRelation]


def _sanitize_label(raw: str, allowed_labels: list[str] | None = None) -> str:
    """Clean up a node label from LLM output.

    Handles: '[Metric]' -> 'Metric', 'metric' -> 'Metric', unknown -> first allowed label
    If allowed_labels is None, uses ALL_NODE_LABELS (building-energy default).
    """
    labels = allowed_labels or ALL_NODE_LABELS
    cleaned = raw.strip().strip("[]").strip()
    # Match against known labels (case-insensitive)
    label_lower = {l.lower(): l for l in labels}
    if cleaned.lower() in label_lower:
        return label_lower[cleaned.lower()]
    # Fuzzy: check if known label is contained
    for key, val in label_lower.items():
        if key in cleaned.lower():
            return val
    fallback = labels[0] if labels else "Phenomenon"
    logger.warning("Unknown label '%s', defaulting to %s", raw, fallback)
    return fallback


def _sanitize_rel_type(raw: str) -> str:
    """Clean up a relationship type. Must be a valid Cypher identifier."""
    cleaned = raw.strip().upper().replace(" ", "_").replace("-", "_")
    # Remove non-alphanumeric/underscore chars
    cleaned = "".join(c for c in cleaned if c.isalnum() or c == "_")
    return cleaned or "RELATES_TO"


class KnowledgeExtractor:
    """Uses Gemini to extract structured KG triples from text."""

    def __init__(self, config: GeminiConfig, domain=None) -> None:
        self._client = create_genai_client(config)
        self._model = config.gemini_model
        self._domain = domain  # DomainConfig or None (default = building-energy)
        self._allowed_labels = domain.node_labels if domain else ALL_NODE_LABELS
        self._extraction_prompt = domain.extraction_prompt if domain else EXTRACTION_PROMPT

    def extract(self, text: str) -> ExtractionResult:
        """Send text to Gemini and parse structured output."""
        prompt = self._extraction_prompt.format(text=text)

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
        al = self._allowed_labels
        nodes = [
            ExtractedNode(
                label=_sanitize_label(n["label"], al),
                name=n["name"].strip(),
                description=n.get("description", ""),
            )
            for n in raw.get("nodes", [])
        ]
        relationships = [
            ExtractedRelation(
                source_name=r["source_name"].strip(),
                source_label=_sanitize_label(r["source_label"], al),
                rel_type=_sanitize_rel_type(r["type"]),
                target_name=r["target_name"].strip(),
                target_label=_sanitize_label(r["target_label"], al),
                logic=r.get("logic", ""),
                context=r.get("context", ""),
            )
            for r in raw.get("relationships", [])
        ]

        logger.info(
            "Extracted %d nodes, %d relationships",
            len(nodes),
            len(relationships),
        )
        return ExtractionResult(nodes=nodes, relationships=relationships)
