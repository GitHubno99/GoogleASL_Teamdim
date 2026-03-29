"""Analyze user queries to extract entities and determine search strategy."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from google.genai import types

from src.config import GeminiConfig, create_genai_client, call_with_retry

logger = logging.getLogger(__name__)

ANALYSIS_PROMPT = """\
あなたは建物エネルギー効率の専門家です。
ユーザーの質問を分析し、ナレッジグラフ検索に必要な情報を抽出してください。

## 分析項目
1. entities: 質問に含まれるエンティティ（物理用語、建材、指標など）
2. search_type: 検索タイプ
   - "local": 特定の概念について知りたい場合
   - "global": 全体的な関係性や概要を知りたい場合
   - "hybrid": 特定概念の周辺関係も含めて知りたい場合

## 出力（JSON）
```json
{{
  "entities": ["エンティティ1", "エンティティ2"],
  "search_type": "local | global | hybrid",
  "reformulated_query": "検索に適した形に言い換えた質問文"
}}
```

ユーザーの質問:
{query}
"""


@dataclass
class QueryAnalysis:
    entities: list[str]
    search_type: str  # "local" | "global" | "hybrid"
    reformulated_query: str


class QueryAnalyzer:
    """Analyzes user queries to plan the retrieval strategy."""

    def __init__(self, config: GeminiConfig) -> None:
        self._client = create_genai_client(config)
        self._model = config.gemini_model

    def analyze(self, query: str) -> QueryAnalysis:
        prompt = ANALYSIS_PROMPT.format(query=query)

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
        analysis = QueryAnalysis(
            entities=raw.get("entities", []),
            search_type=raw.get("search_type", "hybrid"),
            reformulated_query=raw.get("reformulated_query", query),
        )
        logger.info(
            "Query analysis: type=%s, entities=%s",
            analysis.search_type,
            analysis.entities,
        )
        return analysis
