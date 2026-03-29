"""Domain-specific schema and prompt definitions.

Each domain defines:
- Node labels (what types of concepts exist)
- Relationship types (how concepts relate)
- Extraction prompt (instructions for the LLM)

Adding a new domain:
1. Add an entry to DOMAINS dict below
2. Use it with --domain option: graphrag ingest --domain automotive ...
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DomainConfig:
    """Configuration for a knowledge domain."""

    name: str
    description: str
    node_labels: list[str]
    relationship_types: list[str]
    extraction_prompt: str


# ---------------------------------------------------------------------------
# Domain: building-energy (default)
# ---------------------------------------------------------------------------

_BUILDING_ENERGY_PROMPT = """\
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

BUILDING_ENERGY = DomainConfig(
    name="building-energy",
    description="建物エネルギー効率",
    node_labels=[
        "Phenomenon", "Formula", "Variable",
        "MaterialProperty", "Metric", "BuildingElement",
    ],
    relationship_types=[
        "INFLUENCES", "CALCULATED_BY", "DEPENDS_ON", "PART_OF",
        "REDUCES", "INCREASES", "HAS_VARIABLE", "PROPERTY_OF",
    ],
    extraction_prompt=_BUILDING_ENERGY_PROMPT,
)


# ---------------------------------------------------------------------------
# Domain: automotive
# ---------------------------------------------------------------------------

_AUTOMOTIVE_PROMPT = """\
あなたは自動車の機能・操作に関する専門家です。
以下のテキスト（自動車の取扱説明書）から、ナレッジグラフ用のエンティティとリレーションを抽出してください。

## ノードタイプ（label）
- Function: 機能・システム（例: アドバンストパーク, クルーズコントロール, レーンキーピングアシスト）
- Component: 部品・装置（例: クリアランスソナー, カメラ, ブレーキ, ステアリング）
- Sensor: センサー・検知装置（例: 超音波センサー, ミリ波レーダー, 画像認識カメラ）
- Operation: 操作・手順（例: スイッチ押下, シフト操作, ステアリング操作）
- Display: 表示・通知（例: ガイド画面, 警告表示, ブザー音）
- Condition: 条件・状態（例: 車速条件, 駐車スペース検出, 障害物検知）
- Warning: 警告・注意事項（例: 衝突警告, 急ブレーキ作動, 使用制限）
- Mode: モード・設定（例: 並列駐車モード, 縦列駐車モード, メモリモード）

## リレーションタイプ（type）
- ACTIVATES: 起動・作動させる（例: スイッチがシステムを起動）
- CONTROLS: 制御する（例: システムがステアリングを制御）
- DETECTS: 検知する（例: センサーが障害物を検知）
- DISPLAYS: 表示する（例: システムがガイド画面を表示）
- REQUIRES: 必要条件（例: 機能が車速条件を必要とする）
- TRIGGERS: 引き起こす（例: 検知が警告を引き起こす）
- PART_OF: 構成要素（例: センサーがシステムの一部）
- SWITCHES_TO: 切り替える（例: スイッチがモードを切り替える）
- CANCELS: 中止・解除する（例: 操作がシステムを中止する）
- DEPENDS_ON: 依存する（例: 機能が条件に依存する）

## 重要な注意点
- 表記揺れを統一してください（例: 「パーキングアシスト」と「駐車支援」が同じ概念を指す場合は統一）
- 操作手順がある場合、各ステップをOperationノードとして抽出し、順序関係をリレーションで表現してください
- スイッチ名やモード名は具体的に抽出してください
- 各ノードに日本語の name と description を付与してください
- リレーションには logic（操作→結果/条件→判定/構成要素）と context（前提条件や制限事項）を付与してください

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
      "logic": "操作→結果 | 条件→判定 | 構成要素",
      "context": "..."
    }}
  ]
}}
```

---
テキスト:
{text}
"""

AUTOMOTIVE = DomainConfig(
    name="automotive",
    description="自動車の機能・操作",
    node_labels=[
        "Function", "Component", "Sensor", "Operation",
        "Display", "Condition", "Warning", "Mode",
    ],
    relationship_types=[
        "ACTIVATES", "CONTROLS", "DETECTS", "DISPLAYS",
        "REQUIRES", "TRIGGERS", "PART_OF", "SWITCHES_TO",
        "CANCELS", "DEPENDS_ON",
    ],
    extraction_prompt=_AUTOMOTIVE_PROMPT,
)


# ---------------------------------------------------------------------------
# Domain registry
# ---------------------------------------------------------------------------

DOMAINS: dict[str, DomainConfig] = {
    "building-energy": BUILDING_ENERGY,
    "automotive": AUTOMOTIVE,
}

DEFAULT_DOMAIN = "building-energy"


def get_domain(name: str) -> DomainConfig:
    """Get a domain configuration by name."""
    if name not in DOMAINS:
        available = ", ".join(DOMAINS.keys())
        raise ValueError(f"Unknown domain '{name}'. Available: {available}")
    return DOMAINS[name]
