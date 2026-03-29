"""Neo4j Browser Graph Style Sheet (GRASS) for node label color coding.

Pastel color palette with proper caption syntax for Neo4j Browser.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------
# Pastel color palette
# ---------------------------------------------------------------

LABEL_STYLES: dict[str, dict] = {
    "Phenomenon": {
        "color": "#FFAB91",          # パステルコーラル — 物理現象
        "border-color": "#FF8A65",
        "text-color-internal": "#3E2723",
        "caption": "'{name}'",
        "diameter": "65px",
    },
    "Formula": {
        "color": "#80CBC4",          # パステルティール — 公式
        "border-color": "#4DB6AC",
        "text-color-internal": "#004D40",
        "caption": "'{name}'",
        "diameter": "65px",
    },
    "Variable": {
        "color": "#90CAF9",          # パステルブルー — 変数
        "border-color": "#64B5F6",
        "text-color-internal": "#0D47A1",
        "caption": "'{name}'",
        "diameter": "50px",
    },
    "MaterialProperty": {
        "color": "#A5D6A7",          # パステルグリーン — 建材特性
        "border-color": "#81C784",
        "text-color-internal": "#1B5E20",
        "caption": "'{name}'",
        "diameter": "55px",
    },
    "Metric": {
        "color": "#FFE082",          # パステルイエロー — 評価指標
        "border-color": "#FFD54F",
        "text-color-internal": "#E65100",
        "caption": "'{name}'",
        "diameter": "70px",
    },
    "BuildingElement": {
        "color": "#CE93D8",          # パステルパープル — 建物要素
        "border-color": "#BA68C8",
        "text-color-internal": "#4A148C",
        "caption": "'{name}'",
        "diameter": "60px",
    },
    "QueryTrace": {
        "color": "#B0BEC5",          # パステルグレー — 検索トレース
        "border-color": "#90A4AE",
        "text-color-internal": "#263238",
        "caption": "'{query}'",
        "diameter": "80px",
    },
    "Community": {
        "color": "#BCAAA4",          # パステルブラウン — コミュニティ
        "border-color": "#A1887F",
        "text-color-internal": "#3E2723",
        "caption": "'{id}'",
        "diameter": "45px",
    },
}

REL_STYLES: dict[str, dict] = {
    "INFLUENCES":    {"color": "#EF9A9A", "shaft-width": "2px", "caption": "'{logic}'"},
    "CALCULATED_BY": {"color": "#90CAF9", "shaft-width": "2px"},
    "DEPENDS_ON":    {"color": "#FFCC80", "shaft-width": "2px"},
    "PART_OF":       {"color": "#CE93D8", "shaft-width": "1.5px"},
    "REDUCES":       {"color": "#A5D6A7", "shaft-width": "2.5px", "caption": "'{logic}'"},
    "INCREASES":     {"color": "#EF9A9A", "shaft-width": "2.5px", "caption": "'{logic}'"},
    "HAS_VARIABLE":  {"color": "#80CBC4", "shaft-width": "1.5px"},
    "PROPERTY_OF":   {"color": "#B0BEC5", "shaft-width": "1.5px"},
    "TRACE_SEED":    {"color": "#FFD54F", "shaft-width": "4px"},
    "TRACE_PATH":    {"color": "#81D4FA", "shaft-width": "2px"},
}


def generate_grass() -> str:
    """Generate a Neo4j Browser GRASS stylesheet string."""
    lines: list[str] = []
    for label, style in LABEL_STYLES.items():
        props = "\n".join(f"  {k}: {v};" for k, v in style.items())
        lines.append(f"node.{label} {{\n{props}\n}}")
    for rel_type, style in REL_STYLES.items():
        props = "\n".join(f"  {k}: {v};" for k, v in style.items())
        lines.append(f"relationship.{rel_type} {{\n{props}\n}}")
    return "\n\n".join(lines)


def save_grass_file(output_path: Path | None = None) -> Path:
    """Save the GRASS stylesheet to a file."""
    if output_path is None:
        output_path = Path("neo4j-style.grass")
    output_path.write_text(generate_grass(), encoding="utf-8")
    return output_path


def print_style_guide() -> str:
    """Return a human-readable color guide for terminal display."""
    # Map label to Japanese description
    label_desc = {
        "Phenomenon": "物理現象",
        "Formula": "公式",
        "Variable": "変数",
        "MaterialProperty": "建材特性",
        "Metric": "評価指標",
        "BuildingElement": "建物要素",
        "QueryTrace": "質問(検索トレース)",
        "Community": "コミュニティ",
    }
    rel_desc = {
        "INFLUENCES": "影響する",
        "CALCULATED_BY": "〜で計算",
        "DEPENDS_ON": "〜に依存",
        "PART_OF": "構成要素",
        "REDUCES": "低減する",
        "INCREASES": "増大する",
        "HAS_VARIABLE": "変数を持つ",
        "PROPERTY_OF": "〜の特性",
        "TRACE_SEED": "検索起点(シード)",
        "TRACE_PATH": "探索経路",
    }

    lines = ["[bold]ノードラベル[/bold]\n"]
    for label, style in LABEL_STYLES.items():
        color = style["color"]
        desc = label_desc.get(label, "")
        lines.append(f"  [{color}]●[/{color}] {label:20s} {desc}")
    lines.append("")
    lines.append("[bold]リレーション[/bold]\n")
    for rel_type, style in REL_STYLES.items():
        color = style["color"]
        desc = rel_desc.get(rel_type, "")
        lines.append(f"  [{color}]━[/{color}] {rel_type:20s} {desc}")
    return "\n".join(lines)
