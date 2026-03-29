"""Parse knowledge JSON files into processable chunks.

Supports two formats:
  1. "chapters" format — data/knowledge/building_physics.json style
  2. "pages" format   — json/result.json style (page_number, page_title, text)

The parser auto-detects the format from the top-level keys.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class KnowledgeChunk:
    """A logical chunk of knowledge ready for entity extraction."""

    chapter_title: str
    content: str
    formulas: list[dict]

    @property
    def text(self) -> str:
        """Flatten the chunk into a single text block for the LLM."""
        parts = [f"# {self.chapter_title}", self.content]
        for f in self.formulas:
            parts.append(f"\n## 公式: {f['name']}")
            parts.append(f"式: {f['expression']}")
            for var, desc in f.get("variables", {}).items():
                parts.append(f"  - {var}: {desc}")
        return "\n".join(parts)


def _clean_text(raw: str) -> str:
    """Remove noisy citation markers and excessive whitespace from page text."""
    # Remove inline citation-like noise: ☒, GitHub, ScienceDirect, ResearchGate, etc.
    text = re.sub(r"☒\s*", "", raw)
    text = re.sub(
        r"\b(GitHub|ScienceDirect|ResearchGate|Wikipedia|Slideshare|"
        r"Engrxiv|OnelearningAndreas on Data|Energy-Models|"
        r"Department of Energy|InterNACHI|Building Science|"
        r"Penn State University|Sustainability-directory|"
        r"University of Edinburgh Re|PubMed Central|PDH Online|"
        r"Semantic Scholar|Google Scholar|Cornell Cooperative Exten|"
        r"Window Digest|Sustainability Workshop|GreenBuildingAdvisor|"
        r"Energy Vanguard|Concretecalculate|NEOtech Coatings|"
        r"Sensiblehouse|Apex Surveys|Royal Society.*?Publishing|"
        r"Royal Society Open Science|Modelur|Emu Passive|"
        r"Northeast Energy Efficienc|FenestraPro|Graboyes|"
        r"tec-science|Designing Buildings|OsU|GBCE|RStudio)\s*\.{0,3}\s*\+?\d*",
        "",
        text,
    )
    # Remove leftover <!-- PageNumber --> tags
    text = re.sub(r"<!--.*?-->", "", text)
    # Collapse multiple blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_chapters_format(data: dict) -> list[KnowledgeChunk]:
    """Parse the original chapters-based JSON format."""
    chunks: list[KnowledgeChunk] = []
    for chapter in data.get("chapters", []):
        chunk = KnowledgeChunk(
            chapter_title=chapter["title"],
            content=chapter.get("content", ""),
            formulas=chapter.get("formulas", []),
        )
        chunks.append(chunk)
    return chunks


def _parse_pages_format(data: dict) -> list[KnowledgeChunk]:
    """Parse the page-based JSON format (result.json style).

    Each page becomes a KnowledgeChunk with:
    - chapter_title = first line of page_title (cleaned)
    - content = cleaned page text
    - formulas = [] (formulas are embedded in the text, LLM will extract them)
    """
    chunks: list[KnowledgeChunk] = []
    for page in data.get("content", []):
        raw_title = page.get("page_title", f"Page {page.get('page_number', '?')}")
        # Flatten newlines in title
        raw_title = re.sub(r"\s*\n\s*", " ", raw_title)
        # Take only the first segment: split on comma, or "2." / "2案目" numbering
        title = re.split(r",\s*|\s+\d+[\.\)案目:：]+\s*", raw_title)[0].strip()
        # Remove leading numbered prefix like "1. " or "1案目: "
        title = re.sub(r"^\d+[\.\)案目:：\s]+", "", title).strip()
        if not title:
            title = f"Page {page.get('page_number', '?')}"

        raw_text = page.get("text", "")
        content = _clean_text(raw_text)

        if not content:
            continue

        chunk = KnowledgeChunk(
            chapter_title=title,
            content=content,
            formulas=[],  # Formulas are inline in the text; LLM extraction will handle them
        )
        chunks.append(chunk)
    return chunks


def parse_knowledge_file(path: Path) -> list[KnowledgeChunk]:
    """Parse a knowledge JSON file, auto-detecting the format.

    Supported formats:
    - "chapters" format: {"chapters": [{"title": ..., "content": ..., "formulas": [...]}]}
    - "pages" format: {"content": [{"page_number": ..., "text": ..., "page_title": ...}]}
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    # Auto-detect format
    if "chapters" in data:
        chunks = _parse_chapters_format(data)
        fmt = "chapters"
    elif "content" in data and isinstance(data["content"], list):
        # Check if it looks like pages format (has page_number)
        first = data["content"][0] if data["content"] else {}
        if "page_number" in first or "text" in first:
            chunks = _parse_pages_format(data)
            fmt = "pages"
        else:
            chunks = _parse_chapters_format(data)
            fmt = "chapters"
    else:
        raise ValueError(
            f"Unrecognized JSON format in {path}. "
            "Expected top-level 'chapters' or 'content' array."
        )

    logger.info("Parsed %d chunks from %s (format=%s)", len(chunks), path.name, fmt)
    return chunks
