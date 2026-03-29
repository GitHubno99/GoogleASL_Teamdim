"""CLI interface for the Building Energy GraphRAG system."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel

from src.config import load_config

console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging")
def main(verbose: bool) -> None:
    """Building Energy GraphRAG — ナレッジグラフベースのエネルギー効率Q&Aシステム"""
    _setup_logging(verbose)


# ---------------------------------------------------------------
# ETL commands
# ---------------------------------------------------------------


@main.command()
@click.option(
    "--data-path",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to a single JSON file",
)
@click.option(
    "--data-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Path to a directory — ingest ALL .json files in it",
)
@click.option(
    "--pages",
    default=None,
    help="Page range to ingest, e.g. '1-3', '5', '1,3,7' (default: all). Applies to each file.",
)
@click.option(
    "--engine",
    type=click.Choice(["native", "langchain"]),
    default="native",
    help="native=カスタム実装, langchain=LangChain/LangGraph実装",
)
@click.option(
    "--domain",
    default="building-energy",
    help="ドメイン (building-energy, automotive). デフォルト: building-energy",
)
def ingest(data_path: Path | None, data_dir: Path | None, pages: str | None, engine: str, domain: str) -> None:
    """STEP 1: Parse knowledge JSON, extract entities, and load into Neo4j."""
    from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

    from src.etl.parser import parse_knowledge_file
    from src.engines.factory import create_ingestor
    from src.domains import get_domain

    config = load_config()
    domain_config = get_domain(domain)
    console.print(f"\n[bold]Engine:[/bold] {engine}  [bold]Domain:[/bold] {domain} ({domain_config.description})\n")

    # Determine which files to ingest
    if data_dir:
        files = sorted(data_dir.glob("*.json"))
        if not files:
            console.print(f"[red]No .json files found in {data_dir}[/red]")
            return
        console.print(f"[bold]Ingesting {len(files)} JSON files from:[/bold] {data_dir}\n")
        for f in files:
            console.print(f"  - {f.name}")
        console.print()
    elif data_path:
        files = [data_path]
    else:
        files = [config.data_dir / "building_physics.json"]

    # Initialize engine
    with console.status(f"[bold green]{engine}エンジンを初期化中 (domain={domain})..."):
        ingestor = create_ingestor(config, engine=engine, domain=domain_config)
    console.print(f"  [green]✓[/green] {engine}エンジン初期化完了\n")

    grand_total_nodes = 0
    grand_total_rels = 0

    for file_idx, filepath in enumerate(files):
        console.print(
            f"[bold cyan]━━━ [{file_idx+1}/{len(files)}] {filepath.name} ━━━[/bold cyan]"
        )

        # Parse
        with console.status("[bold green]JSONを解析中..."):
            chunks = parse_knowledge_file(filepath)
        total_parsed = len(chunks)

        # Filter by page range if specified
        if pages:
            selected = _parse_page_range(pages, total_parsed)
            chunks = [chunks[i] for i in selected if i < len(chunks)]
            console.print(
                f"  [green]✓[/green] {total_parsed} チャンク中 "
                f"[bold]{len(chunks)}[/bold] を選択 (pages={pages})"
            )
        else:
            console.print(f"  [green]✓[/green] {total_parsed} チャンク")

        total_nodes = 0
        total_rels = 0

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=40),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TextColumn("({task.completed}/{task.total})"),
            TimeElapsedColumn(),
            console=console,
        )

        with progress:
            task = progress.add_task("抽出・投入中", total=len(chunks))

            for i, chunk in enumerate(chunks):
                progress.update(task, description=f"[{i+1}/{len(chunks)}] {chunk.chapter_title[:40]}")

                result = ingestor.ingest_chunk(chunk.chapter_title, chunk.text)

                total_nodes += result.nodes
                total_rels += result.relationships
                progress.advance(task)

        console.print(
            f"  [green]✓[/green] {total_nodes} ノード, {total_rels} リレーション\n"
        )
        grand_total_nodes += total_nodes
        grand_total_rels += total_rels

    ingestor.close()

    if len(files) > 1:
        console.print(
            f"[green bold]✓ 全{len(files)}ファイル完了![/green bold] "
            f"合計 {grand_total_nodes} ノード, {grand_total_rels} リレーション\n"
        )
    else:
        console.print(
            f"[green bold]✓ 完了![/green bold] "
            f"{grand_total_nodes} ノード, {grand_total_rels} リレーション\n"
        )


def _parse_page_range(spec: str, total: int) -> list[int]:
    """Parse a page range spec like '1-3', '5', '1,3,7-9' into 0-based indices."""
    indices: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            start_i = max(1, int(start))
            end_i = min(total, int(end))
            indices.update(range(start_i - 1, end_i))
        else:
            idx = int(part) - 1
            if 0 <= idx < total:
                indices.add(idx)
    return sorted(indices)


@main.command()
def build_communities() -> None:
    """STEP 2: Detect communities and generate summaries."""
    from google.genai import types

    from src.config import create_genai_client
    from src.graph.client import Neo4jClient
    from src.graph.community import detect_communities, store_community_summaries

    config = load_config()
    neo4j = Neo4jClient(config.neo4j)
    neo4j.verify_connectivity()

    console.print("[bold]Detecting communities...[/bold]")
    communities = detect_communities(neo4j)
    console.print(f"  Found {len(communities)} communities")

    # Summarize each community via Gemini
    client = create_genai_client(config.gemini)

    summaries = []
    for comm in communities:
        members = ", ".join(comm["members"][:20])
        prompt = (
            f"以下のノード群は建物エネルギー効率のナレッジグラフの1つのコミュニティです。\n"
            f"メンバー: {members}\n"
            f"このコミュニティが扱うテーマを2〜3文で要約してください。"
        )
        resp = client.models.generate_content(
            model=config.vertex.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        summaries.append(
            {
                "community_id": comm["community_id"],
                "summary": resp.text,
                "member_count": comm["member_count"],
            }
        )
        console.print(
            f"  Community {comm['community_id']} "
            f"({comm['member_count']} nodes): summarized"
        )

    store_community_summaries(neo4j, summaries)
    neo4j.close()
    console.print("[green bold]Community summaries stored.[/green bold]")


# ---------------------------------------------------------------
# Query commands
# ---------------------------------------------------------------


@main.command()
@click.option(
    "--mode",
    type=click.Choice(["rag", "fc"]),
    default="rag",
    help="rag=direct retrieval+generation, fc=Gemini function calling",
)
@click.option(
    "--viz/--no-viz",
    default=True,
    help="Visualize retrieval path in Neo4j Browser",
)
@click.option(
    "--viz-view",
    type=click.Choice(["full", "causal", "seeds", "path"]),
    default="full",
    help="full=QueryTrace+因果関係, causal=因果のみ, seeds=シード展開, path=シード間最短経路",
)
@click.option("--engine", type=click.Choice(["native", "langchain"]), default="native",
              help="native=カスタム実装, langchain=LangChain/LangGraph実装")
def chat(mode: str, viz: bool, viz_view: str, engine: str) -> None:
    """Interactive Q&A session with the GraphRAG agent."""
    from src.engines.factory import create_query_engine
    from src.visualization.graph_viz import visualize_retrieval

    config = load_config()
    query_engine = create_query_engine(config, engine=engine)

    console.print(
        Panel(
            f"[bold]Building Energy GraphRAG[/bold] (engine={engine})\n"
            "建物エネルギー効率に関する質問をどうぞ。\n"
            "終了するには 'quit' または 'exit' と入力してください。\n"
            + (f"[dim]Neo4j Browser可視化: ON (view={viz_view})[/dim]" if viz else ""),
            border_style="blue",
        )
    )

    try:
        while True:
            try:
                user_input = console.input("[bold cyan]質問>[/bold cyan] ").strip()
            except EOFError:
                break

            if not user_input or user_input.lower() in ("quit", "exit", "q"):
                break

            with console.status("[bold green]検索・推論中...[/bold green]"):
                result = query_engine.query(user_input)

            console.print()
            console.print(Markdown(result.answer))
            console.print()

            # Visualize in Neo4j Browser (no DB writes)
            if viz and (result.vector_hits or result.graph_relations):
                visualize_retrieval(
                    vector_hits=result.vector_hits,
                    graph_relations=result.graph_relations,
                    query=user_input,
                    auto_open=True,
                    view=viz_view,
                )
                console.print(
                    f"  [dim]Neo4j Browser で可視化 (view={viz_view})[/dim]"
                )

    except KeyboardInterrupt:
        pass
    finally:
        query_engine.close()
        console.print("\n[dim]セッション終了[/dim]")


@main.command()
@click.argument("question")
@click.option("--mode", type=click.Choice(["rag", "fc"]), default="rag")
@click.option("--viz/--no-viz", default=True, help="Visualize in Neo4j Browser")
@click.option(
    "--viz-view",
    type=click.Choice(["full", "causal", "seeds", "path"]),
    default="full",
)
@click.option("--engine", type=click.Choice(["native", "langchain"]), default="native",
              help="native=カスタム実装, langchain=LangChain/LangGraph実装")
def ask(question: str, mode: str, viz: bool, viz_view: str, engine: str) -> None:
    """Ask a single question (non-interactive)."""
    from src.engines.factory import create_query_engine
    from src.visualization.graph_viz import visualize_retrieval

    config = load_config()
    query_engine = create_query_engine(config, engine=engine)

    try:
        result = query_engine.query(question)
        console.print(Markdown(result.answer))

        if viz and (result.vector_hits or result.graph_relations):
            visualize_retrieval(
                vector_hits=result.vector_hits,
                graph_relations=result.graph_relations,
                query=question,
                auto_open=True,
                view=viz_view,
            )
            console.print(f"\n[dim]Neo4j Browser で可視化 (view={viz_view})[/dim]")
    finally:
        query_engine.close()


@main.command()
@click.option("--apply", "apply_style", is_flag=True, default=False,
              help="Open Neo4j Browser with style command")
def style(apply_style: bool) -> None:
    """Generate Neo4j Browser color style and show how to apply it."""
    import webbrowser
    from urllib.parse import quote
    from src.visualization.neo4j_style import save_grass_file, print_style_guide

    # Show color guide
    console.print(print_style_guide())

    # Save GRASS file
    grass_path = save_grass_file()
    abs_path = grass_path.resolve()
    console.print(f"\n[green]✓[/green] GRASSファイル保存: [bold]{abs_path}[/bold]\n")

    # Generate the :style command for Neo4j Browser
    console.print(
        Panel(
            "[bold]Neo4j Browser での適用手順:[/bold]\n\n"
            "1. Neo4j Browser ( http://localhost:7474 ) を開く\n"
            "2. コマンド入力欄に以下をコピペして Enter:\n\n"
            f"   [bold cyan]:style {abs_path}[/bold cyan]\n\n"
            "   または GRASSファイルをブラウザにドラッグ&ドロップ\n\n"
            "3. 確認: 何かノードを表示してみる:\n"
            "   [cyan]MATCH (n) RETURN n LIMIT 30[/cyan]",
            border_style="blue",
            title="適用方法",
        )
    )

    if apply_style:
        # Open browser with :style command pre-loaded
        style_cmd = f":style {abs_path}"
        url = f"http://localhost:7474/browser/?cmd=edit&arg={quote(style_cmd)}"
        webbrowser.open(url)
        console.print("[dim]Neo4j Browser を開きました[/dim]")


if __name__ == "__main__":
    main()
