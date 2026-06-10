"""CLI for localens: wraps the REST API and provides direct commands."""

from __future__ import annotations

import json
import sys
import time

import click
from rich.console import Console
from rich.table import Table

console = Console()


def _api_url(ctx: click.Context) -> str:
    host = ctx.obj.get("host") or "127.0.0.1"
    port = ctx.obj.get("port") or 8077
    return f"http://{host}:{port}"


def _headers(ctx: click.Context) -> dict:
    token = ctx.obj.get("token", "")
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _get(ctx: click.Context, path: str) -> dict:
    import httpx
    r = httpx.get(f"{_api_url(ctx)}{path}", headers=_headers(ctx), timeout=30)
    r.raise_for_status()
    return r.json()


def _post(ctx: click.Context, path: str, body: dict | None = None) -> dict:
    import httpx
    r = httpx.post(f"{_api_url(ctx)}{path}", json=body or {}, headers=_headers(ctx), timeout=300)
    r.raise_for_status()
    return r.json()


def _delete(ctx: click.Context, path: str, body: dict | None = None) -> dict:
    import httpx
    r = httpx.request("DELETE", f"{_api_url(ctx)}{path}", json=body or {}, headers=_headers(ctx), timeout=30)
    r.raise_for_status()
    return r.json()


@click.group()
@click.option("--host", default=None, help="API host")
@click.option("--port", default=None, type=int, help="API port")
@click.option("--token", default="", help="API bearer token")
@click.option("--config", default=None, type=click.Path(), help="Config file path")
@click.pass_context
def cli(ctx, host, port, token, config):
    """Localens: airgapped multimodal local file search."""
    ctx.ensure_object(dict)
    ctx.obj["host"] = host
    ctx.obj["port"] = port
    ctx.obj["token"] = token
    ctx.obj["config_path"] = config


@cli.command()
@click.argument("paths", nargs=-1)
@click.option("--full", is_flag=True, help="Force full re-index")
@click.option("--min-files", default=0, type=int, help="Require at least this many eligible files")
@click.option("--max-files", default=0, type=int, help="Index at most this many eligible files")
@click.option("--confirm-large", is_flag=True, help="Allow unbounded large indexing jobs")
@click.pass_context
def index(ctx, paths, full, min_files, max_files, confirm_large):
    """Start indexing files."""
    body = {
        "full": full,
        "min_files": min_files,
        "max_files": max_files,
        "confirm_large": confirm_large,
    }
    if paths:
        body["paths"] = list(paths)
    try:
        result = _post(ctx, "/index", body)
        job_id = result["job_id"]
        console.print(f"[green]Indexing started.[/green] Job ID: {job_id}")

        while True:
            time.sleep(1)
            status = _get(ctx, f"/index/{job_id}")
            state = status["state"]
            phase = status.get("phase", "")
            processed = status.get("processed", 0)
            total = status.get("total", 0)
            scanned = status.get("scanned", 0)
            failed = status.get("failed", 0)
            console.print(
                f"  [{state}:{phase}] {processed}/{total} processed, "
                f"{scanned} scanned, {failed} failed",
                end="\r",
            )
            if state in ("done", "error", "cancelled"):
                console.print()
                break
        if state == "done":
            console.print("[green]Indexing complete.[/green]")
        elif state == "cancelled":
            console.print("[yellow]Indexing cancelled.[/yellow]")
        else:
            console.print("[red]Indexing failed.[/red]")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.argument("paths", nargs=-1)
@click.option("--min-files", default=0, type=int, help="Require at least this many eligible files")
@click.option("--max-files", default=0, type=int, help="Select at most this many eligible files")
@click.pass_context
def scan(ctx, paths, min_files, max_files):
    """Scan paths and report eligible files without indexing."""
    body = {
        "min_files": min_files,
        "max_files": max_files,
    }
    if paths:
        body["paths"] = list(paths)
    try:
        result = _post(ctx, "/index/scan", body)
        console.print("\n[bold]Localens Scan[/bold]")
        console.print(f"  Eligible: {result['eligible_files']}")
        console.print(f"  Selected: {result['selected_files']}")
        if result.get("truncated"):
            console.print("  [yellow]Truncated: scan stopped after reaching the max-files cap[/yellow]")
        console.print(f"  Size:     {result['selected_size_bytes'] / (1024 * 1024):.2f} MB selected")
        console.print("  By modality:")
        for mod, count in result.get("selected_by_modality", {}).items():
            console.print(f"    {mod}: {count}")
        preview = result.get("path_preview", [])
        if preview:
            console.print("  Preview:")
            for path in preview[:10]:
                console.print(f"    {path}")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command(name="cancel-index")
@click.argument("job_id")
@click.pass_context
def cancel_index(ctx, job_id):
    """Request cancellation of a running index job."""
    try:
        result = _post(ctx, f"/index/{job_id}/cancel")
        console.print(
            f"[yellow]Cancel requested.[/yellow] "
            f"Job {result['job_id']} state={result['state']} "
            f"cancel_requested={result['cancel_requested']}"
        )
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.argument("query")
@click.option("--modalities", "-m", default="text,image,audio,video,pdf", help="Comma-separated modalities")
@click.option("--top-k", "-k", default=20, type=int, help="Number of results")
@click.option("--dir", "-d", default=None, help="Restrict to directory prefix")
@click.option("--json-out", "--json", "json_output", is_flag=True, help="Output as JSON")
@click.option("--group", is_flag=True, help="Group results by file")
@click.pass_context
def search(ctx, query, modalities, top_k, dir, json_output, group):
    """Search the index with a text query."""
    body = {
        "query": query,
        "modalities": [m.strip() for m in modalities.split(",")],
        "top_k": top_k,
        "dir": dir,
        "group_by_file": group,
    }
    try:
        result = _post(ctx, "/search", body)
        if json_output:
            click.echo(json.dumps(result, indent=2))
            return

        hits = result.get("hits", [])
        took = result.get("took_ms", 0)
        console.print(f"\n[bold]Found {len(hits)} results[/bold] ({took:.0f}ms)\n")

        table = Table(show_header=True, header_style="bold")
        table.add_column("#", width=4)
        table.add_column("Score", width=6)
        table.add_column("Type", width=6)
        table.add_column("Path")
        table.add_column("Preview", max_width=60)

        for i, hit in enumerate(hits, 1):
            score = f"{hit.get('score', 0):.3f}"
            mod = hit.get("modality", "?")
            path = hit.get("path", hit.get("parent_path", ""))
            preview = hit.get("preview", "")[:60]
            table.add_row(str(i), score, mod, path, preview)

        console.print(table)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command(name="search-file")
@click.argument("path")
@click.option("--modalities", "-m", default="text,image,audio,video,pdf")
@click.option("--top-k", "-k", default=20, type=int)
@click.option("--json-out", "--json", "json_output", is_flag=True)
@click.pass_context
def search_file(ctx, path, modalities, top_k, json_output):
    """Search by a file (image, audio, video)."""
    body = {
        "query_file": path,
        "modalities": [m.strip() for m in modalities.split(",")],
        "top_k": top_k,
    }
    try:
        result = _post(ctx, "/search", body)
        if json_output:
            click.echo(json.dumps(result, indent=2))
            return
        hits = result.get("hits", [])
        console.print(f"\n[bold]Found {len(hits)} results[/bold]\n")
        for i, hit in enumerate(hits, 1):
            console.print(f"  {i}. [{hit.get('score', 0):.3f}] {hit.get('modality')}: {hit.get('path')}")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.pass_context
def status(ctx):
    """Show index stats and health."""
    try:
        health = _get(ctx, "/health")
        stats = _get(ctx, "/stats")

        console.print("\n[bold]Localens Status[/bold]")
        console.print(f"  Status:   {health['status']}")
        console.print(f"  Model:    {health['model_id']}")
        console.print(f"  Dim:      {health['dim']}")
        console.print(f"  Docs:     {health['doc_count']}")
        console.print(f"  Indexing: {health['indexing']}")
        console.print()
        console.print("[bold]By modality:[/bold]")
        for mod, count in stats.get("by_modality", {}).items():
            console.print(f"  {mod}: {count}")
        console.print(f"  Failures: {stats.get('failure_count', 0)}")
        size_mb = stats.get("index_size_bytes", 0) / (1024 * 1024)
        console.print(f"  Index size: {size_mb:.1f} MB")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.option("--config", "config_path", default=None, type=click.Path(), help="Config file")
@click.pass_context
def serve(ctx, config_path):
    """Start the API server and web UI."""
    from localens.config import load_config
    from localens.server import run_server

    path = config_path or ctx.obj.get("config_path")
    config = load_config(path)
    if ctx.obj.get("host") is not None:
        config.server.host = ctx.obj["host"]
    if ctx.obj.get("port") is not None:
        config.server.port = ctx.obj["port"]
    if ctx.obj.get("token"):
        config.server.token = ctx.obj["token"]
    run_server(config)


@cli.command()
@click.option("--config", "config_path", default=None, type=click.Path(), help="Config file")
@click.pass_context
def watch(ctx, config_path):
    """Start the file watcher (foreground)."""
    from localens.config import load_config
    from localens.embedding import EmbeddingService
    from localens.indexer import IndexingEngine
    from localens.store import create_store
    from localens.watcher import FileWatcher

    path = config_path or ctx.obj.get("config_path")
    config = load_config(path)

    embedding = EmbeddingService(config)
    embedding.load()
    store = create_store(config)
    indexer = IndexingEngine(config, embedding, store)

    watcher = FileWatcher(config, indexer)
    watcher.start()

    console.print("[green]Watching for file changes. Press Ctrl+C to stop.[/green]")
    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        watcher.stop()
        console.print("\n[yellow]Watcher stopped.[/yellow]")


@cli.command()
@click.option("--config", "config_path", default=None, type=click.Path(), help="Config file")
@click.pass_context
def mcp(ctx, config_path):
    """Start the MCP server on stdio."""
    from localens.mcp_server import run_mcp_stdio

    path = config_path or ctx.obj.get("config_path")
    run_mcp_stdio(path)


if __name__ == "__main__":
    cli()
