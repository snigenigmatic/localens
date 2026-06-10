# Agent And MCP Setup

Localens exposes a local stdio MCP server so agents can search the same index
that the CLI and HTTP API use. The MCP process is meant to be spawned by an MCP
client such as Claude Desktop, Hermes, OpenClaw, Claude Code, or another stdio
client.

## Preflight

Install Localens and create a config first:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e "."
cp config.default.toml localens.toml
```

Download the embedding model once before wiring an agent to it:

```bash
LOCALENS_OFFLINE=false .venv/bin/localens serve --config localens.toml
```

Stop the server after the model has downloaded. Future `localens mcp` starts are
offline by default.

Use absolute paths in MCP client configs. Many clients spawn servers from their
own working directory, so relative paths can make startup failures look random.

For a source checkout, the most predictable command is:

```bash
/home/you/localens/.venv/bin/localens mcp --config /home/you/localens/localens.toml
```

Replace `/home/you/localens` with the real checkout path.

## Default Tool Surface

With the default config, Localens exposes read-oriented tools only:

- `search_files` searches indexed files by text query.
- `search_by_file` searches by a file already on disk.
- `get_index_stats` reports index health, model id, dimensions, document count,
  failure count, and last index time.
- `list_benchmark_reports` returns compact summaries of recent benchmark JSON
  reports from `mcp.benchmark_dir`.

Indexing tools are hidden unless you explicitly set:

```toml
[mcp]
allow_index = true
benchmark_dir = "benchmarks"
```

When enabled, agents also get `scan_index`, `reindex`, `get_index_job`, and
`cancel_index`. Use `scan_index` first and keep `min_files` and `max_files`
bounded. Do not let an agent start a full-filesystem index from MCP until a
staged scan has proven the file count and memory profile.

## Generic Stdio Config

Use this shape for clients that accept `mcpServers` JSON:

```json
{
  "mcpServers": {
    "localens": {
      "command": "/home/you/localens/.venv/bin/localens",
      "args": [
        "mcp",
        "--config",
        "/home/you/localens/localens.toml"
      ],
      "env": {
        "LOCALENS_BENCHMARK_DIR": "/home/you/localens/benchmarks"
      }
    }
  }
}
```

The `env` block is optional. It is useful when the client starts Localens from a
different directory and you want benchmark report discovery to use a stable
absolute path.

## Claude Desktop

Add Localens under the `mcpServers` object in Claude Desktop's MCP config:

```json
{
  "mcpServers": {
    "localens": {
      "command": "/home/you/localens/.venv/bin/localens",
      "args": [
        "mcp",
        "--config",
        "/home/you/localens/localens.toml"
      ],
      "env": {
        "LOCALENS_BENCHMARK_DIR": "/home/you/localens/benchmarks"
      }
    }
  }
}
```

If Claude Desktop runs on Windows and Localens lives inside WSL, use `wsl.exe`
as the spawned command:

```json
{
  "mcpServers": {
    "localens": {
      "command": "wsl.exe",
      "args": [
        "--",
        "/home/you/localens/.venv/bin/localens",
        "mcp",
        "--config",
        "/home/you/localens/localens.toml"
      ]
    }
  }
}
```

After changing the config, fully quit and reopen Claude Desktop. Closing only
the chat window may not restart MCP servers.

## Claude Code

For a project-scoped setup, create `.mcp.json` at the project root:

```json
{
  "mcpServers": {
    "localens": {
      "command": "/home/you/localens/.venv/bin/localens",
      "args": [
        "mcp",
        "--config",
        "/home/you/localens/localens.toml"
      ],
      "env": {
        "LOCALENS_BENCHMARK_DIR": "/home/you/localens/benchmarks"
      }
    }
  }
}
```

Keep `.mcp.json` out of commits if it contains machine-specific absolute paths.

## Hermes

Hermes uses `mcp_servers` in `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  localens:
    command: "/home/you/localens/.venv/bin/localens"
    args:
      - "mcp"
      - "--config"
      - "/home/you/localens/localens.toml"
    tools:
      include:
        - search_files
        - search_by_file
        - get_index_stats
        - list_benchmark_reports
```

Start or reload Hermes after changing the config. Keep the whitelist small at
first; add indexing tools only after setting `mcp.allow_index = true` and
proving bounded indexing with the CLI or benchmark scripts.

## OpenClaw

Register Localens as an OpenClaw-managed MCP server:

```bash
openclaw mcp add localens \
  --command /home/you/localens/.venv/bin/localens \
  --arg mcp \
  --arg --config \
  --arg /home/you/localens/localens.toml \
  --include 'search_files,search_by_file,get_index_stats,list_benchmark_reports'
```

Then prove the server starts and lists tools:

```bash
openclaw mcp doctor localens --probe
```

If you manage OpenClaw config directly, the equivalent server definition is:

```json
{
  "mcp": {
    "servers": {
      "localens": {
        "command": "/home/you/localens/.venv/bin/localens",
        "args": [
          "mcp",
          "--config",
          "/home/you/localens/localens.toml"
        ],
        "toolFilter": {
          "include": [
            "search_files",
            "search_by_file",
            "get_index_stats",
            "list_benchmark_reports"
          ]
        }
      }
    }
  }
}
```

## Safe Indexing From Agents

Prefer this progression:

```json
{
  "paths": ["/home/you/documents"],
  "min_files": 100,
  "max_files": 500
}
```

1. Ask the agent to call `scan_index` with `min_files` and `max_files`.
2. Check `eligible_files`, `selected_files`, `eligible_size_bytes`, and the
   modality counts.
3. Only then call `reindex` with the same bounds.
4. Poll with `get_index_job`.
5. Use `cancel_index` if memory, GPU, or wall time looks wrong.

Keep full-filesystem indexing as a manual operator workflow until the staged
scan and benchmark reports show that the machine can handle the load.

## Troubleshooting

- **Agent does not show Localens tools**: fully restart the MCP client and check
  that `command` and all path arguments are absolute.
- **Server exits during startup**: run the same command in a terminal. If the
  model is not cached yet, start once with `LOCALENS_OFFLINE=false`.
- **CUDA warning or old driver**: set `model.device = "cpu"` in `localens.toml`
  for predictable startup, or install a PyTorch build that matches the host
  driver.
- **WSL path confusion**: if the client runs on Windows and Localens runs in
  WSL, spawn through `wsl.exe` and keep Linux paths inside the `wsl.exe`
  argument list.
- **Tool calls return empty results**: run `localens status --config
  localens.toml` and confirm the index has documents and the same config path
  is used by the MCP server.
- **Indexing tools missing**: set `mcp.allow_index = true`, restart the MCP
  client, and keep tool filters in Hermes/OpenClaw in sync.
- **Tool output is too large**: lower `top_k`; Localens caps MCP search results
  and previews, but smaller requests are easier for agents to reason over.

## Validation Commands

Run the server command directly before handing it to an agent:

```bash
/home/you/localens/.venv/bin/localens mcp --config /home/you/localens/localens.toml
```

Validate with the MCP Inspector CLI when Node.js/npm are available in the same
environment:

```bash
uv run python scripts/validate_mcp_inspector.py
```

If WSL resolves `npx` to a Windows shim that cannot find `node`, create a
temporary Linux-side Node runtime and prepend it to `PATH`:

```bash
uv tool run nodeenv /tmp/localens-nodeenv
PATH=/tmp/localens-nodeenv/bin:$PATH \
  uv run python scripts/validate_mcp_inspector.py --npx npx
```

The default target is a lightweight Localens MCP fixture for fast protocol
checks. To validate the real installed Localens command:

```bash
PATH=/tmp/localens-nodeenv/bin:$PATH \
uv run python scripts/validate_mcp_inspector.py \
  --npx npx \
  --server-command /home/you/localens/.venv/bin/localens \
  --server-env LOCALENS_BENCHMARK_DIR=/home/you/localens/benchmarks \
  --expect-search-text /home/you \
  --output benchmarks/mcp-inspector-localens.json \
  --server-args mcp --config /home/you/localens/localens.toml
```

For development, the repository includes MCP contract tests:

```bash
uv run pytest tests/test_mcp_server.py -q
```
