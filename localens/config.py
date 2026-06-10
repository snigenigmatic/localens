"""Configuration loading and validation."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

import tomllib
from pydantic import BaseModel, field_validator, model_validator


_DEFAULTS_PATH = Path(__file__).resolve().parent.parent / "config.default.toml"
_USER_CONFIG_LOCATIONS = [
    Path("localens.toml"),
    Path.home() / ".config" / "localens" / "config.toml",
]

SUPPORTED_EXTENSIONS: dict[str, list[str]] = {
    "image": [".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".svg"],
    "video": [".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"],
    "audio": [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"],
    "pdf": [".pdf"],
    "text": [
        ".txt", ".md", ".markdown", ".rst", ".csv", ".json", ".log",
        ".html", ".xml", ".py", ".js", ".ts", ".jsx", ".tsx", ".rs",
        ".go", ".java", ".c", ".cpp", ".h", ".hpp", ".rb", ".sh",
        ".bash", ".zsh", ".yaml", ".yml", ".toml", ".ini", ".cfg",
        ".sql", ".r", ".lua", ".pl", ".swift", ".kt", ".scala",
        ".cs", ".php", ".dart", ".zig", ".nim", ".ex", ".exs",
        ".hs", ".ml", ".clj", ".erl", ".elm", ".v", ".sv",
    ],
}

ALL_EXTENSIONS: set[str] = set()
for exts in SUPPORTED_EXTENSIONS.values():
    ALL_EXTENSIONS.update(exts)

EXTENSION_TO_MODALITY: dict[str, str] = {}
for mod, exts in SUPPORTED_EXTENSIONS.items():
    for ext in exts:
        EXTENSION_TO_MODALITY[ext] = mod

VALID_TRUNCATE_DIMS = {1024, 768, 512, 256, 128, 64, 32}


class IndexConfig(BaseModel):
    directories: list[str] = []
    include_globs: list[str] = []
    exclude_globs: list[str] = [
        "**/node_modules/**", "**/.git/**", "**/.*/**",
        "**/__pycache__/**", "**/.venv/**",
    ]
    max_file_mb: int = 200
    modalities: list[str] = ["text", "image", "audio", "video", "pdf"]
    text_chunk_tokens: int = 512
    text_chunk_overlap: int = 64
    preprocess_workers: int = 1
    queue_size: int = 32
    embed_batch_size: int = 32
    upsert_batch_size: int = 128

    @field_validator("modalities", mode="before")
    @classmethod
    def validate_modalities(cls, v: list[str]) -> list[str]:
        valid = {"text", "image", "audio", "video", "pdf"}
        for m in v:
            if m not in valid:
                raise ValueError(f"Unknown modality: {m!r}. Valid: {sorted(valid)}")
        return v

    @field_validator("preprocess_workers", "queue_size", "embed_batch_size", "upsert_batch_size")
    @classmethod
    def validate_positive_ints(cls, v: int) -> int:
        if v < 1:
            raise ValueError("index concurrency and batch settings must be >= 1")
        return v


class ModelConfig(BaseModel):
    id: str = "jinaai/jina-embeddings-v5-omni-small"
    device: Literal["cuda", "cpu", "auto"] = "auto"
    modality_load: Literal["omni", "vision", "audio", "text"] = "omni"
    truncate_dim: int = 1024
    batch_size_text: int = 32
    serving: Literal["local", "vllm"] = "local"

    @field_validator("truncate_dim")
    @classmethod
    def validate_truncate_dim(cls, v: int) -> int:
        if v not in VALID_TRUNCATE_DIMS:
            raise ValueError(f"truncate_dim must be one of {sorted(VALID_TRUNCATE_DIMS)}, got {v}")
        return v


class StoreConfig(BaseModel):
    backend: Literal["lancedb", "sqlite-vec"] = "lancedb"
    path: str = "~/.local/share/localens/index"

    @property
    def resolved_path(self) -> Path:
        return Path(self.path).expanduser().resolve()


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8077
    token: str = ""


class WatchConfig(BaseModel):
    enabled: bool = False
    debounce_ms: int = 1500


class PdfConfig(BaseModel):
    extract_text: bool = True


class AudioConfig(BaseModel):
    window_seconds: int = 0


class VideoConfig(BaseModel):
    segment_seconds: int = 0


class McpConfig(BaseModel):
    allow_index: bool = False
    benchmark_dir: str = "benchmarks"


class AppConfig(BaseModel):
    offline: bool = True


class Config(BaseModel):
    index: IndexConfig = IndexConfig()
    model: ModelConfig = ModelConfig()
    store: StoreConfig = StoreConfig()
    server: ServerConfig = ServerConfig()
    watch: WatchConfig = WatchConfig()
    pdf: PdfConfig = PdfConfig()
    audio: AudioConfig = AudioConfig()
    video: VideoConfig = VideoConfig()
    mcp: McpConfig = McpConfig()
    app: AppConfig = AppConfig()

    @model_validator(mode="after")
    def security_checks(self) -> "Config":
        import ipaddress
        try:
            addr = ipaddress.ip_address(self.server.host)
            is_loopback = addr.is_loopback
        except ValueError:
            is_loopback = self.server.host in ("localhost",)

        if not is_loopback and not self.server.token:
            raise ValueError(
                "server.token is required when binding to a non-loopback address. "
                "Refusing to start an unauthenticated service on a network interface."
            )
        return self


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(path: str | Path | None = None) -> Config:
    """Load config by merging defaults -> user config -> env overrides."""
    with open(_DEFAULTS_PATH, "rb") as f:
        data = tomllib.load(f)

    if path is not None:
        p = Path(path)
        if not p.exists():
            print(f"Error: config file not found: {p}", file=sys.stderr)
            sys.exit(1)
        with open(p, "rb") as f:
            data = _deep_merge(data, tomllib.load(f))
    else:
        for loc in _USER_CONFIG_LOCATIONS:
            if loc.exists():
                with open(loc, "rb") as f:
                    data = _deep_merge(data, tomllib.load(f))
                break

    env_map = {
        "LOCALENS_DIRECTORIES": ("index", "directories"),
        "LOCALENS_MODEL_ID": ("model", "id"),
        "LOCALENS_DEVICE": ("model", "device"),
        "LOCALENS_TRUNCATE_DIM": ("model", "truncate_dim"),
        "LOCALENS_STORE_PATH": ("store", "path"),
        "LOCALENS_HOST": ("server", "host"),
        "LOCALENS_PORT": ("server", "port"),
        "LOCALENS_TOKEN": ("server", "token"),
        "LOCALENS_BENCHMARK_DIR": ("mcp", "benchmark_dir"),
        "LOCALENS_OFFLINE": ("app", "offline"),
    }
    for env_key, (section, key) in env_map.items():
        val = os.environ.get(env_key)
        if val is not None:
            if section not in data:
                data[section] = {}
            if env_key == "LOCALENS_DIRECTORIES":
                data[section][key] = [d.strip() for d in val.split(",")]
            elif env_key == "LOCALENS_PORT":
                data[section][key] = int(val)
            elif env_key == "LOCALENS_TRUNCATE_DIM":
                data[section][key] = int(val)
            elif env_key in ("LOCALENS_OFFLINE",):
                data[section][key] = val.lower() in ("1", "true", "yes")
            else:
                data[section][key] = val

    cfg = Config(**data)

    if cfg.app.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    return cfg
