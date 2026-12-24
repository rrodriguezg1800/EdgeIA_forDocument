"""Configuration: typed defaults, overridden by config.toml.

All runtime data (models, index, uploaded copies, results) lives under one
"home" directory. It defaults to ~/EdgeDocReview, deliberately outside the
project folder so that a project kept in a cloud-synced folder never uploads
the index of confidential documents.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIN_CONTEXT_CHUNKS = 5  # the SLM always receives at least this many retrieved chunks
PROMPT_OVERHEAD_TOKENS = 700  # system prompt, question, source headers and chat template
_CLOUD_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive", "icloud", "box sync", "megasync")


@dataclass
class PathsCfg:
    home: str = ""  # empty = EDGEDOC_HOME env var, else ~/EdgeDocReview


@dataclass
class LLMCfg:
    backend: str = "llama_cpp"  # "llama_cpp" | "none" (extractive mode, no SLM)
    model: str = "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
    n_ctx: int = 6144  # must hold retrieval.k_final chunks of ingest.chunk_tokens plus the answer
    n_threads: int = 0  # 0 = physical cores - 1; larger values are capped to that limit
    n_gpu_layers: int = 0  # 0 = CPU only, -1 = offload everything
    n_batch: int = 256
    max_tokens: int = 640
    temperature: float = 0.1
    no_think: bool = False  # append /no_think (Qwen3-style reasoning switch)
    flash_attn: bool = True  # flash attention; required by a quantized KV cache
    kv_cache_type: str = "q8_0"  # f16 | q8_0 | q4_0: precision of the attention (KV) cache


@dataclass
class EmbeddingsCfg:
    backend: str = "llama_cpp"  # "llama_cpp" | "hashing" (no model; tests and smoke runs)
    model: str = "granite-embedding-107m-multilingual-Q8_0.gguf"
    n_ctx: int = 512
    query_prefix: str = "auto"
    passage_prefix: str = "auto"
    batch_size: int = 16


@dataclass
class IngestCfg:
    pdf_backend: str = "pdfplumber"  # "pdfplumber" | "docling" (optional dependency)
    chunk_tokens: int = 600  # upper size of a text chunk, in tokens of the embedding model's tokenizer
    overlap_tokens: int = 100  # tokens repeated from the end of one chunk at the start of the next
    max_row_cards: int = 400  # rows per table that get their own embedded card
    ocr: bool = True  # only used when a PDF page has no text layer and Tesseract exists
    ocr_lang: str = "spa+eng"
    fuzzy_entities: bool = True


@dataclass
class RetrievalCfg:
    mode: str = "hybrid+entity"  # dense | bm25 | hybrid | hybrid+entity
    k_dense: int = 20
    k_bm25: int = 20
    k_final: int = 5  # chunks given to the SLM; values below MIN_CONTEXT_CHUNKS are raised to it
    k_expand: int = 2
    vector_backend: str = "auto"  # auto | sqlite-vec | numpy


@dataclass
class RouterCfg:
    use_llm: bool = True  # ask the SLM only when the keyword rules are not confident


@dataclass
class SqlCfg:
    enabled: bool = True
    max_tables: int = 3
    max_rows: int = 40
    retries: int = 1


@dataclass
class MetricsCfg:
    persist: bool = True
    sample_interval_ms: int = 50


@dataclass
class SecurityCfg:
    netguard: bool = True


@dataclass
class Config:
    paths: PathsCfg = field(default_factory=PathsCfg)
    llm: LLMCfg = field(default_factory=LLMCfg)
    embeddings: EmbeddingsCfg = field(default_factory=EmbeddingsCfg)
    ingest: IngestCfg = field(default_factory=IngestCfg)
    retrieval: RetrievalCfg = field(default_factory=RetrievalCfg)
    router: RouterCfg = field(default_factory=RouterCfg)
    sql: SqlCfg = field(default_factory=SqlCfg)
    metrics: MetricsCfg = field(default_factory=MetricsCfg)
    security: SecurityCfg = field(default_factory=SecurityCfg)
    source: str = ""

    @property
    def home(self) -> Path:
        if self.paths.home:
            return Path(self.paths.home).expanduser()
        env = os.environ.get("EDGEDOC_HOME")
        return Path(env).expanduser() if env else Path.home() / "EdgeDocReview"

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def db_path(self) -> Path:
        return self.home / "db" / "edgedoc.sqlite"

    @property
    def uploads_dir(self) -> Path:
        return self.home / "uploads"

    @property
    def results_dir(self) -> Path:
        return self.home / "results"

    def ensure_dirs(self) -> None:
        for d in (self.models_dir, self.db_path.parent, self.uploads_dir, self.results_dir):
            d.mkdir(parents=True, exist_ok=True)

    def model_path(self, name: str) -> Path:
        p = Path(name).expanduser()
        return p if p.is_absolute() else self.models_dir / name

    @property
    def context_chunks(self) -> int:
        """Number of retrieved chunks placed in the prompt (never fewer than MIN_CONTEXT_CHUNKS)."""
        return max(MIN_CONTEXT_CHUNKS, self.retrieval.k_final)

    @property
    def required_n_ctx(self) -> int:
        """Context window needed so that `context_chunks` full-size chunks and the answer always fit."""
        return self.context_chunks * (self.ingest.chunk_tokens + 40) + self.llm.max_tokens + PROMPT_OVERHEAD_TOKENS

    def problems(self) -> list[str]:
        """Settings that contradict each other. Empty when the configuration is consistent."""
        found = []
        if self.ingest.overlap_tokens * 2 >= self.ingest.chunk_tokens:
            found.append(f"ingest.overlap_tokens ({self.ingest.overlap_tokens}) debe ser menor que la mitad de "
                         f"ingest.chunk_tokens ({self.ingest.chunk_tokens}).")
        if self.llm.backend != "none" and self.llm.n_ctx < self.required_n_ctx:
            found.append(f"llm.n_ctx ({self.llm.n_ctx}) no alcanza para {self.context_chunks} fragmentos de "
                         f"{self.ingest.chunk_tokens} tokens más la respuesta: se necesitan {self.required_n_ctx}. "
                         "Los fragmentos se recortarán para caber.")
        if self.llm.kv_cache_type not in ("f16", "q8_0", "q4_0"):
            found.append(f"llm.kv_cache_type debe ser f16, q8_0 o q4_0 (valor actual: {self.llm.kv_cache_type}).")
        return found


def _apply(obj, data: dict, prefix: str = "") -> None:
    for key, value in data.items():
        if not hasattr(obj, key) or key == "source":
            raise ValueError(f"Unknown configuration key: {prefix}{key}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"Configuration section {prefix}{key} must be a table")
            _apply(current, value, f"{prefix}{key}.")
            continue
        if isinstance(current, bool) != isinstance(value, bool):
            raise ValueError(f"Configuration key {prefix}{key} expects {type(current).__name__}")
        if isinstance(current, float) and isinstance(value, int):
            value = float(value)
        if not isinstance(value, type(current)):
            raise ValueError(f"Configuration key {prefix}{key} expects {type(current).__name__}")
        setattr(obj, key, value)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    """Load config.toml (EDGEDOC_CONFIG env var, else the project root)."""
    cfg = Config()
    candidate = Path(path or os.environ.get("EDGEDOC_CONFIG") or PROJECT_ROOT / "config.toml")
    if candidate.is_file():
        with candidate.open("rb") as fh:
            _apply(cfg, tomllib.load(fh))
        cfg.source = str(candidate)
    if overrides:
        _apply(cfg, overrides)
    return cfg


def cloud_sync_warning(path: Path) -> str | None:
    """Return a warning if `path` sits inside a folder that a cloud client syncs."""
    resolved = str(Path(path).expanduser().resolve()).lower()
    roots = [os.environ.get(v, "") for v in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")]
    hit = any(r and resolved.startswith(r.lower()) for r in roots)
    hit = hit or any(marker in part for part in Path(resolved).parts for marker in _CLOUD_MARKERS)
    if hit:
        return (f"{path} is inside a cloud-synced folder: anything stored there is uploaded "
                "by the sync client, which breaks the air-gap guarantee.")
    return None
