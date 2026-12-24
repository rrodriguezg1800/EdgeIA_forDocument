"""Local embedding backends.

LlamaCppEmbedder runs a GGUF embedding model in-process through llama.cpp, the
same runtime as the SLM. HashingEmbedder needs no model at all: it is a
deterministic lexical baseline used by the test suite and for smoke runs.
"""
from __future__ import annotations

import math
import re
import threading
import unicodedata
import zlib
from pathlib import Path

import numpy as np

from .runtime import inference_threads, shared

_BGE_EN_QUERY = "Represent this sentence for searching relevant passages: "
_TOKEN_UNIT_RE = re.compile(r"\w+|[^\w\s]")


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def resolve_prefixes(model_name: str, query_prefix: str, passage_prefix: str) -> tuple[str, str]:
    """Each embedding family expects its own instruction prefixes (Granite and BGE-M3 use none)."""
    name = model_name.lower()
    auto_query, auto_passage = "", ""
    if "e5" in name:
        auto_query, auto_passage = "query: ", "passage: "
    elif "bge" in name and "m3" not in name and "-en" in name:
        auto_query = _BGE_EN_QUERY
    return (auto_query if query_prefix == "auto" else query_prefix,
            auto_passage if passage_prefix == "auto" else passage_prefix)


_PROBES = [
    ("¿Cuál es la penalidad por retraso en la entrega?",
     "El proveedor pagará una penalidad por cada día de retraso en la entrega.",
     "Los equipos portátiles deben tener cifrado de disco completo."),
    ("What is the penalty for late delivery?",
     "The supplier shall pay a penalty for each day of delay in delivery.",
     "Laptops must have full disk encryption enabled."),
]


def sanity_check(embedder, min_margin: float = 0.05) -> float:
    """Fail loudly if the model cannot tell a relevant passage from an unrelated one.

    A GGUF file converted with the wrong tokenizer loads without any error and
    still returns vectors, but they are nearly identical for every text. This
    check catches that case at load time. Returns the best margin found.
    """
    best = -1.0
    for query, related, unrelated in _PROBES:
        q = embedder.embed_query(query)
        passages = embedder.embed_passages([related, unrelated])
        best = max(best, float(q @ passages[0] - q @ passages[1]))
    if best < min_margin:
        raise RuntimeError(
            f"El modelo de embeddings {embedder.name} no distingue un pasaje relevante de uno irrelevante "
            f"(margen {best:.3f}). El archivo probablemente fue convertido con un tokenizador incorrecto; "
            "use uno de los modelos verificados de scripts/provision.py.")
    return best


def estimate_tokens(text: str) -> int:
    """Tokenizer-free estimate (about 1.35 tokens per word or symbol in Spanish and English prose)."""
    return max(1, round(len(_TOKEN_UNIT_RE.findall(text)) * 1.35))


class LlamaCppEmbedder:
    def __init__(self, model_path: Path, n_ctx: int = 512, n_threads: int = 0, batch_size: int = 16,
                 query_prefix: str = "auto", passage_prefix: str = "auto") -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Embedding model not found: {model_path}")
        from llama_cpp import Llama

        self.threads = inference_threads(n_threads)
        self._model = Llama(model_path=str(model_path), embedding=True, n_ctx=n_ctx, n_batch=n_ctx,
                            n_threads=self.threads, n_threads_batch=self.threads, n_gpu_layers=0, verbose=False)
        self.name = Path(model_path).name
        self.dim = int(self._model.n_embd())
        self.n_ctx = n_ctx
        self.batch_size = batch_size
        self.query_prefix, self.passage_prefix = resolve_prefixes(self.name, query_prefix, passage_prefix)
        self._lock = threading.Lock()
        self.margin = sanity_check(self)

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenize(text.encode("utf-8"), add_bos=False))

    def _embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        with self._lock:
            for start in range(0, len(texts), self.batch_size):
                out.extend(self._model.embed(texts[start:start + self.batch_size], truncate=True))
        return np.asarray(out, dtype=np.float32).reshape(len(texts), -1)

    def _windows(self, text: str) -> list[str]:
        """Split a passage that exceeds the model's window into overlapping parts.

        The first line (file name and section path) is repeated in every part so
        each one keeps its context.
        """
        limit = self.n_ctx - 12 - self.count_tokens(self.passage_prefix)
        total = self.count_tokens(text)
        if total <= limit:
            return [text]
        header, newline, body = text.partition("\n")
        if not newline or self.count_tokens(header) > limit // 3:
            header, body = "", text
        words = body.split()
        room = max(32, limit - (self.count_tokens(header) if header else 0))
        parts = math.ceil(total * 1.1 / room)
        size = math.ceil(len(words) / parts)
        overlap = size // 8
        windows = [" ".join(words[max(0, start - overlap): start + size]) for start in range(0, len(words), size)]
        return [f"{header}\n{window}" if header else window for window in windows]

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """One unit vector per passage. A passage longer than the model's window is
        embedded in parts and the part vectors are averaged, so its tail still counts."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        parts: list[str] = []
        owner: list[int] = []
        for index, text in enumerate(texts):
            for window in self._windows(text):
                parts.append(self.passage_prefix + window)
                owner.append(index)
        vectors = _normalize(self._embed(parts))
        pooled = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
        np.add.at(pooled, np.asarray(owner), vectors)
        return _normalize(pooled)

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._embed([self.query_prefix + text]))[0]


class HashingEmbedder:
    """Signed feature hashing over words and character trigrams. No model, no download."""

    def __init__(self, dim: int = 384) -> None:
        self.name = f"hashing-{dim}"
        self.dim = dim

    count_tokens = staticmethod(estimate_tokens)

    def _features(self, text: str):
        flat = unicodedata.normalize("NFKD", text.lower())
        flat = "".join(ch for ch in flat if not unicodedata.combining(ch))
        for word in re.findall(r"[a-z0-9]+", flat):
            yield "w:" + word, 1.0
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                yield "t:" + padded[i:i + 3], 0.3

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for feature, weight in self._features(text):
            h = zlib.crc32(feature.encode("utf-8"))
            vector[h % self.dim] += weight if (h >> 16) & 1 else -weight
        return vector

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.vstack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_passages([text])[0]


def build_embedder(cfg):
    """Return the process-wide embedder for this configuration. cfg is the full Config.

    The GGUF model is loaded on the first call and reused afterwards (see runtime.shared).
    """
    emb = cfg.embeddings
    if emb.backend == "hashing":
        return HashingEmbedder()
    if emb.backend == "llama_cpp":
        path = cfg.model_path(emb.model)
        key = ("embedder", str(path), emb.n_ctx, cfg.llm.n_threads, emb.batch_size, emb.query_prefix,
               emb.passage_prefix)
        return shared(key, lambda: LlamaCppEmbedder(
            path, n_ctx=emb.n_ctx, n_threads=cfg.llm.n_threads, batch_size=emb.batch_size,
            query_prefix=emb.query_prefix, passage_prefix=emb.passage_prefix))
    raise ValueError(f"Unknown embeddings backend: {emb.backend}")
