"""Local SLM runtime: a quantized GGUF model run in-process by llama.cpp.

No server and no socket are involved. Output can be constrained with a GBNF
grammar (SQL generation) or a JSON schema (routing).
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .runtime import inference_threads, physical_cores, shared

_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.S)


@dataclass
class Completion:
    text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    ttft_s: float = 0.0  # time to first token (prompt evaluation)
    tokens_per_s: float = 0.0  # generation speed after the first token


class _ThinkFilter:
    """Drops <think>...</think> blocks from a token stream (reasoning models)."""

    def __init__(self) -> None:
        self.buffer = ""
        self.inside = False

    def feed(self, piece: str) -> str:
        self.buffer += piece
        out = ""
        while True:
            if self.inside:
                end = self.buffer.find("</think>")
                if end < 0:
                    self.buffer = self.buffer[-8:]
                    return out
                self.buffer = self.buffer[end + 8:]
                self.inside = False
                continue
            start = self.buffer.find("<think>")
            if start >= 0:
                out += self.buffer[:start]
                self.buffer = self.buffer[start + 7:]
                self.inside = True
                continue
            keep = 0
            for n in range(min(6, len(self.buffer)), 0, -1):
                if "<think>".startswith(self.buffer[-n:]):
                    keep = n
                    break
            cut = len(self.buffer) - keep
            out += self.buffer[:cut]
            self.buffer = self.buffer[cut:]
            return out

    def flush(self) -> str:
        rest, self.buffer = ("" if self.inside else self.buffer), ""
        return rest


KV_CACHE_TYPES = ("f16", "q8_0", "q4_0")


class LlamaCppLLM:
    def __init__(self, model_path: Path, n_ctx: int = 8192, n_threads: int = 0, n_gpu_layers: int = 0,
                 n_batch: int = 256, no_think: bool = False, flash_attn: bool = True,
                 kv_cache_type: str = "q8_0") -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Language model not found: {model_path}")
        if kv_cache_type not in KV_CACHE_TYPES:
            raise ValueError(f"llm.kv_cache_type must be one of {KV_CACHE_TYPES}, not {kv_cache_type!r}")
        import llama_cpp
        from llama_cpp import Llama

        self.threads = inference_threads(n_threads)
        base = dict(model_path=str(model_path), n_ctx=n_ctx, n_threads=self.threads, n_threads_batch=self.threads,
                    n_gpu_layers=n_gpu_layers, n_batch=n_batch, use_mmap=True, seed=0, verbose=False)
        ggml_type = {"q8_0": llama_cpp.GGML_TYPE_Q8_0, "q4_0": llama_cpp.GGML_TYPE_Q4_0}.get(kv_cache_type)
        # llama.cpp only accepts a quantized KV cache together with flash attention.
        attempts = []
        if ggml_type is not None:
            attempts.append((True, kv_cache_type, dict(flash_attn=True, type_k=ggml_type, type_v=ggml_type)))
        if flash_attn:
            attempts.append((True, "f16", dict(flash_attn=True)))
        attempts.append((False, "f16", {}))
        self.fallback_reason = ""
        for index, (flash, kv, extra) in enumerate(attempts):
            try:
                self._model = Llama(**base, **extra)
                self.flash_attn, self.kv_cache_type = flash, kv
                break
            except Exception as exc:  # this build or backend rejects the combination: try the next one
                if index == len(attempts) - 1:
                    raise
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
        self.name = Path(model_path).name
        self.n_ctx = n_ctx
        self.no_think = no_think
        self.last = Completion()
        self._lock = threading.Lock()

    def runtime_info(self) -> dict:
        return {"threads": self.threads, "physical_cores": physical_cores(), "n_ctx": self.n_ctx,
                "flash_attn": self.flash_attn, "kv_cache_type": self.kv_cache_type}

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenize(text.encode("utf-8"), add_bos=False))

    def _prepare(self, messages: list[dict]) -> list[dict]:
        if not self.no_think:
            return messages
        messages = [dict(m) for m in messages]
        for message in reversed(messages):
            if message["role"] == "user":
                message["content"] += " /no_think"
                break
        return messages

    def complete(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.0,
                 grammar: str | None = None, json_schema: dict | None = None,
                 stop: list[str] | None = None) -> Completion:
        kwargs: dict = {}
        if grammar:
            from llama_cpp import LlamaGrammar

            kwargs["grammar"] = LlamaGrammar.from_string(grammar, verbose=False)
        if json_schema:
            kwargs["response_format"] = {"type": "json_object", "schema": json_schema}
        with self._lock:
            start = time.perf_counter()
            response = self._model.create_chat_completion(
                messages=self._prepare(messages), max_tokens=max_tokens, temperature=temperature,
                stop=stop or [], **kwargs)
            seconds = time.perf_counter() - start
        usage = response.get("usage", {})
        text = _THINK_RE.sub("", response["choices"][0]["message"]["content"] or "").strip()
        tokens = int(usage.get("completion_tokens", 0))
        self.last = Completion(text, int(usage.get("prompt_tokens", 0)), tokens, seconds, 0.0,
                               tokens / seconds if seconds else 0.0)
        return self.last

    def stream(self, messages: list[dict], max_tokens: int = 400, temperature: float = 0.1) -> Iterator[str]:
        """Yield text pieces. Timing and token counts are left in self.last.

        Closing the generator early (the user pressed Stop) ends the inference
        and still leaves the partial result in self.last.
        """
        think = _ThinkFilter()
        pieces: list[str] = []
        tokens = 0
        first_at = None
        with self._lock:
            start = time.perf_counter()
            events = self._model.create_chat_completion(
                messages=self._prepare(messages), max_tokens=max_tokens, temperature=temperature, stream=True)
            try:
                for event in events:
                    delta = event["choices"][0]["delta"].get("content")
                    if not delta:
                        continue
                    if first_at is None:
                        first_at = time.perf_counter()
                    tokens += 1
                    visible = think.feed(delta)
                    if visible:
                        pieces.append(visible)
                        yield visible
                rest = think.flush()
                if rest:
                    pieces.append(rest)
                    yield rest
            finally:
                events.close()
                end = time.perf_counter()
                total_tokens = int(self._model.n_tokens)
                ttft = (first_at - start) if first_at else end - start
                generation = end - first_at if first_at else 0.0
                self.last = Completion("".join(pieces).strip(), max(total_tokens - tokens, 0), tokens, end - start,
                                       ttft, (tokens - 1) / generation if generation > 0 and tokens > 1 else 0.0)


def build_llm(cfg):
    """Return the process-wide LlamaCppLLM for this configuration, or None when the backend is 'none'.

    The model is loaded on the first call and reused afterwards (see runtime.shared).
    """
    llm = cfg.llm
    if llm.backend == "none":
        return None
    if llm.backend != "llama_cpp":
        raise ValueError(f"Unknown LLM backend: {llm.backend}")
    path = cfg.model_path(llm.model)
    key = ("llm", str(path), llm.n_ctx, llm.n_threads, llm.n_gpu_layers, llm.n_batch, llm.no_think, llm.flash_attn,
           llm.kv_cache_type)
    return shared(key, lambda: LlamaCppLLM(
        path, n_ctx=llm.n_ctx, n_threads=llm.n_threads, n_gpu_layers=llm.n_gpu_layers, n_batch=llm.n_batch,
        no_think=llm.no_think, flash_attn=llm.flash_attn, kv_cache_type=llm.kv_cache_type))
