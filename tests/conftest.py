"""Shared fixtures. The suite needs no model files: it uses the hashing embedder
and either no language model or a scripted fake."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edgedoc.config import Config  # noqa: E402
from edgedoc.llm import Completion  # noqa: E402
from edgedoc.rag import RagPipeline  # noqa: E402
from evaluation.sample_corpus import build_corpus  # noqa: E402


def make_cfg(home: Path) -> Config:
    cfg = Config()
    cfg.paths.home = str(home)
    cfg.embeddings.backend = "hashing"
    cfg.llm.backend = "none"
    return cfg


class FakeLLM:
    """Scripted stand-in for the SLM: returns queued SQL, then a fixed answer."""

    name = "fake-llm"
    n_ctx = 4096

    def __init__(self, sql: list[str] | None = None, answer: str = "Respuesta de prueba [S1].") -> None:
        self.sql = list(sql or [])
        self.answer = answer
        self.calls: list[dict] = []
        self.last = Completion()
        self.last_messages: list[dict] = []

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    def complete(self, messages, max_tokens=256, temperature=0.0, grammar=None, json_schema=None, stop=None):
        self.calls.append({"messages": messages, "grammar": grammar, "json_schema": json_schema})
        if json_schema:
            return Completion(text='{"route": "table"}')
        return Completion(text=self.sql.pop(0) if self.sql else "SELECT 1")

    def stream(self, messages, max_tokens=400, temperature=0.1):
        self.last_messages = messages
        self.last = Completion(text=self.answer, prompt_tokens=100, completion_tokens=5, ttft_s=0.01,
                               tokens_per_s=50.0)
        for word in self.answer.split(" "):
            yield word + " "


@pytest.fixture(scope="session")
def corpus(tmp_path_factory) -> list[Path]:
    return build_corpus(tmp_path_factory.mktemp("corpus"))


@pytest.fixture(scope="session")
def indexed(tmp_path_factory, corpus) -> RagPipeline:
    """A pipeline with the sample corpus ingested (no language model)."""
    pipeline = RagPipeline(make_cfg(tmp_path_factory.mktemp("home")))
    reports = pipeline.ingest(corpus)
    assert [r.status for r in reports] == ["ok", "ok", "ok"], [r.error for r in reports]
    return pipeline


@pytest.fixture()
def with_llm(indexed):
    """Factory: the indexed corpus plus a scripted language model."""
    def build(sql: list[str] | None = None, answer: str = "Respuesta de prueba [S1].") -> tuple[RagPipeline, FakeLLM]:
        fake = FakeLLM(sql, answer)
        return RagPipeline(indexed.cfg, store=indexed.store, embedder=indexed.embedder, llm=fake), fake
    return build
