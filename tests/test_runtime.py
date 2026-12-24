"""Engine settings: CPU budget, KV-cache quantization, and one load per model."""
import threading
import uuid

import pytest

from conftest import make_cfg
from edgedoc import runtime
from edgedoc.rag import RagPipeline


@pytest.mark.parametrize("cores, requested, expected", [(6, 0, 5), (6, 3, 3), (6, 12, 5), (6, 6, 5), (2, 0, 1),
                                                        (1, 0, 1), (1, 4, 1)])
def test_threads_never_use_every_core(monkeypatch, cores, requested, expected):
    monkeypatch.setattr(runtime, "physical_cores", lambda: cores)
    assert runtime.inference_threads(requested) == expected


def test_shared_loads_once_even_with_concurrent_callers():
    key = ("test", uuid.uuid4().hex)
    calls = []

    def factory():
        calls.append(1)
        return object()

    results = []
    threads = [threading.Thread(target=lambda: results.append(runtime.shared(key, factory))) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1 and len({id(r) for r in results}) == 1
    assert runtime.load_counts[key] == 1 and key in runtime.loaded()


def test_failed_load_is_not_cached():
    key = ("test", uuid.uuid4().hex)
    with pytest.raises(RuntimeError):
        runtime.shared(key, lambda: (_ for _ in ()).throw(RuntimeError("no file")))
    assert runtime.shared(key, lambda: "loaded") == "loaded"


class _FakeLlama:
    """Stands in for llama_cpp.Llama and records how it was constructed."""

    created: list[dict] = []
    reject_quantized_kv = False

    def __init__(self, **kwargs):
        if self.reject_quantized_kv and "type_k" in kwargs:
            raise ValueError("Failed to create llama_context")
        type(self).created.append(kwargs)
        self.n_tokens = 0

    def tokenize(self, data, add_bos=False):
        return list(data.split())

    def n_embd(self):
        return 8

    def embed(self, texts, truncate=True):
        # the related probe passage shares words with its query; the unrelated one does not
        return [[1.0, 0.0] + [0.0] * 6 if "penal" in t.lower() or "penalty" in t.lower() else [0.0, 1.0] + [0.0] * 6
                for t in texts]


@pytest.fixture()
def fake_llama(monkeypatch, tmp_path):
    llama_cpp = pytest.importorskip("llama_cpp")
    _FakeLlama.created = []
    _FakeLlama.reject_quantized_kv = False
    monkeypatch.setattr(llama_cpp, "Llama", _FakeLlama)
    monkeypatch.setattr(runtime, "physical_cores", lambda: 6)
    cfg = make_cfg(tmp_path)
    cfg.llm.backend, cfg.embeddings.backend = "llama_cpp", "llama_cpp"
    cfg.llm.model = f"slm-{uuid.uuid4().hex}.gguf"
    cfg.embeddings.model = f"emb-{uuid.uuid4().hex}.gguf"
    cfg.ensure_dirs()
    for name in (cfg.llm.model, cfg.embeddings.model):
        cfg.model_path(name).write_bytes(b"GGUF")
    return llama_cpp, cfg


def test_slm_is_loaded_with_throttled_threads_flash_attention_and_quantized_kv(fake_llama):
    llama_cpp, cfg = fake_llama
    from edgedoc.llm import build_llm

    llm = build_llm(cfg)
    (kwargs,) = _FakeLlama.created
    assert kwargs["n_threads"] == 5 and kwargs["n_threads_batch"] == 5  # 6 physical cores - 1
    assert kwargs["flash_attn"] is True
    assert kwargs["type_k"] == llama_cpp.GGML_TYPE_Q8_0 and kwargs["type_v"] == llama_cpp.GGML_TYPE_Q8_0
    assert kwargs["n_ctx"] == cfg.llm.n_ctx == 6144
    assert llm.runtime_info() == {"threads": 5, "physical_cores": 6, "n_ctx": 6144, "flash_attn": True,
                                  "kv_cache_type": "q8_0"}


def test_q4_kv_cache_and_explicit_thread_count(fake_llama):
    llama_cpp, cfg = fake_llama
    from edgedoc.llm import build_llm

    cfg.llm.kv_cache_type, cfg.llm.n_threads = "q4_0", 64
    build_llm(cfg)
    (kwargs,) = _FakeLlama.created
    assert kwargs["type_k"] == llama_cpp.GGML_TYPE_Q4_0 and kwargs["n_threads"] == 5


def test_falls_back_when_the_build_rejects_a_quantized_kv_cache(fake_llama):
    _, cfg = fake_llama
    from edgedoc.llm import build_llm

    _FakeLlama.reject_quantized_kv = True
    llm = build_llm(cfg)
    assert llm.kv_cache_type == "f16" and llm.flash_attn is True and "llama_context" in llm.fallback_reason
    assert "type_k" not in _FakeLlama.created[0]


def test_models_are_loaded_once_and_shared_by_every_pipeline(fake_llama):
    _, cfg = fake_llama
    first = RagPipeline(cfg)
    second = RagPipeline(cfg)
    llms = [first.llm, first.llm, second.llm]
    embedders = [first.embedder, second.embedder, first.embedder]
    assert llms[0] is llms[1] is llms[2] and embedders[0] is embedders[1] is embedders[2]
    first.ingest([])  # ingestion must not unload or reload anything
    assert first.llm is llms[0] and first.llm_loaded
    slm_loads = [k for k in _FakeLlama.created if not k.get("embedding")]
    embedder_loads = [k for k in _FakeLlama.created if k.get("embedding")]
    assert len(slm_loads) == 1 and len(embedder_loads) == 1
    assert embedder_loads[0]["n_threads"] == 5
    for pipeline in (first, second):
        pipeline.store.close()


def test_configuration_consistency_checks():
    from edgedoc.config import Config

    cfg = Config()
    assert cfg.problems() == [] and cfg.context_chunks == 5 and cfg.ingest.chunk_tokens == 600
    assert cfg.ingest.overlap_tokens == 100
    cfg.retrieval.k_final = 2
    assert cfg.context_chunks == 5
    cfg.llm.n_ctx = 2048
    assert any("n_ctx" in problem for problem in cfg.problems())
