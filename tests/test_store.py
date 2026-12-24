"""Store: search backends, read-only SQL sandbox, deletion."""
import numpy as np
import pytest

from edgedoc.embeddings import HashingEmbedder
from edgedoc.ingest.chunking import Chunk
from edgedoc.store import SqlRejected, Store, fts_query


def budget_table(store) -> str:
    return next(t["table_name"] for t in store.list_xl_tables() if t["sheet"] == "Presupuesto")


def test_readonly_sql_runs_aggregates(indexed):
    table = budget_table(indexed.store)
    columns, rows, truncated = indexed.store.run_readonly_sql(f'SELECT SUM("presupuesto_usd") AS total FROM "{table}"')
    assert columns == ["total"] and rows == [(299500,)] and truncated is False


@pytest.mark.parametrize("statement", [
    "DROP TABLE documents",
    "DELETE FROM chunks",
    "SELECT * FROM documents",
    "SELECT text FROM chunks LIMIT 1",
    "SELECT name FROM sqlite_master",
    "SELECT 1; DROP TABLE documents",
    "PRAGMA table_info(documents)",
    "SELECT load_extension('x')",
    "ATTACH DATABASE 'x.db' AS x",
])
def test_readonly_sql_rejects_everything_else(indexed, statement):
    with pytest.raises(SqlRejected):
        indexed.store.run_readonly_sql(statement)
    assert indexed.store.stats()["documents"] == 3


def test_readonly_sql_cannot_write_through_a_select(indexed):
    table = budget_table(indexed.store)
    with pytest.raises(SqlRejected):
        indexed.store.run_readonly_sql(f'WITH x AS (SELECT 1) UPDATE "{table}" SET "presupuesto_usd" = 0')
    assert indexed.store.run_readonly_sql(f'SELECT MAX("presupuesto_usd") FROM "{table}"')[1] == [(125000,)]


def test_row_limit_is_enforced(indexed):
    table = next(t["table_name"] for t in indexed.store.list_xl_tables() if t["sheet"] == "Pagos")
    _, rows, truncated = indexed.store.run_readonly_sql(f'SELECT * FROM "{table}"', max_rows=4)
    assert len(rows) == 4 and truncated is True


def test_fts_query_is_always_safe(indexed):
    assert fts_query('contrato CT-2024-017') == '"ct 2024 017" OR "contrato" OR "ct" OR "2024" OR "017"'
    for hostile in ['"; DROP TABLE x; --', "AND OR NOT NEAR(", "***", "", "¿¡!?"]:
        indexed.store.bm25_search(hostile, 5)  # must not raise
    top = indexed.store.bm25_search("penalidad por retraso", 3)
    assert top and "penalidad" in indexed.store.get_chunks([top[0][0]])[top[0][0]]["text"].lower()


def test_vector_backends_agree(tmp_path):
    embedder = HashingEmbedder()
    texts = [f"documento sobre el tema número {i} con palabras distintas {i * 7}" for i in range(40)]
    results = {}
    for backend in ("numpy", "sqlite-vec"):
        try:
            store = Store(tmp_path / f"{backend}.sqlite", vector_backend=backend)
        except RuntimeError:
            pytest.skip("sqlite-vec is not installed")
        doc = store.add_document(f"/{backend}", "d.txt", "txt", "0")
        store.add_chunks(doc, "d.txt", [Chunk("text", t) for t in texts], embedder.embed_passages(texts))
        query = embedder.embed_query("tema número 17")
        results[backend] = store.vector_search(query, 5)
        assert store.vector_search(query, 3, kinds=["table_row"]) == []
        store.close()
    assert [i for i, _ in results["numpy"]] == [i for i, _ in results["sqlite-vec"]]
    assert np.allclose([s for _, s in results["numpy"]], [s for _, s in results["sqlite-vec"]], atol=1e-4)


def test_delete_document_removes_every_trace(tmp_path, corpus):
    from conftest import make_cfg
    from edgedoc.rag import RagPipeline

    pipeline = RagPipeline(make_cfg(tmp_path))
    pipeline.ingest([corpus[2]])
    store = pipeline.store
    assert store.stats()["excel_tables"] == 3
    table = budget_table(store)
    pipeline.remove(store.list_documents()[0]["id"])
    stats = store.stats()
    assert (stats["documents"], stats["chunks"], stats["excel_tables"], stats["entity_links"]) == (0, 0, 0, 0)
    assert store.bm25_search("Proyecto Alfa", 5) == []
    with pytest.raises(SqlRejected):
        store.run_readonly_sql(f'SELECT * FROM "{table}"')
    store.close()


def test_embedding_sanity_check_catches_a_broken_model():
    from edgedoc.embeddings import sanity_check

    assert sanity_check(HashingEmbedder()) > 0.05

    class Collapsed:
        """What a GGUF converted with the wrong tokenizer looks like: every text gets almost the same vector."""
        name = "roto.gguf"

        def embed_passages(self, texts):
            base = np.ones((len(texts), 8), dtype=np.float32)
            base[:, 0] += np.arange(len(texts)) * 1e-3
            return base / np.linalg.norm(base, axis=1, keepdims=True)

        def embed_query(self, text):
            return self.embed_passages([text])[0]

    with pytest.raises(RuntimeError, match="tokenizador"):
        sanity_check(Collapsed())
