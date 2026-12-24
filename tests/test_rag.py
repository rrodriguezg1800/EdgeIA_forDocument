"""Retrieval, cross-format linking, routing and the end-to-end RAG flow."""
import pytest

from conftest import FakeLLM, make_cfg
from edgedoc.rag import NOT_FOUND, RagPipeline
from edgedoc.router import rule_route
from edgedoc.sqlgen import SELECT_GRAMMAR, clean_sql


def budget_table(pipeline) -> str:
    return next(t["table_name"] for t in pipeline.store.list_xl_tables() if t["sheet"] == "Presupuesto")


# ---------------------------------------------------------------- retrieval
@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid", "hybrid+entity"])
def test_text_question_finds_the_clause(indexed, mode):
    hits = indexed.retriever.search("¿Cuál es la penalidad por retraso en la entrega?", mode=mode)
    assert hits and hits[0].doc_name.startswith("contrato")
    assert "penalidad" in hits[0].text.lower()
    assert "PENALIDADES" in hits[0].context


def test_table_rows_are_retrievable_as_text(indexed):
    hits = indexed.retriever.search("presupuesto del Proyecto Delta Clínica San Gabriel", mode="hybrid")
    row = next(h for h in hits if h.kind == "table_row")
    assert "Proyecto Delta" in row.text and row.locator == "Presupuesto!A7:G7"
    assert row.table_name == budget_table(indexed)


def test_entities_link_the_three_formats(indexed):
    index = indexed.store.entity_index()
    assert {"ct 2024 017", "proyecto alfa", "proyecto beta", "lucia paredes"} <= set(index)
    linked = indexed.store.chunks_for_entities([index["ct 2024 017"]])
    documents = {indexed.store.get_chunks([chunk])[chunk]["doc_name"] for _, chunk, _ in linked}
    assert len(documents) == 3  # contract (Word), policy (PDF) and workbook (Excel)


def test_entity_expansion_crosses_formats(indexed):
    question = "¿Qué dice la cláusula de confidencialidad del contrato CT-2024-017?"
    plain = indexed.retriever.search(question, mode="hybrid", k=3)
    expanded = indexed.retriever.search(question, mode="hybrid+entity", k=3)
    assert [h.chunk_id for h in expanded[:3]] == [h.chunk_id for h in plain]
    extra = expanded[3:]
    assert extra and all(h.via.startswith("entidad:") for h in extra)
    assert {h.chunk_id for h in extra}.isdisjoint({h.chunk_id for h in plain})


# ------------------------------------------------------------------ routing
def test_routing_rules(indexed):
    tables = indexed.store.list_xl_tables()
    assert rule_route("¿Cuál es el presupuesto total de los proyectos?", tables).route == "table"
    assert rule_route("¿Cuántos pagos están pendientes?", tables).route == "table"
    assert rule_route("¿Qué dice la cláusula de confidencialidad?", tables).route == "text"
    assert rule_route("¿Cuánto suma lo pagado según el contrato?", tables).route == "hybrid"
    assert rule_route("¿Cuál es el presupuesto total?", []).route == "text"
    unsure = rule_route("¿Quién es el responsable del Proyecto Beta?", tables)
    assert unsure.route == "table" and not unsure.confident


def test_clean_sql_strips_fences_and_extra_statements():
    assert clean_sql('```sql\nSELECT 1;\nDROP TABLE x;\n```') == "SELECT 1"
    assert clean_sql('Claro:\nSELECT "a" FROM "t"\n\nEsta consulta...') == 'SELECT "a" FROM "t"'


# --------------------------------------------------------------- end to end
def test_table_question_uses_sql_result_as_evidence(with_llm, indexed):
    table = budget_table(indexed)
    pipeline, fake = with_llm([f'SELECT SUM("presupuesto_usd") AS total FROM "{table}"'],
                              "El presupuesto total es 299500 USD [S1].")
    answer = pipeline.ask("¿Cuál es el presupuesto total de todos los proyectos?")
    assert answer.route == "table" and answer.sql.ok and answer.sql.rows == [(299500,)]
    assert fake.calls[0]["grammar"] == SELECT_GRAMMAR
    schema_prompt = fake.calls[0]["messages"][1]["content"]
    assert f'"{table}"' in schema_prompt and '"presupuesto_usd" INTEGER' in schema_prompt
    context = fake.last_messages[1]["content"]
    assert "[S1] proyectos_2024.xlsx · Presupuesto · Resultado SQL" in context
    assert "Resultado: total = 299500" in context
    assert answer.sources[0].kind == "sql" and answer.cited == ["S1"]
    assert answer.display == "El presupuesto total es 299500 USD [proyectos_2024.xlsx / Presupuesto · Resultado SQL]."
    assert not answer.abstained and answer.mode == "slm"
    assert {"route", "sql", "retrieve", "context", "generate"} <= set(answer.metrics["stages_s"])
    assert answer.metrics["rss_peak_mb"] > 0 and answer.metrics["tokens_per_s"] == 50.0


def test_value_mentioned_in_question_is_linked_in_the_schema(with_llm):
    pipeline, fake = with_llm(["SELECT 1"])
    pipeline.ask("¿Cuánto suman los pagos del Proyecto Beta?")
    assert "valores mencionados en la pregunta: 'Proyecto Beta'" in fake.calls[0]["messages"][1]["content"]


def test_failed_sql_is_retried_with_the_error(with_llm, indexed):
    table = budget_table(indexed)
    pipeline, fake = with_llm([f'SELECT SUM("no_existe") FROM "{table}"', f'SELECT COUNT(*) AS n FROM "{table}"'])
    answer = pipeline.ask("¿Cuántos proyectos hay en total?")
    assert answer.sql.ok and answer.sql.attempts == 2 and answer.sql.rows == [(5,)]
    assert "no_existe" in fake.calls[1]["messages"][-1]["content"]


def test_sql_that_returns_a_verdict_instead_of_data_is_refused(with_llm, indexed):
    table = budget_table(indexed)
    verdict = (f'SELECT CASE WHEN "presupuesto_usd" = 48000 THEN \'Sí\' ELSE \'No\' END AS coincide FROM "{table}"')
    pipeline, fake = with_llm([verdict, f'SELECT "presupuesto_usd" FROM "{table}" WHERE "proyecto" = \'Proyecto Alfa\''])
    answer = pipeline.ask("¿Cuánto suma el presupuesto del Proyecto Alfa?")
    assert answer.sql.ok and answer.sql.attempts == 2 and answer.sql.rows == [(48000,)]
    assert "CASE" in fake.calls[1]["messages"][-1]["content"]
    pipeline, fake = with_llm([verdict, verdict])
    answer = pipeline.ask("¿Cuánto suma el presupuesto del Proyecto Alfa?")
    assert not answer.sql.ok and all(source.kind != "sql" for source in answer.sources)


def test_hostile_sql_is_refused_and_retrieval_still_answers(with_llm):
    pipeline, fake = with_llm(["SELECT text FROM chunks", "SELECT * FROM documents"], "No hay datos [S1].")
    answer = pipeline.ask("¿Cuál es el total de pagos?")
    assert not answer.sql.ok and answer.sql.attempts == 2
    assert all(s.kind != "sql" for s in answer.sources) and answer.sources
    assert "Resultado SQL" not in fake.last_messages[1]["content"]


def test_text_question_skips_sql(with_llm):
    pipeline, fake = with_llm()
    answer = pipeline.ask("¿Qué dice la cláusula de confidencialidad del contrato?")
    assert answer.route == "text" and answer.sql is None and fake.calls == []
    assert "CONTEXTO" in fake.last_messages[1]["content"] and "cinco (5) años" in fake.last_messages[1]["content"]
    assert "ÚNICAMENTE" in fake.last_messages[0]["content"]


def test_context_respects_the_token_budget(with_llm):
    pipeline, fake = with_llm()
    pipeline.cfg.llm.n_ctx, original = 1500, pipeline.cfg.llm.n_ctx
    try:
        prepared = pipeline.prepare("¿Qué dice el contrato sobre el plazo y el precio?")
    finally:
        pipeline.cfg.llm.n_ctx = original
    used = sum(fake.count_tokens(m["content"]) for m in prepared.messages)
    assert used <= 1500 - pipeline.cfg.llm.max_tokens
    assert 0 < len(prepared.sources) <= len(prepared.hits)
    # what does not fit is cut (and flagged) or left out, never allowed to overflow the window
    assert any(s.trimmed and s.text.endswith("[…]") for s in prepared.sources) or \
        len(prepared.sources) < len(prepared.hits)


def test_at_least_five_chunks_reach_the_model_on_every_route(with_llm, indexed):
    table = budget_table(indexed)
    pipeline, fake = with_llm([f'SELECT SUM("presupuesto_usd") AS total FROM "{table}"'])
    pipeline.cfg.retrieval.k_final, original = 2, pipeline.cfg.retrieval.k_final  # below the floor on purpose
    try:
        by_route = {q: pipeline.prepare(q) for q in ("¿Cuál es el presupuesto total de todos los proyectos?",
                                                     "¿Qué dice la cláusula de confidencialidad del contrato?")}
    finally:
        pipeline.cfg.retrieval.k_final = original
    assert [p.route.route for p in by_route.values()] == ["table", "text"]
    for prepared in by_route.values():
        chunks = [s for s in prepared.sources if s.kind != "sql"]
        assert len(prepared.hits) >= 5 and len(chunks) >= 5 and not any(s.trimmed for s in chunks)
        assert all(f"[{s.tag}] " in prepared.messages[1]["content"] for s in chunks)
        dense = [s for s in chunks if "dense" in s.via]
        assert dense, "the fused context must include dense hits"
    assert pipeline.cfg.required_n_ctx <= pipeline.cfg.llm.n_ctx and pipeline.cfg.problems() == []


def test_system_prompt_carries_the_analyst_instructions(with_llm):
    pipeline, fake = with_llm()
    pipeline.ask("¿Qué dice la cláusula de confidencialidad del contrato?")
    system = fake.last_messages[0]["content"]
    for needle in ("analista de datos experto", "completa, detallada y estructurada", "SIEMPRE viñetas",
                   "COMPARA", "[Documento/Hoja] al final de cada afirmación", "ÚNICAMENTE"):
        assert needle in system


def test_citations_are_expanded_to_document_and_sheet(with_llm):
    from edgedoc.rag import CitationStream, expand_citations

    pipeline, _ = with_llm(answer="- La penalidad es 0.5% diario [S1].\n- Hay más datos [S1, S2] y [S99].")
    answer = pipeline.ask("¿Cuál es la penalidad por retraso en la entrega?")
    first, second = answer.sources[0].citation, answer.sources[1].citation
    assert first.startswith("contrato_servicios") and " / " in first
    assert answer.cited == ["S1", "S2"]
    assert answer.display == f"- La penalidad es 0.5% diario [{first}].\n- Hay más datos [{first}][{second}] y [S99]."
    stream = CitationStream(answer.sources)
    pieces = [stream.feed(piece) for piece in ("Dato ", "[", "S", "1", "] y texto [sin cerrar")] + [stream.flush()]
    assert "".join(pieces) == f"Dato [{first}] y texto [sin cerrar"
    assert expand_citations("[S1]", answer.sources, lambda tag, ref: f"<{tag}>") == "<S1>"


def test_abstention_is_recognised_in_the_models_own_words():
    from edgedoc.rag import is_abstention

    assert is_abstention(NOT_FOUND)
    assert is_abstention("- No se encuentra información sobre el sueldo del director en el contexto. [S1]")
    assert is_abstention("No hay información al respecto en los documentos.")
    assert is_abstention("- No se menciona ningún proveedor de nube pública en el contexto proporcionado. [S1], [S2]")
    assert not is_abstention("- No se menciona un límite máximo en el contrato [S1].")
    assert not is_abstention("- La penalización es del 0.4% [S1].\n- No se proporciona información adicional.")
    assert not is_abstention("- El contrato no contiene una cláusula de exclusividad [S1].")
    assert not is_abstention("- El precio no coincide con el presupuesto [S1][S2].")


def test_refusal_echoed_after_a_real_answer_is_dropped(with_llm):
    from edgedoc.rag import drop_echoed_refusal

    assert drop_echoed_refusal(f"- Son 12 días [S1].\n\n{NOT_FOUND}") == "- Son 12 días [S1]."
    assert drop_echoed_refusal(f"- Son 12 días [S1].\nNo encontré más datos. [S2]\n\n- {NOT_FOUND}") == \
        "- Son 12 días [S1]."
    assert drop_echoed_refusal(f"- {NOT_FOUND}") == f"- {NOT_FOUND}"
    assert drop_echoed_refusal("- No encontré el dato en [S1].\n- Pero el total es 5 [S2].") == \
        "- No encontré el dato en [S1].\n- Pero el total es 5 [S2]."
    pipeline, _ = with_llm(answer="- No se encontró información sobre el salario en los documentos. [S1], [S2]")
    refusal = pipeline.ask("¿Qué dice la cláusula de confidencialidad del contrato?")
    assert refusal.abstained and refusal.text == NOT_FOUND and refusal.cited == []
    pipeline, _ = with_llm(answer=f"- El plazo es de 24 horas [S1].\n\n{NOT_FOUND}")
    answer = pipeline.ask("¿En qué plazo se debe reportar un incidente de seguridad?")
    assert answer.text == "- El plazo es de 24 horas [S1]." and not answer.abstained


def test_generation_can_be_stopped(with_llm):
    pipeline, _ = with_llm(answer="uno dos tres cuatro cinco seis [S1]")
    prepared = pipeline.prepare("¿Qué dice la cláusula de confidencialidad del contrato?")
    seen: list[str] = []
    for piece in pipeline.generate(prepared, should_stop=lambda: len(seen) >= 2):
        seen.append(piece)
    answer = prepared.answer
    assert answer.stopped and answer.text == "uno dos" and answer.metrics["stages_s"]["generate"] >= 0
    # closing the stream early also leaves a complete Answer behind
    prepared = pipeline.prepare("¿Qué dice la cláusula de confidencialidad del contrato?")
    stream = pipeline.generate(prepared)
    next(stream)
    stream.close()
    assert prepared.answer is not None and prepared.answer.text == "uno"


def test_documents_chunked_with_other_settings_are_stale(indexed):
    assert indexed.stale_documents() == []
    indexed.cfg.ingest.chunk_tokens, original = 300, indexed.cfg.ingest.chunk_tokens
    try:
        stale = {doc["kind"] for doc in indexed.stale_documents()}
    finally:
        indexed.cfg.ingest.chunk_tokens = original
    assert stale == {"docx", "pdf"}  # the workbook does not depend on the chunk size


def test_extractive_mode_without_a_language_model(indexed):
    answer = indexed.ask("¿En qué plazo se debe reportar un incidente de seguridad?")
    assert answer.mode == "extractive" and "24 horas" in answer.text
    assert answer.sources and answer.sources[0].doc_name.startswith("politica")


def test_empty_index_abstains(tmp_path):
    pipeline = RagPipeline(make_cfg(tmp_path), llm=FakeLLM())
    answer = pipeline.ask("¿Cuál es el presupuesto?")
    assert answer.text == NOT_FOUND and answer.abstained and answer.sources == []
    pipeline.store.close()


def test_reingesting_is_idempotent_and_unsupported_files_are_reported(indexed, corpus, tmp_path):
    before = indexed.store.stats()
    assert [r.status for r in indexed.ingest(corpus)] == ["unchanged"] * 3
    assert indexed.store.stats()["chunks"] == before["chunks"]
    legacy = tmp_path / "antiguo.xls"
    legacy.write_bytes(b"x")
    report = indexed.ingest([legacy])[0]
    assert report.status == "error" and ".xlsx" in report.error


def test_changing_the_embedding_model_is_detected(indexed):
    from edgedoc.embeddings import HashingEmbedder

    other = RagPipeline(indexed.cfg, store=indexed.store, embedder=HashingEmbedder(dim=128))
    with pytest.raises(RuntimeError, match="reset"):
        other.embedder


def test_duration_questions_are_not_aggregations(indexed):
    tables = indexed.store.list_xl_tables()
    assert rule_route("¿Cuántos años se conservan los contratos según la política?", tables).route == "text"
    assert rule_route("¿Durante cuánto tiempo se mantiene la confidencialidad?", tables).route == "text"
    assert rule_route("¿Cuántos pagos se hicieron en 2024?", tables).route == "table"


def test_rows_of_one_table_do_not_crowd_out_text(indexed):
    question = "¿El precio pactado en el contrato con Minera Los Robles coincide con el presupuesto del Proyecto Alfa?"
    hits = indexed.retriever.search(question, mode="hybrid", k=5)
    per_table = {}
    for hit in hits:
        if hit.kind == "table_row":
            per_table[hit.table_name] = per_table.get(hit.table_name, 0) + 1
    assert per_table and max(per_table.values()) <= 2
    assert any(h.kind == "text" for h in hits)


def test_one_tables_rows_cannot_flood_a_ranking(indexed):
    from edgedoc.retrieval import Retriever

    rows = indexed.store.conn.execute(
        "SELECT id, kind, table_name FROM chunks WHERE kind IN ('table_row', 'text') ORDER BY id").fetchall()
    payments = [r[0] for r in rows if r[1] == "table_row" and "pagos" in r[2]]
    other = next(r[0] for r in rows if r[1] == "table_row" and "presupuesto" in r[2])
    text = next(r[0] for r in rows if r[1] == "text")
    assert len(payments) == 9
    ranking = [(cid, 1.0) for cid in payments[:6] + [text] + payments[6:] + [other]]
    known = indexed.store.get_chunks([cid for cid, _ in ranking])
    thinned = [cid for cid, _ in Retriever._thin_rows(ranking, known, cap=3)]
    assert thinned == payments[:3] + [text, other]  # order kept; the other table's row moves from 11th to 5th
    # end to end: a question naming a contract still gets rows from both tables of the workbook
    hits = indexed.retriever.search("¿El presupuesto del contrato CT-2024-017 coincide con sus pagos?", k=5)
    tables = {h.table_name for h in hits if h.kind == "table_row"}
    assert any("presupuesto" in name for name in tables) and any("pagos" in name for name in tables)


def test_clean_sql_drops_echoed_labels():
    assert clean_sql('SELECT "a" FROM "t" LIMIT 1\nSQL:') == 'SELECT "a" FROM "t" LIMIT 1'


def test_clean_sql_drops_a_closing_period_and_comments():
    assert clean_sql("SELECT COUNT(*) FROM \"t\" WHERE lower(\"estado\") LIKE '%pendiente%'.") == \
        "SELECT COUNT(*) FROM \"t\" WHERE lower(\"estado\") LIKE '%pendiente%'"
    assert clean_sql('SELECT "a" FROM "t" WHERE "b" = 1.5 -- la columna no existe') == 'SELECT "a" FROM "t" WHERE "b" = 1.5'
