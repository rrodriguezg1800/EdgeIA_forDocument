"""PDF and Word parsing, and structure-aware chunking."""
from edgedoc.embeddings import estimate_tokens
from edgedoc.ingest.chunking import Block, chunk_blocks, split_sentences
from edgedoc.ingest.documents import looks_like_heading, markdown_to_blocks, parse_docx, parse_pdf


def test_heading_heuristic():
    assert looks_like_heading("CLÁUSULA CUARTA: PENALIDADES") == 1
    assert looks_like_heading("3. Retención de documentos") == 1
    assert looks_like_heading("2.1 Alcance del servicio") == 2
    assert looks_like_heading("El plazo de ejecución es de doce meses contados desde febrero.") == 0
    assert looks_like_heading("2024 fue un año de crecimiento") == 0


def test_docx_keeps_clauses_and_table(corpus):
    blocks, _ = parse_docx(corpus[0])
    headings = [b.text for b in blocks if b.kind == "heading"]
    assert "CLÁUSULA CUARTA: PENALIDADES" in headings
    tables = [b.text for b in blocks if b.kind == "table"]
    assert len(tables) == 1 and "| E2 | Plataforma configurada | 31 de julio de 2024 |" in tables[0]
    chunks = chunk_blocks(blocks)
    penalty = next(c for c in chunks if "0.5%" in c.text)
    assert penalty.context.endswith("CLÁUSULA CUARTA: PENALIDADES")
    assert penalty.context.startswith("CONTRATO DE PRESTACIÓN DE SERVICIOS")
    assert any(c.kind == "table" and "ANEXO 1" in c.context for c in chunks)


def test_pdf_sections_table_and_pages(corpus):
    blocks, warnings = parse_pdf(corpus[1])
    assert warnings == []
    headings = [b.text for b in blocks if b.kind == "heading"]
    assert "3. Retención de documentos" in headings and "4. Gestión de incidentes" in headings
    table = next(b for b in blocks if b.kind == "table")
    assert "| Restringida | Acceso nominal y registrado | Datos financieros de clientes |" in table.text
    chunks = chunk_blocks(blocks)
    incident = next(c for c in chunks if "24 horas" in c.text)
    assert incident.locator.startswith("p. 2") and "Gestión de incidentes" in incident.locator
    retention = next(c for c in chunks if "siete (7) años" in c.text)
    assert retention.locator.startswith("p. 1")
    # table cells must not be duplicated into the running text
    assert not any(c.kind == "text" and "Folletos comerciales" in c.text for c in chunks)


def test_chunks_respect_size_and_overlap():
    sentences = [f"Esta es la oración número {i} del documento de prueba." for i in range(120)]
    blocks = [Block("heading", "1. Sección larga"), Block("para", " ".join(sentences[:60])),
              Block("para", " ".join(sentences[60:]))]
    chunks = chunk_blocks(blocks, chunk_tokens=120, overlap_tokens=30)
    assert len(chunks) > 5
    assert all(estimate_tokens(c.text) <= 120 + 6 for c in chunks)
    assert all(c.context == "1. Sección larga" for c in chunks)
    first_tail = chunks[0].text.split(". ")[-1]
    assert first_tail.rstrip(".") in chunks[1].text  # the last sentence is carried over


def test_default_chunks_are_600_tokens_with_100_of_overlap():
    sentences = [f"La oración {i} describe el avance del proyecto durante el trimestre." for i in range(400)]
    paragraphs = [" ".join(sentences[start:start + 8]) for start in range(0, 400, 8)]
    chunks = chunk_blocks([Block("heading", "2. Avance")] + [Block("para", p) for p in paragraphs])
    sizes = [estimate_tokens(c.text) for c in chunks]
    assert len(chunks) > 5 and max(sizes) <= 600 + 12
    assert min(sizes[:-1]) >= 450  # chunks fill up to the limit instead of stopping early
    for previous, following in zip(chunks, chunks[1:]):
        shared = [s for s in split_sentences(previous.text) if s in following.text]
        assert shared, "consecutive chunks must overlap"
        assert 50 <= estimate_tokens(" ".join(shared)) <= 100
        assert following.text.startswith(shared[0])  # the overlap opens the next chunk
    # every sentence is kept, in order
    assert all(any(s in c.text for c in chunks) for s in sentences)


def test_overlap_does_not_cross_headings_and_long_sentences_are_cut():
    endless = " ".join(f"palabra{i}" for i in range(900))  # one sentence far longer than a chunk
    chunks = chunk_blocks([Block("heading", "A"), Block("para", endless), Block("heading", "B"),
                           Block("para", "Texto breve de la sección B con algunos datos.")], 200, 40)
    assert all(estimate_tokens(c.text) <= 200 + 6 for c in chunks)
    assert chunks[-1].context == "B" and chunks[-1].text == "Texto breve de la sección B con algunos datos."
    assert "palabra899" in chunks[-2].text


def test_long_tables_are_split_with_their_header():
    rows = "\n".join(f"| Partida {i} | Concepto número {i} del presupuesto | {i * 1000} |" for i in range(80))
    table = "| Partida | Concepto | Monto |\n| --- | --- | --- |\n" + rows
    chunks = chunk_blocks([Block("table", table)], 300, 50)
    assert len(chunks) > 2 and all(c.kind == "table" for c in chunks)
    assert all(c.text.startswith("| Partida | Concepto | Monto |\n| --- | --- | --- |") for c in chunks)
    assert all(estimate_tokens(c.text) <= 300 + 6 for c in chunks)
    assert sum(c.text.count("| Partida ") - 1 for c in chunks) == 80


def test_headings_reset_context():
    blocks = [Block("heading", "A", level=1), Block("heading", "A.1", level=2), Block("para", "uno dos tres cuatro"),
              Block("heading", "B", level=1), Block("para", "cinco seis siete ocho")]
    chunks = chunk_blocks(blocks)
    assert [c.context for c in chunks] == ["A > A.1", "B"]


def test_markdown_blocks():
    blocks = markdown_to_blocks("# Título\n\nUn párrafo\nde dos líneas.\n\n| a | b |\n| --- | --- |\n| 1 | 2 |\n")
    assert [b.kind for b in blocks] == ["heading", "para", "table"]
    assert blocks[1].text == "Un párrafo de dos líneas."
