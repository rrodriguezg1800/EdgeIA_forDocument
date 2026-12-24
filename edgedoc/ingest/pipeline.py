"""File ingestion: parse -> chunk -> embed -> store."""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..metrics import Recorder
from .chunking import Chunk, chunk_blocks
from .documents import parse_document
from .excel import columns_metadata, parse_csv, parse_excel, slug, table_chunks

DOCUMENT_SUFFIXES = {".pdf", ".docx", ".txt", ".md"}
SHEET_SUFFIXES = {".xlsx", ".xlsm", ".csv"}
SUPPORTED_SUFFIXES = DOCUMENT_SUFFIXES | SHEET_SUFFIXES


@dataclass
class IngestReport:
    name: str
    status: str = "ok"  # ok | unchanged | error
    kind: str = ""
    n_chunks: int = 0
    n_tables: int = 0
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    error: str = ""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def document_fingerprint(sha: str, suffix: str, cfg) -> str:
    """What makes an indexed copy current: the file's content and, for text
    documents, the chunking settings it was cut with."""
    if suffix in DOCUMENT_SUFFIXES:
        return f"{sha}:c{cfg.ingest.chunk_tokens}o{cfg.ingest.overlap_tokens}"
    return sha


def is_stale(document: dict, cfg) -> bool:
    """True for a text document indexed with chunking settings other than the current ones."""
    suffix = "." + document["kind"]
    if suffix not in DOCUMENT_SUFFIXES:
        return False
    return not document["sha256"].endswith(f":c{cfg.ingest.chunk_tokens}o{cfg.ingest.overlap_tokens}")


def ingest_file(path: Path, store, embedder, cfg, recorder: Recorder | None = None,
                progress=None) -> IngestReport:
    """Ingest one file. Re-ingesting an unchanged file is a no-op; a file whose content or
    chunking settings changed replaces the old version."""
    path = Path(path).resolve()
    recorder = recorder or Recorder("ingest", cfg.metrics.sample_interval_ms)
    report = IngestReport(path.name, kind=path.suffix.lower().lstrip("."))
    started = time.perf_counter()
    notify = progress or (lambda message: None)

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        report.status, report.error = "error", f"Tipo de archivo no soportado: {suffix or '(sin extensión)'}"
        if suffix == ".xls":
            report.error += " (guarde el libro como .xlsx)"
        elif suffix == ".doc":
            report.error += " (guarde el documento como .docx)"
        return report

    fingerprint = document_fingerprint(file_sha256(path), suffix, cfg)
    existing = store.find_document(str(path))
    if existing and existing[1] == fingerprint:
        report.status = "unchanged"
        return report
    if existing:
        store.delete_document(existing[0])

    doc_id = store.add_document(str(path), path.name, report.kind, fingerprint)
    try:
        chunks: list[Chunk] = []
        notify(f"Leyendo {path.name}")
        if suffix in DOCUMENT_SUFFIXES:
            with recorder.stage("parse", file=path.name):
                blocks, warnings = parse_document(path, cfg.ingest.pdf_backend, cfg.ingest.ocr, cfg.ingest.ocr_lang)
            report.warnings += warnings
            with recorder.stage("chunk", file=path.name):
                chunks = chunk_blocks(blocks, cfg.ingest.chunk_tokens, cfg.ingest.overlap_tokens,
                                      embedder.count_tokens)
        else:
            with recorder.stage("parse", file=path.name):
                workbook = parse_csv(path) if suffix == ".csv" else parse_excel(path)
            report.warnings += workbook.warnings
            with recorder.stage("tables", file=path.name):
                for number, table in enumerate(workbook.tables, 1):
                    table_name = f"xl_d{doc_id}_{slug(table.sheet, 'hoja')[:24]}_{number}"
                    store.create_xl_table(table_name, doc_id, table.sheet, table.cell_range, table.title,
                                          columns_metadata(table), table.rows, table.row_numbers)
                    chunks += table_chunks(table, table_name, path.name, cfg.ingest.max_row_cards)
                    if len(table.rows) > cfg.ingest.max_row_cards:
                        report.warnings.append(
                            f"«{table.title}»: {len(table.rows)} filas; solo las primeras {cfg.ingest.max_row_cards} "
                            "tienen tarjeta semántica. El resto se consulta por SQL.")
                for sheet, locator, text in workbook.texts:
                    chunks.append(Chunk("note", text, locator, sheet))
            report.n_tables = len(workbook.tables)

        if not chunks:
            report.warnings.append("No se extrajo contenido indexable.")
        notify(f"Calculando embeddings de {len(chunks)} fragmentos")
        with recorder.stage("embed", file=path.name, n_chunks=len(chunks)):
            vectors = embedder.embed_passages([chunk.embed_text(path.name) for chunk in chunks])
        with recorder.stage("store", file=path.name):
            store.add_chunks(doc_id, path.name, chunks, vectors)
            store.finish_document(doc_id, len(chunks), report.n_tables)
        report.n_chunks = len(chunks)
    except Exception as exc:
        store.delete_document(doc_id)
        report.status, report.error = "error", f"{type(exc).__name__}: {exc}"
    report.seconds = round(time.perf_counter() - started, 3)
    return report
