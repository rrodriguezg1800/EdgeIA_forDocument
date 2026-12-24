"""Command line interface: python -m edgedoc <command>."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import __version__, netguard
from .config import PROJECT_ROOT, cloud_sync_warning, load_config
from .ingest import SUPPORTED_SUFFIXES


def _pipeline(cfg):
    from .rag import RagPipeline

    return RagPipeline(cfg)


def _expand(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES
                            and not p.name.startswith("~$"))
        else:
            files.append(path)
    return files


def cmd_doctor(cfg, _args) -> int:
    """Check that the installation is complete and that the air gap holds."""
    import sqlite3

    problems = 0

    def line(ok: bool | None, label: str, detail: str = "") -> None:
        nonlocal problems
        mark = {True: "[ OK ]", False: "[FALLA]", None: "[AVISO]"}[ok]
        problems += ok is False
        print(f"{mark} {label}" + (f": {detail}" if detail else ""))

    print(f"EdgeDoc Review {__version__} — directorio de datos: {cfg.home}")
    line(netguard.is_active() and netguard.self_test(), "Guardia de red activa y bloqueando conexiones salientes")
    for label, path in (("Directorio de datos", cfg.home), ("Proyecto", PROJECT_ROOT)):
        warning = cloud_sync_warning(path)
        if label == "Directorio de datos":
            line(warning is None, f"{label} fuera de carpetas sincronizadas con la nube", warning or str(path))
        elif warning:
            line(None, "El código del proyecto está en una carpeta sincronizada",
                 "no guarde documentos confidenciales ni el índice dentro de ella")

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        line(True, "SQLite con FTS5", sqlite3.sqlite_version)
    except sqlite3.Error as exc:
        line(False, "SQLite con FTS5", str(exc))
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        line(True, "Extensión sqlite-vec")
    except Exception as exc:
        line(None, "Extensión sqlite-vec no disponible (se usará NumPy)", str(exc))
    conn.close()

    try:
        import llama_cpp

        line(True, "llama-cpp-python", llama_cpp.__version__)
    except Exception as exc:
        line(False, "llama-cpp-python", str(exc))
    try:
        import PySide6

        line(True, "PySide6 (interfaz de escritorio)", PySide6.__version__)
    except Exception as exc:
        line(False, "PySide6 (interfaz de escritorio)", str(exc))

    from .runtime import inference_threads, physical_cores

    line(True, "Límite de CPU", f"{inference_threads(cfg.llm.n_threads)} hilos de inferencia de "
                                f"{physical_cores()} núcleos físicos")
    line(True, "Motor", f"contexto de {cfg.llm.n_ctx} tokens, caché KV {cfg.llm.kv_cache_type}, atención flash "
                        f"{'activada' if cfg.llm.flash_attn else 'desactivada'}; fragmentos de "
                        f"{cfg.ingest.chunk_tokens} tokens con solapamiento de {cfg.ingest.overlap_tokens}; "
                        f"{cfg.context_chunks} fragmentos por respuesta")
    for problem in cfg.problems():
        line(None, "Configuración", problem)

    manifest_path = cfg.models_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    wanted = [("Modelo de embeddings", cfg.embeddings.model, cfg.embeddings.backend == "llama_cpp"),
              ("Modelo de lenguaje", cfg.llm.model, cfg.llm.backend == "llama_cpp")]
    for label, name, needed in wanted:
        if not needed:
            line(None, f"{label} desactivado en la configuración")
            continue
        path = cfg.model_path(name)
        if not path.is_file():
            line(False, label, f"no existe {path}. Ejecute scripts/provision.py con conexión.")
            continue
        expected = manifest.get(path.name, {}).get("sha256")
        if not expected:
            line(None, label, f"{path.name} presente, sin suma de verificación en manifest.json")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 22), b""):
                digest.update(block)
        line(digest.hexdigest() == expected, label, f"{path.name} — SHA-256 verificado"
             if digest.hexdigest() == expected else f"{path.name} — la suma SHA-256 no coincide")

    import shutil
    from .ingest.excel import _find_soffice

    line(None if not shutil.which("tesseract") else True, "Tesseract (OCR de PDF escaneados, opcional)")
    line(None if not _find_soffice() else True, "LibreOffice (recalcular fórmulas sin valor guardado, opcional)")
    print("\nResultado:", "todo en orden." if not problems else f"{problems} problema(s) por resolver.")
    return 1 if problems else 0


def cmd_ingest(cfg, args) -> int:
    files = _expand(args.paths)
    if not files:
        print("No se encontraron archivos soportados.")
        return 1
    pipeline = _pipeline(cfg)
    reports = pipeline.ingest(files, progress=lambda message: print("  ·", message))
    for report in reports:
        if report.status == "error":
            print(f"[ERROR] {report.name}: {report.error}")
        elif report.status == "unchanged":
            print(f"[=] {report.name}: sin cambios")
        else:
            print(f"[OK] {report.name}: {report.n_chunks} fragmentos, {report.n_tables} tablas, {report.seconds}s")
        for warning in report.warnings:
            print(f"      aviso: {warning}")
    print(json.dumps(pipeline.store.stats(), ensure_ascii=False))
    return 1 if any(r.status == "error" for r in reports) else 0


def cmd_ask(cfg, args) -> int:
    pipeline = _pipeline(cfg)
    from .rag import CitationStream

    prepared = pipeline.prepare(args.question, mode=args.mode)
    citations = CitationStream(prepared.sources)  # [S1] -> [document / sheet or page] as the text streams
    for piece in pipeline.generate(prepared):
        print(citations.feed(piece), end="", flush=True)
    print(citations.flush(), end="", flush=True)
    answer = prepared.answer
    print(f"\n\nRuta: {answer.route} ({answer.route_reason})")
    if answer.sql is not None:
        print(f"SQL: {answer.sql.sql}" + (f"\n  error: {answer.sql.error}" if answer.sql.error else ""))
    print("Fuentes:")
    for source in answer.sources:
        cited = "*" if source.tag in answer.cited else " "
        print(f" {cited}[{source.tag}] {source.doc_name} · {source.locator}  ({source.via})")
    if pipeline.llm_error:
        print(f"Aviso: no se cargó el modelo de lenguaje ({pipeline.llm_error}).")
    print("Métricas:", json.dumps(answer.metrics, ensure_ascii=False))
    return 0


def cmd_list(cfg, _args) -> int:
    pipeline = _pipeline(cfg)
    for doc in pipeline.store.list_documents():
        print(f"{doc['id']:>4}  {doc['name']}  ({doc['n_chunks']} fragmentos, {doc['n_tables']} tablas, "
              f"{doc['ingested_at']})")
    print(json.dumps(pipeline.store.stats(), ensure_ascii=False))
    stale = pipeline.stale_documents()
    if stale:
        print(f"Aviso: {len(stale)} documento(s) se indexaron con otro tamaño de fragmento. "
              "Ejecute `python -m edgedoc reindex`.")
    return 0


def cmd_reindex(cfg, _args) -> int:
    pipeline = _pipeline(cfg)
    reports = pipeline.reindex_stale(progress=lambda message: print("  ·", message))
    for report in reports:
        print(f"[{'ERROR' if report.status == 'error' else 'OK'}] {report.name}: {report.n_chunks} fragmentos"
              + (f" — {report.error}" if report.error else ""))
    if not reports:
        print("Todos los documentos están indexados con la configuración actual.")
    return 1 if any(r.status == "error" for r in reports) else 0


def cmd_remove(cfg, args) -> int:
    pipeline = _pipeline(cfg)
    pipeline.remove(args.doc_id)
    print(f"Documento {args.doc_id} eliminado del índice.")
    return 0


def cmd_reset(cfg, args) -> int:
    if not args.yes:
        print("Esto borra todo el índice. Repita el comando con --yes para confirmar.")
        return 1
    pipeline = _pipeline(cfg)
    pipeline.store.reset()
    print("Índice vacío.")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="edgedoc", description="Revisión local de documentos confidenciales.")
    parser.add_argument("--config", help="ruta a config.toml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="verifica la instalación y el aislamiento de red").set_defaults(func=cmd_doctor)
    p = sub.add_parser("ingest", help="indexa archivos o carpetas")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_ingest)
    p = sub.add_parser("ask", help="hace una pregunta sobre los documentos")
    p.add_argument("question")
    p.add_argument("--mode", choices=["dense", "bm25", "hybrid", "hybrid+entity"])
    p.set_defaults(func=cmd_ask)
    sub.add_parser("list", help="lista los documentos indexados").set_defaults(func=cmd_list)
    sub.add_parser("reindex", help="vuelve a indexar los documentos fragmentados con otra configuración"
                   ).set_defaults(func=cmd_reindex)
    p = sub.add_parser("remove", help="elimina un documento del índice")
    p.add_argument("doc_id", type=int)
    p.set_defaults(func=cmd_remove)
    p = sub.add_parser("reset", help="borra todo el índice")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_reset)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if cfg.security.netguard:
        netguard.activate()
    cfg.ensure_dirs()
    try:
        return args.func(cfg, args)
    except (RuntimeError, FileNotFoundError) as exc:  # configuration problems: show the message, not a traceback
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
