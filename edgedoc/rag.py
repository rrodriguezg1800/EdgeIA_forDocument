"""RAG orchestration: route -> (SQL) -> retrieve -> build context -> generate.

The answer is synthesized only from the evidence placed in the prompt. Each
piece of evidence gets a tag ([S1], [S2], ...) that the model must cite and that
the caller can map back to a file, page, sheet and cell range.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from .config import Config
from .embeddings import build_embedder
from .ingest import IngestReport, ingest_file, is_stale
from .ingest.entities import relink
from .llm import build_llm
from .metrics import Recorder
from .retrieval import Hit, Retriever
from .router import Route, decide_route
from .sqlgen import SqlResult, answer_with_sql
from .store import Store

NOT_FOUND = "No encontré esa información en los documentos cargados."
_AUTO = object()

SYSTEM_PROMPT = f"""Actúa como un analista de datos experto que revisa documentos confidenciales en un equipo sin conexión a ninguna red.

INSTRUCCIONES OBLIGATORIAS:
1. Da SIEMPRE una respuesta completa, detallada y estructurada: empieza con una frase que responda directamente la pregunta y desarrolla después todos los datos del contexto que sean relevantes para ella (cifras, fechas, responsables, condiciones, excepciones).
2. Usa SIEMPRE viñetas («- ») para facilitar la lectura: una afirmación por viñeta.
3. Si el contexto contiene varias fuentes, COMPARA sus datos de forma explícita: indica en qué coinciden, en qué difieren y qué aporta cada una.
4. Cita SIEMPRE la fuente exacta [Documento/Hoja] al final de cada afirmación. Para citar, escribe la etiqueta de la fuente entre corchetes tal como aparece en el contexto: [S1], [S2]… El sistema convierte cada etiqueta en el nombre del documento y su hoja, página o sección, así que no escribas nombres de archivo ni otra forma de cita. Ninguna afirmación puede quedar sin etiqueta.
5. Usa ÚNICAMENTE la información del CONTEXTO. No uses conocimiento externo, no supongas ni inventes datos.
6. No hagas cálculos por tu cuenta: si hay un «Resultado SQL», usa sus cifras tal como aparecen.
7. Si el contexto no contiene la respuesta, responde exactamente esto y nada más: "{NOT_FOUND}"
8. Responde en el mismo idioma de la pregunta.

FORMATO OBLIGATORIO DE LA RESPUESTA (cada línea es una viñeta que termina con su etiqueta):
- Respuesta directa a la pregunta [S1].
- Cada cifra, límite, fecha, responsable, condición o excepción del contexto relacionada con la pregunta, una por viñeta [S1].
- Solo cuando otra fuente trata lo mismo: el dato que aporta y si coincide o difiere [S1][S2]."""

# Repeated after the question: a small model follows the last thing it reads.
ANSWER_REMINDER = ("Responde con viñetas («- »). Incluye todas las cifras, límites, fechas y condiciones del contexto "
                   "relacionadas con la pregunta y termina cada viñeta con la etiqueta de su fuente, por ejemplo [S1].")

# The model sometimes declines in its own words instead of the fixed sentence.
_ABSTAIN_RE = re.compile(
    r"\bno encontr|\bno (se encuentra|se encontr\w+|se proporciona|se menciona|se especifica|se indica|hay|"
    r"contiene|dispongo de)\b.{0,30}\binformaci|"
    # "No se menciona ningún proveedor ... en el contexto proporcionado."
    r"^no se (menciona|encuentra|encontr\w+|proporciona|especifica|indica)\b.*\b(contexto|documentos?|fuentes?)\b")
_ECHO_RE = re.compile(r"^[\s\-*•\[]*no encontr", re.I)


def is_abstention(text: str) -> bool:
    """True when the answer opens by saying the documents do not contain the information."""
    opening = re.sub(r"^[\s\-*•]+", "", text.lower()).split("\n", 1)[0][:200]
    return bool(_ABSTAIN_RE.search(opening))


def drop_echoed_refusal(text: str) -> str:
    """Remove a closing "No encontré…" line that follows a real answer.

    A small model sometimes repeats the fixed refusal sentence of the prompt
    after answering. The line is dropped only when other lines precede it; an
    answer that consists of the refusal is left untouched.
    """
    lines = text.rstrip().split("\n")
    while len(lines) > 1 and _ECHO_RE.match(lines[-1]):
        lines.pop()
        while len(lines) > 1 and not lines[-1].strip():
            lines.pop()
    return "\n".join(lines)


_TAG_GROUP_RE = re.compile(r"\[\s*(S\d+(?:\s*(?:,|;|y)\s*S\d+)*)\s*\]")
_MIN_TRIMMED_TOKENS = 80  # a source cut below this size is not worth its header


@dataclass
class Source:
    tag: str
    kind: str  # "sql" or the chunk kind
    doc_name: str
    locator: str
    text: str
    via: str = ""
    chunk_id: int | None = None
    score: float = 0.0
    trimmed: bool = False  # the text was cut to fit the context window

    @property
    def citation(self) -> str:
        """Human-readable reference: document and sheet, page or section."""
        return f"{self.doc_name} / {self.locator}" if self.locator else self.doc_name


def expand_citations(text: str, sources: list[Source], render: Callable[[str, str], str] | None = None) -> str:
    """Replace the tags the model writes ([S1], [S2, S3]) with [Document / Sheet or page].

    The model cites short tags because a small model copies them reliably; the
    exact reference is filled in here, so it can never be misquoted. `render`
    receives (tag, reference) and returns the text to show; the default is
    "[reference]". Tags that match no source are left as they are.
    """
    labels = {source.tag: source.citation for source in sources}
    render = render or (lambda tag, reference: f"[{reference}]")

    def swap(match: re.Match) -> str:
        tags = re.findall(r"S\d+", match.group(1))
        return "".join(render(tag, labels[tag]) if tag in labels else f"[{tag}]" for tag in tags)

    return _TAG_GROUP_RE.sub(swap, text)


class CitationStream:
    """expand_citations for a token stream: holds back an unfinished '[S…' until it closes."""

    def __init__(self, sources: list[Source]) -> None:
        self.sources = sources
        self.pending = ""

    def feed(self, piece: str) -> str:
        self.pending += piece
        cut = self.pending.rfind("[")
        if cut >= 0 and "]" not in self.pending[cut:] and len(self.pending) - cut < 40:
            ready, self.pending = self.pending[:cut], self.pending[cut:]
        else:
            ready, self.pending = self.pending, ""
        return expand_citations(ready, self.sources)

    def flush(self) -> str:
        ready, self.pending = self.pending, ""
        return expand_citations(ready, self.sources)


@dataclass
class Answer:
    question: str
    text: str = ""
    route: str = "text"
    route_reason: str = ""
    sources: list[Source] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    sql: SqlResult | None = None
    abstained: bool = False
    stopped: bool = False  # generation was interrupted by the user
    mode: str = "slm"  # slm | extractive | empty
    metrics: dict = field(default_factory=dict)

    @property
    def display(self) -> str:
        """The answer with every tag replaced by its [Document / Sheet or page] reference."""
        return expand_citations(self.text, self.sources)


@dataclass
class Prepared:
    question: str
    route: Route
    hits: list[Hit]
    sql: SqlResult | None
    sources: list[Source]
    messages: list[dict]
    recorder: Recorder
    answer: Answer | None = None


class RagPipeline:
    def __init__(self, cfg: Config, store: Store | None = None, embedder=None, llm=_AUTO) -> None:
        self.cfg = cfg
        cfg.ensure_dirs()
        self.store = store or Store(cfg.db_path, cfg.retrieval.vector_backend)
        self._embedder = embedder
        self._llm = llm
        self.llm_error = ""
        self._retriever: Retriever | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------ components
    @property
    def embedder(self):
        with self._lock:
            if self._embedder is None:
                self._embedder = build_embedder(self.cfg)
            signature = f"{self._embedder.name}:{self._embedder.dim}"
            stored = self.store.get_meta("embedder")
            if stored and stored != signature and self.store.count_chunks() > 0:
                raise RuntimeError(
                    f"El índice se creó con el modelo de embeddings {stored} y ahora está configurado {signature}. "
                    "Ejecute `python -m edgedoc reset` y vuelva a cargar los documentos.")
            if stored != signature:
                self.store.set_meta("embedder", signature)
            return self._embedder

    @property
    def llm(self):
        with self._lock:
            if self._llm is _AUTO:
                try:
                    self._llm = build_llm(self.cfg)
                    self.llm_error = ""
                except Exception as exc:
                    self._llm = None
                    self.llm_error = f"{type(exc).__name__}: {exc}"
            return self._llm

    @property
    def llm_loaded(self) -> bool:
        return self._llm is not _AUTO and self._llm is not None

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None or self._retriever.embedder is not self.embedder:
            self._retriever = Retriever(self.store, self.embedder, self.cfg.retrieval)
        return self._retriever

    # -------------------------------------------------------------- ingestion
    def ingest(self, paths: list[Path], progress=None) -> list[IngestReport]:
        recorder = Recorder("ingest", self.cfg.metrics.sample_interval_ms)
        embedder = self.embedder
        reports = [ingest_file(Path(p), self.store, embedder, self.cfg, recorder, progress) for p in paths]
        if any(r.status == "ok" for r in reports):
            if progress:
                progress("Enlazando entidades entre documentos")
            with recorder.stage("entity_link") as info:
                info.update(relink(self.store, self.cfg.ingest.fuzzy_entities))
        if self.cfg.metrics.persist:
            self.store.save_metrics(recorder.run_id, "ingest", recorder.records)
        return reports

    def remove(self, doc_id: int) -> None:
        self.store.delete_document(doc_id)
        relink(self.store, self.cfg.ingest.fuzzy_entities)

    def stale_documents(self) -> list[dict]:
        """Documents indexed with chunking settings other than the current ones."""
        return [doc for doc in self.store.list_documents() if is_stale(doc, self.cfg)]

    def reindex_stale(self, progress=None) -> list[IngestReport]:
        """Re-ingest the stale documents whose files still exist."""
        paths = [Path(doc["path"]) for doc in self.stale_documents() if Path(doc["path"]).is_file()]
        return self.ingest(paths, progress) if paths else []

    # ------------------------------------------------------------------ query
    def prepare(self, question: str, mode: str | None = None, use_sql: bool | None = None) -> Prepared:
        """Everything before generation: routing, SQL, retrieval and prompt assembly."""
        question = question.strip()
        recorder = Recorder("query", self.cfg.metrics.sample_interval_ms)
        llm = self.llm
        tables = self.store.list_xl_tables()
        with recorder.stage("route") as info:
            route = decide_route(question, tables, llm if self.cfg.router.use_llm else None)
            info["route"] = route.route

        sql = None
        sql_enabled = self.cfg.sql.enabled if use_sql is None else use_sql
        if route.route in ("table", "hybrid") and sql_enabled and llm is not None:
            with recorder.stage("sql") as info:
                sql = answer_with_sql(question, self.store, self.retriever, llm, self.cfg.sql)
                if sql is not None:
                    info.update(ok=sql.ok, attempts=sql.attempts, sql=sql.sql, error=sql.error)

        k = self.cfg.context_chunks  # never fewer than MIN_CONTEXT_CHUNKS, whatever the route
        with recorder.stage("retrieve") as info:
            hits = self.retriever.search(question, mode=mode, k=k) if self.store.count_chunks() else []
            info["n_hits"] = len(hits)

        with recorder.stage("context") as info:
            sources, messages = self._build_context(question, hits, sql, llm)
            info["n_sources"] = len(sources)
            info["n_trimmed"] = sum(source.trimmed for source in sources)
        return Prepared(question, route, hits, sql, sources, messages, recorder)

    def _build_context(self, question: str, hits: list[Hit], sql: SqlResult | None, llm):
        count = llm.count_tokens if llm is not None else (lambda text: len(text) // 3)
        budget = (self.cfg.llm.n_ctx - self.cfg.llm.max_tokens - 96 - count(SYSTEM_PROMPT) - count(question)
                  - count(ANSWER_REMINDER))
        candidates: list[Source] = []
        if sql is not None and sql.ok:
            used = sql.used_tables()
            origin = "; ".join(f"«{t['title']}» ({t['doc_name']}, hoja {t['sheet']})" for t in used)
            sheets = ", ".join(dict.fromkeys(t["sheet"] for t in used))
            candidates.append(Source("", "sql", used[0]["doc_name"] if used else "",
                                     f"{sheets} · Resultado SQL" if sheets else "Resultado SQL",
                                     f"Resultado SQL: dato exacto calculado sobre la tabla {origin}.\n"
                                     f"Consulta ejecutada: {sql.sql}\nResultado: {sql.as_markdown()}", via="sql"))
        for hit in hits:
            candidates.append(Source("", hit.kind, hit.doc_name, hit.locator,
                                     (f"Sección: {hit.context}\n" if hit.context and hit.kind in ("text", "table") else "")
                                     + hit.text, via=hit.via, chunk_id=hit.chunk_id, score=hit.score))
        sources: list[Source] = []
        blocks: list[str] = []
        for source in candidates:
            tag = f"S{len(sources) + 1}"
            head = f"[{tag}] {source.doc_name} · {source.locator}\n"
            block = head + source.text
            cost = count(block) + 4
            if cost > budget:
                # Out of room: keep the start of the passage rather than dropping the source.
                room = budget - count(head) - 12
                if room < _MIN_TRIMMED_TOKENS:
                    continue
                source.text = self._trim(source.text, room, count)
                source.trimmed = True
                block = head + source.text
                cost = count(block) + 4
            budget -= cost
            source.tag = tag
            sources.append(source)
            blocks.append(block)
        user = "CONTEXTO\n" + "\n\n".join(blocks) + f"\n\nPREGUNTA: {question}\n\n{ANSWER_REMINDER}"
        return sources, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

    @staticmethod
    def _trim(text: str, room: int, count: Callable[[str], int]) -> str:
        """Cut `text` at a word boundary so that it costs at most `room` tokens."""
        for _ in range(6):
            size = count(text)
            if size <= room:
                break
            text = text[: max(1, int(len(text) * room / size * 0.95))].rsplit(" ", 1)[0]
        return text.rstrip() + " […]"

    def generate(self, prepared: Prepared, should_stop: Callable[[], bool] | None = None) -> Iterator[str]:
        """Stream the answer. When exhausted, prepared.answer holds the full result.

        `should_stop` is polled after every piece; when it returns True the
        inference ends and the partial answer is kept (answer.stopped is set).
        Closing the generator early has the same effect.
        """
        recorder = prepared.recorder
        llm = self.llm
        answer = Answer(prepared.question, route=prepared.route.route, route_reason=prepared.route.reason,
                        sources=prepared.sources, sql=prepared.sql)
        generation: dict = {}
        pieces: list[str] = []
        try:
            if not prepared.sources:
                answer.text, answer.mode, answer.abstained = NOT_FOUND, "empty", True
                yield answer.text
            elif llm is None:
                answer.mode = "extractive"
                answer.text = self._extractive(prepared.sources)
                yield answer.text
            else:
                with recorder.stage("generate") as info:
                    stream = llm.stream(prepared.messages, self.cfg.llm.max_tokens, self.cfg.llm.temperature)
                    try:
                        for piece in stream:
                            pieces.append(piece)
                            yield piece
                            if should_stop is not None and should_stop():
                                answer.stopped = True
                                break
                    finally:
                        stream.close()
                        last = llm.last
                        generation.update(prompt_tokens=last.prompt_tokens, completion_tokens=last.completion_tokens,
                                          ttft_s=round(last.ttft_s, 3), tokens_per_s=round(last.tokens_per_s, 2))
                        info.update(generation)
        finally:
            if pieces:
                answer.text = drop_echoed_refusal("".join(pieces).strip())
                answer.abstained = is_abstention(answer.text)
                if answer.abstained and "\n" not in answer.text and not answer.stopped:
                    answer.text = NOT_FOUND  # one-line refusal in the model's own words: show the fixed sentence
            valid = {s.tag for s in answer.sources}
            tags = re.findall(r"S\d+", " ".join(m.group(1) for m in _TAG_GROUP_RE.finditer(answer.text)))
            answer.cited = [t for t in dict.fromkeys(tags) if t in valid]
            answer.metrics = {**recorder.summary(), **generation, "model": getattr(llm, "name", "none")}
            if hasattr(llm, "runtime_info"):
                answer.metrics["runtime"] = llm.runtime_info()
            if self.cfg.metrics.persist:
                self.store.save_metrics(recorder.run_id, "query", recorder.records)
            prepared.answer = answer

    @staticmethod
    def _extractive(sources: list[Source]) -> str:
        lines = ["Modo extractivo (no hay un modelo de lenguaje cargado). Pasajes más relevantes:"]
        for source in sources[:4]:
            snippet = re.sub(r"\s+", " ", source.text)[:420]
            lines.append(f"[{source.tag}] {source.doc_name} · {source.locator}: {snippet}")
        return "\n\n".join(lines)

    def ask(self, question: str, mode: str | None = None, use_sql: bool | None = None) -> Answer:
        prepared = self.prepare(question, mode, use_sql)
        for _ in self.generate(prepared):
            pass
        return prepared.answer
