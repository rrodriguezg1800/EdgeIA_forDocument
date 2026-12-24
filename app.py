"""EdgeDoc Review — native desktop interface (PySide6, Qt Widgets).

Start it with:  python run_app.py

There is no web server and no browser: the window talks to the RAG pipeline
in-process. All heavy work (loading the models, indexing, retrieval and
inference) runs on one background thread, so the window never freezes. The
language model and the embedding model are loaded once at start-up and stay
in memory until the window closes.
"""
from __future__ import annotations

import html
import math
import os
import sys
import threading
import time
from pathlib import Path

import psutil
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QGuiApplication, QKeyEvent, QPalette
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy, QSplitter, QTextBrowser, QToolButton,
                               QVBoxLayout, QWidget)

from edgedoc import __version__, netguard
from edgedoc.config import Config, cloud_sync_warning, load_config
from edgedoc.ingest import SUPPORTED_SUFFIXES
from edgedoc.rag import RagPipeline, expand_citations
from edgedoc.retrieval import MODES

MODE_LABELS = {
    "hybrid+entity": "Híbrida + enlaces entre documentos",
    "hybrid": "Híbrida (vectores + palabras clave)",
    "dense": "Solo vectores",
    "bm25": "Solo palabras clave",
}
ROUTE_LABELS = {"text": "texto", "table": "tabla", "hybrid": "texto + tabla"}

LIGHT = {"window": "#f3f4f7", "sidebar": "#e9ecf1", "panel": "#ffffff", "border": "#d3d8e0", "text": "#1b2230",
         "muted": "#5b6677", "accent": "#1d5fc2", "accent_hover": "#174fa3", "on_accent": "#ffffff",
         "user": "#dce8fb", "assistant": "#ffffff", "hover": "#dfe4ec", "ok": "#1b7443", "warn": "#9a5800",
         "error": "#b3261e", "link": "#1d5fc2"}
DARK = {"window": "#15171c", "sidebar": "#1a1d23", "panel": "#20242c", "border": "#343a46", "text": "#e5e8ee",
        "muted": "#9aa4b3", "accent": "#5a9af0", "accent_hover": "#7aaef4", "on_accent": "#0e1218",
        "user": "#243b5e", "assistant": "#20242c", "hover": "#2a2f3a", "ok": "#62c68d", "warn": "#e2a54b",
        "error": "#f28b82", "link": "#8ab8f7"}

STYLE = """
QMainWindow, QWidget#chatArea {{ background: {window}; }}
QWidget {{ color: {text}; font-size: 10pt; }}
QFrame#sidebar {{ background: {sidebar}; border-right: 1px solid {border}; }}
QLabel#appTitle {{ font-size: 15pt; font-weight: 600; }}
QLabel#section {{ color: {muted}; font-size: 8pt; font-weight: 600; letter-spacing: 1px; }}
QLabel#muted, QLabel#meta {{ color: {muted}; font-size: 9pt; }}
QLabel#empty {{ color: {muted}; font-size: 11pt; }}
QLabel#notice {{ color: {warn}; font-size: 9pt; }}
QPushButton {{ background: {panel}; border: 1px solid {border}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ background: {hover}; }}
QPushButton:disabled {{ color: {muted}; }}
QPushButton#primary {{ background: {accent}; color: {on_accent}; border: 1px solid {accent}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {accent_hover}; }}
QPushButton#primary:disabled {{ background: {border}; border-color: {border}; color: {muted}; }}
QToolButton#toggle {{ border: none; color: {link}; font-size: 9pt; padding: 2px 0; }}
QListWidget {{ background: {panel}; border: 1px solid {border}; border-radius: 6px; outline: none; }}
QListWidget::item {{ padding: 6px 8px; border-bottom: 1px solid {border}; }}
QListWidget::item:selected {{ background: {user}; color: {text}; }}
QComboBox, QPlainTextEdit {{ background: {panel}; border: 1px solid {border}; border-radius: 6px; padding: 5px 8px; }}
QComboBox QAbstractItemView {{ background: {panel}; selection-background-color: {user}; selection-color: {text}; }}
QPlainTextEdit:focus, QComboBox:focus {{ border: 1px solid {accent}; }}
QFrame#userBubble {{ background: {user}; border-radius: 10px; }}
QFrame#assistantBubble {{ background: {assistant}; border: 1px solid {border}; border-radius: 10px; }}
QFrame#errorBubble {{ background: {assistant}; border: 1px solid {error}; border-radius: 10px; }}
QTextBrowser {{ background: transparent; border: none; }}
QScrollArea {{ border: none; background: {window}; }}
QProgressBar {{ background: {panel}; border: 1px solid {border}; border-radius: 4px; max-height: 6px; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 3px; }}
QStatusBar {{ background: {sidebar}; border-top: 1px solid {border}; }}
QStatusBar QLabel {{ color: {muted}; font-size: 9pt; padding: 0 8px; }}
QStatusBar::item {{ border: none; }}
QSplitter::handle {{ background: {border}; width: 1px; }}
"""


def pick_theme(app: QApplication) -> dict:
    """Follow the system's light or dark setting, with explicit colours for every surface."""
    dark = QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
    theme = DARK if dark else LIGHT
    app.setStyle("Fusion")
    palette = QPalette()
    roles = {QPalette.ColorRole.Window: "window", QPalette.ColorRole.Base: "panel", QPalette.ColorRole.AlternateBase: "sidebar",
             QPalette.ColorRole.Text: "text", QPalette.ColorRole.WindowText: "text", QPalette.ColorRole.ButtonText: "text",
             QPalette.ColorRole.Button: "panel", QPalette.ColorRole.ToolTipBase: "panel", QPalette.ColorRole.ToolTipText: "text",
             QPalette.ColorRole.Highlight: "accent", QPalette.ColorRole.HighlightedText: "on_accent", QPalette.ColorRole.Link: "link",
             QPalette.ColorRole.PlaceholderText: "muted"}
    for role, key in roles.items():
        palette.setColor(role, QColor(theme[key]))
    app.setPalette(palette)
    app.setStyleSheet(STYLE.format(**theme))
    return theme


def expand_paths(paths: list[str]) -> tuple[list[str], int]:
    """Supported files among `paths` (folders are walked). Returns (files, number skipped)."""
    files: list[str] = []
    skipped = 0
    for raw in paths:
        path = Path(raw)
        candidates = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        for candidate in candidates:
            if candidate.name.startswith("~$"):
                continue
            if candidate.suffix.lower() in SUPPORTED_SUFFIXES:
                files.append(str(candidate))
            else:
                skipped += 1
    return list(dict.fromkeys(files)), skipped


def _md_escape(text: str) -> str:
    return "".join("\\" + ch if ch in "\\[]*_`<" else ch for ch in text)


def answer_markdown(text: str, sources: list) -> str:
    """Model output with every source tag shown as a clickable [Document / Sheet] reference."""
    return expand_citations(text, sources, lambda tag, reference: f"[\\[{_md_escape(reference)}\\]](#{tag})")


# ----------------------------------------------------------------- engine
class Engine(QObject):
    """Owns the RAG pipeline. Lives on a background thread; every slot runs there, one at a time."""

    state = Signal(str, bool)  # message, busy
    ready = Signal(dict)  # description of the loaded models
    documents = Signal(list, dict, int)  # documents, index statistics, stale documents
    progress = Signal(str)
    ingested = Signal(list)  # list[IngestReport]
    prepared = Signal(object)  # Prepared: retrieval is done, generation starts
    token = Signal(str)
    answered = Signal(object)  # Answer
    failed = Signal(str)

    def __init__(self, cfg: Config, pipeline_factory=None) -> None:
        super().__init__()
        self.cfg = cfg
        self._factory = pipeline_factory or (lambda: RagPipeline(cfg))
        self._stop = threading.Event()
        self.pipeline: RagPipeline | None = None

    def stop(self) -> None:
        """Ask the running inference to end. Safe to call from any thread."""
        self._stop.set()

    def _publish_documents(self) -> None:
        store = self.pipeline.store
        self.documents.emit(store.list_documents(), store.stats(), len(self.pipeline.stale_documents()))

    @Slot()
    def start(self) -> None:
        try:
            self.state.emit("Abriendo el índice local…", True)
            self.pipeline = self._factory()
            self._publish_documents()
            self.state.emit("Cargando el modelo de embeddings…", True)
            embedder = self.pipeline.embedder
            self.state.emit("Cargando el modelo de lenguaje…", True)
            llm = self.pipeline.llm  # loaded here once; every later call reuses the same object
            info = {"embedder": embedder.name, "llm": getattr(llm, "name", ""), "llm_error": self.pipeline.llm_error,
                    "runtime": llm.runtime_info() if hasattr(llm, "runtime_info") else {}}
            self.ready.emit(info)
            self.state.emit("Listo", False)
        except Exception as exc:
            self.failed.emit(f"No se pudo iniciar el motor local: {exc}")
            self.state.emit("Error al iniciar", False)

    def _run(self, label: str, work) -> None:
        if self.pipeline is None:
            self.failed.emit("El motor local no está disponible.")
            return
        try:
            self.state.emit(label, True)
            work()
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self._publish_documents()
            self.state.emit("Listo", False)

    @Slot(list)
    def ingest(self, paths: list) -> None:
        self._run("Indexando documentos…", lambda: self.ingested.emit(
            self.pipeline.ingest([Path(p) for p in paths], progress=self.progress.emit)))

    @Slot()
    def reindex(self) -> None:
        self._run("Reindexando documentos…",
                  lambda: self.ingested.emit(self.pipeline.reindex_stale(progress=self.progress.emit)))

    @Slot(int)
    def remove(self, doc_id: int) -> None:
        self._run("Quitando el documento…", lambda: self.pipeline.remove(doc_id))

    @Slot()
    def reset(self) -> None:
        self._run("Vaciando el índice…", lambda: self.pipeline.store.reset())

    @Slot(str, str, bool)
    def ask(self, question: str, mode: str, use_sql: bool) -> None:
        def work() -> None:
            self._stop.clear()
            prepared = self.pipeline.prepare(question, mode=mode, use_sql=use_sql)
            self.prepared.emit(prepared)
            self.state.emit("Generando la respuesta…", True)
            for piece in self.pipeline.generate(prepared, should_stop=self._stop.is_set):
                self.token.emit(piece)
            self.answered.emit(prepared.answer)

        self._run("Buscando en los documentos…", work)


# ---------------------------------------------------------------- widgets
class RichText(QTextBrowser):
    """Read-only rich text that is exactly as tall as its content (the chat scrolls, not the bubble)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setOpenLinks(False)
        self.viewport().setAutoFillBackground(False)
        self.document().setDocumentMargin(2)
        self.document().documentLayout().documentSizeChanged.connect(self._fit)
        self._fit()

    def _fit(self, *_args) -> None:
        height = max(18, math.ceil(self.document().size().height()) + 4)
        if height != self.height():
            self.setFixedHeight(height)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def wheelEvent(self, event) -> None:
        event.ignore()  # let the chat scroll


class QuestionInput(QPlainTextEdit):
    submitted = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
            return
        super().keyPressEvent(event)


class MessageView(QFrame):
    """One chat bubble. An assistant bubble also shows metrics and a collapsible list of sources."""

    def __init__(self, role: str, text: str = "") -> None:
        super().__init__()
        self.role = role
        self.raw = text
        self.sources: list = []
        self.setObjectName({"user": "userBubble", "error": "errorBubble"}.get(role, "assistantBubble"))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(4)
        self.body = RichText()
        layout.addWidget(self.body)
        self.meta = QLabel(objectName="meta")
        self.meta.setWordWrap(True)
        self.meta.hide()
        layout.addWidget(self.meta)
        self.toggle = QToolButton(objectName="toggle")
        self.toggle.setCheckable(True)
        self.toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle.toggled.connect(self._show_details)
        self.toggle.hide()
        layout.addWidget(self.toggle, alignment=Qt.AlignmentFlag.AlignLeft)
        self.details = RichText()
        self.details.hide()
        layout.addWidget(self.details)
        self.body.anchorClicked.connect(lambda _url: self.toggle.setChecked(True))
        if role == "assistant":
            self.body.setPlainText("Buscando en los documentos…")
        else:
            self.body.setPlainText(text)

    def set_sources(self, sources: list) -> None:
        self.sources = sources

    def set_text(self, text: str) -> None:
        self.raw = text
        self.body.setMarkdown(answer_markdown(text, self.sources))

    def _show_details(self, shown: bool) -> None:
        self.details.setVisible(shown)
        self.toggle.setText(self._toggle_label + (" ▾" if shown else " ▸"))

    def finish(self, answer) -> None:
        self.sources = answer.sources
        self.set_text(answer.text or "(sin respuesta)")
        metrics = answer.metrics
        parts = [f"Ruta: {ROUTE_LABELS.get(answer.route, answer.route)}", f"{metrics.get('total_s', 0):.1f} s"]
        if metrics.get("tokens_per_s"):
            parts += [f"primer token a los {metrics['ttft_s']:.1f} s", f"{metrics['tokens_per_s']:.1f} tokens/s"]
        parts.append(f"memoria pico {metrics.get('rss_peak_mb', 0) / 1024:.2f} GB")
        if answer.mode == "extractive":
            parts.append("modo extractivo (sin modelo de lenguaje)")
        if answer.stopped:
            parts.append("detenida por el usuario")
        self.meta.setText(" · ".join(parts))
        self.meta.show()
        if answer.sources or answer.sql is not None:
            self._toggle_label = f"Fuentes ({len(answer.sources)})"
            self.details.setHtml(self._details_html(answer))
            self.toggle.show()
            self._show_details(False)

    @staticmethod
    def _details_html(answer) -> str:
        rows = []
        if answer.sql is not None:
            title = "Consulta SQL sobre las tablas de Excel" + ("" if answer.sql.ok else " (falló)")
            rows.append(f"<p><b>{title}</b><br><code>{html.escape(answer.sql.sql or '(sin consulta)')}</code>"
                        + (f"<br><i>{html.escape(answer.sql.error)}</i>" if answer.sql.error else "") + "</p>")
        for source in answer.sources:
            cited = " — <b>citada</b>" if source.tag in answer.cited else ""
            snippet = html.escape(source.text[:700] + ("…" if len(source.text) > 700 else "")).replace("\n", "<br>")
            note = " · recortada para caber en el contexto" if source.trimmed else ""
            rows.append(f"<p><b>[{source.tag}] {html.escape(source.citation)}</b>{cited}<br>"
                        f"<span style='font-size:9pt'><i>Recuperada por: {html.escape(source.via)}{note}</i><br>"
                        f"{snippet}</span></p>")
        return "".join(rows)


# ------------------------------------------------------------ main window
class MainWindow(QMainWindow):
    request_ingest = Signal(list)
    request_reindex = Signal()
    request_remove = Signal(int)
    request_reset = Signal()
    request_ask = Signal(str, str, bool)

    def __init__(self, cfg: Config, pipeline_factory=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.setWindowTitle("EdgeDoc Review — revisión local de documentos")
        self.resize(1180, 760)
        self.setAcceptDrops(True)
        self.busy = True
        self.generating = False
        self.models_ready = False
        self.current: MessageView | None = None
        self.views: list[MessageView] = []
        self.stream_text = ""
        self.inference_started = 0.0
        self.last_latency = ""
        self._process = psutil.Process(os.getpid())
        self._process.cpu_percent(None)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_sidebar())
        splitter.addWidget(self._build_chat())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([330, 850])
        splitter.setChildrenCollapsible(False)
        self.setCentralWidget(splitter)
        self._build_status_bar()

        self._owns_pipeline = pipeline_factory is None
        self.worker_thread = QThread(self)
        self.engine = Engine(cfg, pipeline_factory)
        self.engine.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self.engine.start)
        self.request_ingest.connect(self.engine.ingest)
        self.request_reindex.connect(self.engine.reindex)
        self.request_remove.connect(self.engine.remove)
        self.request_reset.connect(self.engine.reset)
        self.request_ask.connect(self.engine.ask)
        self.engine.state.connect(self._on_state)
        self.engine.ready.connect(self._on_ready)
        self.engine.documents.connect(self._on_documents)
        self.engine.progress.connect(self.progress_label.setText)
        self.engine.ingested.connect(self._on_ingested)
        self.engine.prepared.connect(self._on_prepared)
        self.engine.token.connect(self._on_token)
        self.engine.answered.connect(self._on_answered)
        self.engine.failed.connect(self._on_failed)
        self.worker_thread.start()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh_status)
        self.timer.start(1000)
        self._ticks = 0
        self._refresh_status()
        self._update_controls()

    # ------------------------------------------------------------ layout
    def _build_sidebar(self) -> QWidget:
        side = QFrame(objectName="sidebar")
        side.setMinimumWidth(290)
        side.setMaximumWidth(460)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(16, 16, 16, 12)
        layout.setSpacing(8)
        layout.addWidget(QLabel("EdgeDoc Review", objectName="appTitle"))
        layout.addWidget(QLabel(f"Versión {__version__} · todo se procesa en este equipo", objectName="muted"))

        layout.addSpacing(8)
        layout.addWidget(QLabel("DOCUMENTOS", objectName="section"))
        row = QHBoxLayout()
        self.add_files_button = QPushButton("Agregar archivos…", objectName="primary")
        self.add_files_button.setToolTip("PDF, Word (.docx), Excel (.xlsx, .xlsm), CSV, texto o Markdown")
        self.add_files_button.clicked.connect(self._choose_files)
        self.add_folder_button = QPushButton("Carpeta…")
        self.add_folder_button.setToolTip("Indexar todos los archivos soportados de una carpeta")
        self.add_folder_button.clicked.connect(self._choose_folder)
        row.addWidget(self.add_files_button, 1)
        row.addWidget(self.add_folder_button)
        layout.addLayout(row)
        hint = QLabel("También puede arrastrar archivos a la ventana.", objectName="muted")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.doc_list = QListWidget()
        self.doc_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.doc_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.doc_list.setMinimumHeight(170)
        self.doc_list.itemSelectionChanged.connect(self._update_controls)
        layout.addWidget(self.doc_list, 1)
        row = QHBoxLayout()
        self.remove_button = QPushButton("Quitar seleccionado")
        self.remove_button.clicked.connect(self._remove_selected)
        self.reset_button = QPushButton("Vaciar índice")
        self.reset_button.clicked.connect(self._confirm_reset)
        row.addWidget(self.remove_button, 1)
        row.addWidget(self.reset_button)
        layout.addLayout(row)

        self.stale_label = QLabel(objectName="notice")
        self.stale_label.setWordWrap(True)
        self.stale_label.hide()
        layout.addWidget(self.stale_label)
        self.reindex_button = QPushButton("Reindexar con la configuración actual")
        self.reindex_button.clicked.connect(lambda: self.request_reindex.emit())
        self.reindex_button.hide()
        layout.addWidget(self.reindex_button)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)
        self.progress_label = QLabel(objectName="muted")
        self.progress_label.setWordWrap(True)
        self.progress_label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.progress_label)
        self.stats_label = QLabel(objectName="muted")
        self.stats_label.setWordWrap(True)
        layout.addWidget(self.stats_label)

        layout.addSpacing(8)
        layout.addWidget(QLabel("CONSULTA", objectName="section"))
        self.mode_combo = QComboBox()
        for mode in MODES:
            self.mode_combo.addItem(MODE_LABELS.get(mode, mode), mode)
        self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(self.cfg.retrieval.mode)))
        self.mode_combo.setToolTip("Cómo se buscan los pasajes que recibe el modelo de lenguaje")
        layout.addWidget(self.mode_combo)
        self.sql_check = QCheckBox("Consultar tablas de Excel con SQL")
        self.sql_check.setChecked(self.cfg.sql.enabled)
        layout.addWidget(self.sql_check)
        self.clear_button = QPushButton("Nueva conversación")
        self.clear_button.clicked.connect(self._clear_chat)
        layout.addWidget(self.clear_button)

        layout.addSpacing(8)
        layout.addWidget(QLabel("MOTOR LOCAL", objectName="section"))
        self.engine_label = QLabel("Cargando modelos…", objectName="muted")
        self.engine_label.setWordWrap(True)
        layout.addWidget(self.engine_label)
        self.sync_label = QLabel(objectName="notice")
        self.sync_label.setWordWrap(True)
        if cloud_sync_warning(self.cfg.home):
            self.sync_label.setText("La carpeta de datos está dentro de una carpeta sincronizada con la nube. "
                                    "Cambie paths.home en config.toml.")
        else:
            self.sync_label.hide()
        layout.addWidget(self.sync_label)
        return side

    def _build_chat(self) -> QWidget:
        panel = QWidget(objectName="chatArea")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        holder = QWidget(objectName="chatArea")
        self.messages = QVBoxLayout(holder)
        self.messages.setContentsMargins(24, 20, 24, 12)
        self.messages.setSpacing(12)
        self.empty_label = QLabel("Agregue documentos en el panel izquierdo y haga una pregunta.\n"
                                  "Las respuestas se generan en este equipo, únicamente a partir de esos documentos.",
                                  objectName="empty")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.setMinimumHeight(280)
        self.messages.addWidget(self.empty_label)
        self.messages.addStretch(1)
        self.scroll.setWidget(holder)
        self._stick = True
        bar = self.scroll.verticalScrollBar()
        bar.valueChanged.connect(lambda value: setattr(self, "_stick", value >= bar.maximum() - 40))
        bar.rangeChanged.connect(lambda _low, high: bar.setValue(high) if self._stick else None)
        layout.addWidget(self.scroll, 1)

        composer = QFrame()
        row = QHBoxLayout(composer)
        row.setContentsMargins(24, 8, 24, 14)
        row.setSpacing(10)
        self.input = QuestionInput()
        self.input.setPlaceholderText("Escriba una pregunta sobre los documentos (Intro para enviar, Mayús+Intro para "
                                      "una línea nueva)")
        self.input.setFixedHeight(68)
        self.input.submitted.connect(self._send)
        row.addWidget(self.input, 1)
        self.send_button = QPushButton("Enviar", objectName="primary")
        self.send_button.setFixedSize(96, 40)
        self.send_button.clicked.connect(self._send_or_stop)
        row.addWidget(self.send_button, 0, Qt.AlignmentFlag.AlignBottom)
        layout.addWidget(composer)
        return panel

    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        bar.setSizeGripEnabled(False)
        self.state_label = QLabel("Iniciando…")
        bar.addWidget(self.state_label, 1)
        self.latency_label = QLabel("Inferencia: —")
        self.latency_label.setToolTip("Latencia de la última respuesta: tiempo total, tiempo hasta el primer token "
                                      "y velocidad de generación")
        self.memory_label = QLabel()
        self.memory_label.setToolTip("Memoria residente de este proceso (incluye el modelo cargado) y uso de RAM "
                                     "del sistema")
        self.cpu_label = QLabel()
        self.cpu_label.setToolTip("Uso de CPU de este proceso respecto del total del equipo")
        self.network_label = QLabel()
        for label in (self.latency_label, self.memory_label, self.cpu_label, self.network_label):
            bar.addPermanentWidget(label)

    # ------------------------------------------------------------- status
    def _refresh_status(self) -> None:
        rss = self._process.memory_info().rss / 2**30
        self.memory_label.setText(f"RAM del proceso: {rss:.2f} GB · sistema {psutil.virtual_memory().percent:.0f} %")
        cpu = self._process.cpu_percent(None) / (psutil.cpu_count(logical=True) or 1)
        self.cpu_label.setText(f"CPU: {cpu:.0f} %")
        if self.generating or (self.busy and self.inference_started):
            self.latency_label.setText(f"Inferencia: {time.perf_counter() - self.inference_started:.0f} s…")
        if self._ticks % 5 == 0:
            self._refresh_network()
        self._ticks += 1

    def _refresh_network(self) -> None:
        try:
            sockets = netguard.open_sockets()
        except Exception:
            sockets = []
        blocked = len(netguard.violations())
        if not netguard.is_active():
            text = "Red: guardia desactivada"
        elif sockets:
            text = f"Red: {len(sockets)} conexión(es) abiertas"
        else:
            text = "Red: bloqueada · 0 puertos abiertos"
        if blocked:
            text += f" · {blocked} intento(s) bloqueado(s)"
        self.network_label.setText(text)
        self.network_label.setToolTip("\n".join(sockets + netguard.violations()) or
                                      "Este proceso no tiene ningún socket de red abierto.")

    def _update_controls(self) -> None:
        idle = not self.busy
        for widget in (self.add_files_button, self.add_folder_button, self.reset_button, self.reindex_button,
                       self.clear_button):
            widget.setEnabled(idle)
        self.remove_button.setEnabled(idle and bool(self.doc_list.selectedItems()))
        self.send_button.setText("Detener" if self.generating else "Enviar")
        self.send_button.setEnabled(self.generating or (idle and self.models_ready))

    # ------------------------------------------------------ engine events
    def _on_state(self, message: str, busy: bool) -> None:
        self.busy = busy
        self.state_label.setText(message)
        self.progress_bar.setVisible(busy and not self.generating and self.inference_started == 0.0)
        self._update_controls()

    def _on_ready(self, info: dict) -> None:
        self.models_ready = True
        runtime = info.get("runtime") or {}
        lines = [f"Modelo de lenguaje: {info['llm'] or 'no disponible (modo extractivo)'}",
                 f"Embeddings: {info['embedder']}"]
        if runtime:
            flash = "atención flash" if runtime["flash_attn"] else "sin atención flash"
            lines.append(f"{runtime['threads']} de {runtime['physical_cores']} núcleos · contexto de "
                         f"{runtime['n_ctx']} tokens · caché KV {runtime['kv_cache_type']} · {flash}")
        if info.get("llm_error"):
            lines.append(f"No se pudo cargar el modelo de lenguaje: {info['llm_error']}")
        lines += [f"Aviso: {problem}" for problem in self.cfg.problems()]
        self.engine_label.setText("\n".join(lines))
        self._update_controls()

    def _on_documents(self, documents: list, stats: dict, stale: int) -> None:
        self.doc_list.clear()
        for doc in documents:
            detail = f"{doc['n_chunks']} fragmentos" + (f" · {doc['n_tables']} tablas" if doc["n_tables"] else "")
            item = QListWidgetItem(f"{doc['name']}\n{detail}")
            item.setData(Qt.ItemDataRole.UserRole, doc["id"])
            item.setToolTip(doc["path"])
            self.doc_list.addItem(item)
        self.stats_label.setText(f"{stats['documents']} documentos · {stats['chunks']} fragmentos · "
                                 f"{stats['excel_tables']} tablas · {stats['entities']} entidades enlazadas · "
                                 f"índice de {stats['db_mb']} MB")
        self.stale_label.setVisible(stale > 0)
        self.reindex_button.setVisible(stale > 0)
        if stale:
            self.stale_label.setText(f"{stale} documento(s) se indexaron con otro tamaño de fragmento.")
        self._update_controls()

    def _on_ingested(self, reports: list) -> None:
        """Short summary in the sidebar (problems first); the full per-file log goes in the tooltip."""
        if not reports:
            self.progress_label.setText("No había nada que indexar.")
            self.progress_label.setToolTip("")
            return
        done = [r for r in reports if r.status == "ok"]
        unchanged = sum(r.status == "unchanged" for r in reports)
        summary = f"{len(done)} archivo(s) indexado(s) · {sum(r.n_chunks for r in done)} fragmentos"
        if unchanged:
            summary += f" · {unchanged} sin cambios"
        problems, log = [], []
        for report in reports:
            name = html.escape(report.name)
            if report.status == "error":
                problems.append(f"<b>{name}</b>: {html.escape(report.error)}")
                log.append(f"{report.name}: ERROR — {report.error}")
            else:
                state = "sin cambios" if report.status == "unchanged" else (
                    f"{report.n_chunks} fragmentos, {report.n_tables} tablas, {report.seconds:.1f} s")
                log.append(f"{report.name}: {state}")
                if report.status == "ok" and report.n_chunks == 0:
                    problems.append(f"<b>{name}</b>: sin contenido indexable"
                                    + (f" ({html.escape(report.warnings[0])})" if report.warnings else ""))
            log += [f"    aviso: {note}" for note in report.warnings]
        shown = problems[:3] + ([f"… y {len(problems) - 3} aviso(s) más"] if len(problems) > 3 else [])
        self.progress_label.setText("<br>".join([summary] + shown))
        self.progress_label.setToolTip("\n".join(log))

    def _on_prepared(self, prepared) -> None:
        self.generating = True
        if self.current is not None:
            self.current.set_sources(prepared.sources)
            self.current.body.setPlainText("Generando la respuesta…")
        self._update_controls()

    def _on_token(self, piece: str) -> None:
        self.stream_text += piece
        if self.current is not None:
            self.current.set_text(self.stream_text)

    def _on_answered(self, answer) -> None:
        self.generating = False
        if self.current is not None:
            self.current.finish(answer)
        metrics = answer.metrics
        latency = f"Última respuesta: {metrics.get('total_s', 0):.1f} s"
        if metrics.get("tokens_per_s"):
            latency += f" · primer token {metrics['ttft_s']:.1f} s · {metrics['tokens_per_s']:.1f} tokens/s"
        self.last_latency = latency
        self.latency_label.setText(latency)
        self.inference_started = 0.0
        self.current = None
        self._update_controls()

    def _on_failed(self, message: str) -> None:
        self.generating = False
        self.inference_started = 0.0
        if self.current is not None:  # the failure belongs to the question being answered
            self._drop_message(self.current)
            self.current = None
        self._add_message(MessageView("error", message))
        self.latency_label.setText(self.last_latency or "Inferencia: —")
        self._update_controls()

    # ------------------------------------------------------------ actions
    def add_paths(self, paths: list[str]) -> None:
        files, skipped = expand_paths(paths)
        if not files:
            self.progress_label.setText("No se encontraron archivos de un tipo soportado (PDF, Word, Excel, CSV, "
                                        "texto).")
            return
        note = f" ({skipped} archivo(s) de otro tipo se omitieron)" if skipped else ""
        self.progress_label.setText(f"En cola: {len(files)} archivo(s){note}")
        self.request_ingest.emit(files)

    def _choose_files(self) -> None:
        patterns = " ".join(f"*{suffix}" for suffix in sorted(SUPPORTED_SUFFIXES))
        files, _ = QFileDialog.getOpenFileNames(self, "Agregar documentos", "", f"Documentos ({patterns})")
        if files:
            self.add_paths(files)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Indexar una carpeta")
        if folder:
            self.add_paths([folder])

    def _remove_selected(self) -> None:
        for item in self.doc_list.selectedItems():
            self.request_remove.emit(int(item.data(Qt.ItemDataRole.UserRole)))

    def _confirm_reset(self) -> None:
        answer = QMessageBox.question(self, "Vaciar índice",
                                      "Se quitarán todos los documentos del índice local.\n"
                                      "Los archivos originales no se modifican. ¿Continuar?")
        if answer == QMessageBox.StandardButton.Yes:
            self.request_reset.emit()

    def _send_or_stop(self) -> None:
        if self.generating:
            self.engine.stop()
            self.state_label.setText("Deteniendo…")
        else:
            self._send()

    def _send(self) -> None:
        question = self.input.toPlainText().strip()
        if not question or self.busy or not self.models_ready:
            return
        self.input.clear()
        self.ask(question)

    def ask(self, question: str) -> None:
        self._add_message(MessageView("user", question))
        self.current = MessageView("assistant")
        self._add_message(self.current)
        self.stream_text = ""
        self.inference_started = time.perf_counter()
        self.busy = True
        self._update_controls()
        self.request_ask.emit(question, self.mode_combo.currentData(), self.sql_check.isChecked())

    def _add_message(self, view: MessageView) -> None:
        if self.empty_label is not None:
            self.messages.removeWidget(self.empty_label)
            self.empty_label.deleteLater()
            self.empty_label = None
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        if view.role == "user":
            row.addStretch(1)
            row.addWidget(view, 3)
        else:
            row.addWidget(view, 1)
        view.holder = QWidget()
        view.holder.setLayout(row)
        self.messages.insertWidget(self.messages.count() - 1, view.holder)  # before the trailing stretch
        self.views.append(view)
        self._stick = True

    def _drop_message(self, view: MessageView) -> None:
        if view in self.views:
            self.views.remove(view)
            self.messages.removeWidget(view.holder)
            view.holder.deleteLater()

    def _clear_chat(self) -> None:
        for view in list(self.views):
            self._drop_message(view)
        self.current = None

    # -------------------------------------------------------- drag & drop
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and not self.busy:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.add_paths(paths)

    # -------------------------------------------------------------- close
    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.engine.stop()
        self.worker_thread.quit()
        if not self.worker_thread.wait(20000):
            os._exit(0)  # an inference step that cannot be interrupted is still running
        if self._owns_pipeline and self.engine.pipeline is not None:
            self.engine.pipeline.store.close()
        super().closeEvent(event)


def main(cfg: Config | None = None) -> int:
    cfg = cfg or load_config()
    if cfg.security.netguard:
        netguard.activate()
    cfg.ensure_dirs()
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("EdgeDoc Review")
    pick_theme(app)
    window = MainWindow(cfg)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
