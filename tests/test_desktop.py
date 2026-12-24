"""The desktop window, driven without a display (Qt's offscreen platform) and without model files."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

import app as desktop  # noqa: E402
from conftest import FakeLLM, make_cfg  # noqa: E402
from edgedoc import netguard  # noqa: E402
from edgedoc.rag import RagPipeline  # noqa: E402


def wait_for(qt_app, condition, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        qt_app.processEvents()
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("the window did not reach the expected state in time")


@pytest.fixture(scope="module")
def qt_app():
    qt_app = QApplication.instance() or QApplication([])
    desktop.pick_theme(qt_app)
    return qt_app


@pytest.fixture()
def window(qt_app, tmp_path):
    cfg = make_cfg(tmp_path)
    fake = FakeLLM(answer="- El incidente se reporta en 24 horas [S1].\n- Aplica a todo el personal [S1].")
    created = []

    def factory():
        created.append(RagPipeline(cfg, llm=fake))
        return created[-1]

    window = desktop.MainWindow(cfg, pipeline_factory=factory)
    window.show()
    wait_for(qt_app, lambda: window.models_ready and not window.busy)
    yield window
    window.close()
    assert not window.worker_thread.isRunning()
    for pipeline in created:
        pipeline.store.close()


def test_ingest_ask_and_status_bar(qt_app, window, corpus):
    assert window.doc_list.count() == 0 and window.send_button.isEnabled()
    assert "fake-llm" in window.engine_label.text()

    window.add_paths([str(path) for path in corpus] + [str(corpus[0].parent / "notas.xyz")])
    wait_for(qt_app, lambda: window.doc_list.count() == 3 and not window.busy)
    assert "fragmentos" in window.progress_label.text() and "3 documentos" in window.stats_label.text()
    assert not window.progress_bar.isVisible() and not window.reindex_button.isVisible()

    window.input.setPlainText("¿En qué plazo se debe reportar un incidente de seguridad?")
    window.send_button.click()
    assert window.busy and not window.add_files_button.isEnabled()
    wait_for(qt_app, lambda: not window.busy and window.current is None)

    user, assistant = window.views
    assert user.role == "user" and "incidente de seguridad" in user.body.toPlainText()
    shown = assistant.body.toPlainText()
    assert "24 horas" in shown and "[S1]" not in shown
    assert "[politica_seguridad_informacion.pdf / p. 2" in shown  # the tag became a document/page reference
    assert assistant.meta.isVisible() and "Ruta: texto" in assistant.meta.text()
    assert assistant.toggle.text().startswith("Fuentes (") and not assistant.details.isVisible()
    assistant.toggle.click()
    assert assistant.details.isVisible() and "citada" in assistant.details.toPlainText()

    window._refresh_status()
    assert window.latency_label.text().startswith("Última respuesta: ") and "tokens/s" in window.latency_label.text()
    assert window.memory_label.text().startswith("RAM del proceso: ") and " GB" in window.memory_label.text()
    assert window.cpu_label.text().startswith("CPU: ")
    assert window.input.toPlainText() == ""

    window.doc_list.setCurrentRow(0)
    assert window.remove_button.isEnabled()
    window.remove_button.click()
    wait_for(qt_app, lambda: window.doc_list.count() == 2 and not window.busy)

    window.clear_button.click()
    assert window.views == []


def test_reindex_button_appears_when_the_chunk_size_changes(qt_app, window, corpus):
    window.add_paths([str(path) for path in corpus])
    wait_for(qt_app, lambda: window.doc_list.count() == 3 and not window.busy)
    assert "3 archivo(s) indexado(s)" in window.progress_label.text()
    assert "contrato_servicios" in window.progress_label.toolTip()
    assert not window.reindex_button.isVisible()

    window.cfg.ingest.chunk_tokens = 300  # the Word and PDF files are now indexed with another chunk size
    window.request_ingest.emit([])
    wait_for(qt_app, lambda: window.reindex_button.isVisible() and not window.busy)
    assert "2 documento(s)" in window.stale_label.text()
    window.reindex_button.click()
    wait_for(qt_app, lambda: not window.reindex_button.isVisible() and not window.busy)
    assert window.doc_list.count() == 3 and "2 archivo(s) indexado(s)" in window.progress_label.text()


def test_window_opens_no_network_endpoint(qt_app, window):
    import sys

    assert netguard.open_sockets() == []
    window._refresh_network()
    assert "conexión" not in window.network_label.text()
    # Qt's networking and web modules are never loaded by the application
    assert not [name for name in sys.modules if name.startswith("PySide6.Qt") and
                name.split(".")[1] in ("QtNetwork", "QtWebSockets", "QtWebEngineCore", "QtWebEngineWidgets")]


def test_failures_are_shown_in_the_chat(qt_app, window):
    window.engine.pipeline.prepare = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("índice dañado"))
    window.ask("¿Algo?")
    wait_for(qt_app, lambda: not window.busy and window.current is None)
    assert [view.role for view in window.views] == ["user", "error"]
    assert "índice dañado" in window.views[-1].body.toPlainText()
    assert window.send_button.text() == "Enviar" and window.send_button.isEnabled()


def test_only_supported_files_are_queued(tmp_path):
    (tmp_path / "sub").mkdir()
    for name in ("a.pdf", "b.DOCX", "sub/c.xlsx", "~$b.docx", "d.exe", "sub/e.png"):
        (tmp_path / name).write_bytes(b"x")
    files, skipped = desktop.expand_paths([str(tmp_path), str(tmp_path / "a.pdf")])
    assert [os.path.basename(f) for f in files] == ["a.pdf", "b.DOCX", "c.xlsx"] and skipped == 2


def test_citation_links_are_safe_markdown():
    from edgedoc.rag import Source

    source = Source("S1", "table_row", "LAB1_datos [v2].xlsx", "Hoja_1!A2:C2", "fila")
    text = desktop.answer_markdown("- Total: 10 [S1]", [source])
    assert text == "- Total: 10 [\\[LAB1\\_datos \\[v2\\].xlsx / Hoja\\_1!A2:C2\\]](#S1)"
