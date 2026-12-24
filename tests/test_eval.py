"""Scoring functions of the evaluation harness."""
import pytest

from edgedoc.rag import Answer, Source
from evaluation.run_eval import (has_number, load_gold, parse_numbers, percentile, retrieval_metrics, score_answer,
                                 summarize)


def test_parse_numbers_handles_both_conventions():
    assert has_number(parse_numbers("El total es USD 48,000."), 48000)
    assert has_number(parse_numbers("El total es 48.000 dólares"), 48000)
    assert has_number(parse_numbers("Son 299 500 en total"), 299500)
    assert has_number(parse_numbers("una penalidad del 0.5% diario"), 0.5)
    assert has_number(parse_numbers("una penalidad del 0,5 % diario"), 0.5)
    assert not has_number(parse_numbers("según [S1] y [S12]"), 1)


def test_retrieval_metrics():
    relevant = [{"file": "contrato", "contains": ["penalidad"]}, {"file": "proyectos", "contains": ["Proyecto Alfa"]}]
    ranked = [("politica.pdf", "nada"), ("contrato_x.docx", "La penalidad es 0.5%"),
              ("proyectos_2024.xlsx", "fila: Proyecto Alfa")]
    metrics = retrieval_metrics(ranked, relevant)
    assert metrics["hit"] == 1.0 and metrics["recall"] == 1.0 and metrics["mrr"] == 0.5
    assert 0 < metrics["ndcg"] < 1
    assert retrieval_metrics(ranked[:1], relevant) == {"hit": 0.0, "recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    assert retrieval_metrics(ranked, []) == {}


def answer(text, cited=("S1",), abstained=False):
    sources = [Source("S1", "text", "contrato_servicios.docx", "p. 1", "La penalidad es 0.5% hasta 10% del precio"),
               Source("S2", "text", "politica.pdf", "p. 2", "Reportar en 24 horas")]
    return Answer("q", text=text, sources=sources, cited=list(cited), abstained=abstained)


def test_score_answer():
    item = {"question": "q", "relevant": [{"file": "contrato", "contains": ["penalidad"]}],
            "answer_contains": [["0.5", "0,5"], ["10"]]}
    good = score_answer(answer("La penalidad es de 0,5% diario con tope del 10% [S1]."), item)
    assert good["correct"] and good["citation_precision"] == 1.0 and good["numeric_groundedness"] == 1.0
    partial = score_answer(answer("La penalidad es de 0.5% diario [S2].", cited=("S2",)), item)
    assert not partial["correct"] and partial["citation_precision"] == 0.0
    invented = score_answer(answer("La penalidad es 0.5% hasta 10%, unos 7300 dólares [S1]."), item)
    assert invented["correct"] and invented["numeric_groundedness"] == pytest.approx(2 / 3)


def test_unanswerable_is_correct_only_when_abstaining():
    item = {"question": "q", "relevant": [], "unanswerable": True}
    assert score_answer(answer("No encontré esa información.", cited=(), abstained=True), item)["correct"]
    assert not score_answer(answer("El salario es 5000 [S1]."), item)["correct"]


def test_summary_and_gold_file():
    rows = [{"type": "text", "correct": True, "recall": 1.0, "total_s": 2.0, "rss_peak_mb": 900.0},
            {"type": "table", "correct": False, "recall": 0.5, "total_s": 4.0, "rss_peak_mb": 1200.0}]
    summary = summarize(rows)
    assert summary["overall"]["answer_accuracy"] == 0.5 and summary["overall"]["rss_peak_mb"] == 1200.0
    assert summary["overall"]["latency_total_p50_s"] == 3.0 and summary["text"]["n"] == 1
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    from pathlib import Path

    gold = load_gold(Path(__file__).resolve().parent.parent / "evaluation" / "gold_sample.jsonl")
    assert len(gold) == 16 and {g["type"] for g in gold} == {"text", "table", "cross", "unanswerable"}


def test_excluded_phrases_fail_a_yes_no_answer():
    item = {"question": "q", "relevant": [], "answer_numbers": [[48000]], "answer_excludes": ["no coincide"]}
    assert score_answer(answer("Sí, ambos son 48,000 USD [S1]."), item)["correct"]
    assert not score_answer(answer("El precio no coincide con el presupuesto de 48,000 USD [S1]."), item)["correct"]
