"""Evaluation run: retrieval accuracy, answer quality, latency and memory.

    python -m evaluation.run_eval --sample                       # synthetic corpus + sample gold set
    python -m evaluation.run_eval --gold my_gold.jsonl --corpus C:/docs --modes dense hybrid hybrid+entity
    python -m evaluation.run_eval --sample --no-generate         # retrieval metrics only (no SLM needed)
    python -m evaluation.run_eval --sample --kv-cache f16        # ablation: unquantized attention cache
    python -m evaluation.run_eval --gold evaluation/gold_test_documents.jsonl --corpus Test_Documents/mock

Gold file: one JSON object per line.
    id, type (text | table | cross | unanswerable), question
    relevant:        [{"file": "<part of file name>", "contains": ["text that the passage must contain", ...]}]
    answer_contains: [["alt1", "alt2"], ...]   every group needs one alternative present in the answer
    answer_numbers:  [[48000], [20, 0.2]]      every group needs one number present (0.5 % tolerance)
    answer_excludes: ["no coincide"]           phrases that make the answer wrong (for yes/no questions)

These checks are deliberately simple and therefore lenient: an answer can contain the right number and
still be wrong. Read per_question.csv, and rate a sample by hand, before quoting an accuracy figure.
    unanswerable:    true when the right behaviour is to say the information is not in the documents

Everything runs locally under the network guard. Results go to <home>/results/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

from edgedoc import netguard
from edgedoc.config import load_config
from edgedoc.ingest.entities import norm_text
from edgedoc.metrics import system_info

_NUMBER_RE = re.compile(r"\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d+)?|\d[\d.,]*\d|\d")
_TAG_RE = re.compile(r"\[S\d+\]")


# ------------------------------------------------------------------ scoring
def load_gold(path: Path) -> list[dict]:
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(json.loads(line))
    return items


def is_relevant(doc_name: str, text: str, spec: dict) -> bool:
    if norm_text(spec["file"]) not in norm_text(doc_name):
        return False
    haystack = f" {norm_text(text)} "
    return all(f" {norm_text(needle)} " in haystack for needle in spec.get("contains", []))


def retrieval_metrics(items: list[tuple[str, str]], relevant: list[dict]) -> dict:
    """items: ranked (doc_name, text). Each gold passage counts once (binary gain)."""
    if not relevant:
        return {}
    first_rank: dict[int, int] = {}
    for rank, (doc_name, text) in enumerate(items, 1):
        for index, spec in enumerate(relevant):
            if index not in first_rank and is_relevant(doc_name, text, spec):
                first_rank[index] = rank
                break
    ranks = sorted(first_rank.values())
    dcg = sum(1.0 / math.log2(rank + 1) for rank in ranks)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, len(relevant) + 1))
    return {"hit": 1.0 if ranks else 0.0, "recall": len(ranks) / len(relevant),
            "mrr": 1.0 / ranks[0] if ranks else 0.0, "ndcg": dcg / ideal}


def number_tokens(text: str) -> list[set[float]]:
    """One entry per number written in the text: its value under both the 1,234.5 and 1.234,5 conventions."""
    tokens: list[set[float]] = []
    for raw in _NUMBER_RE.findall(_TAG_RE.sub(" ", text)):
        token = raw.replace("\u00a0", "").replace(" ", "")
        readings: set[float] = set()
        for candidate in (token.replace(",", ""), token.replace(".", "").replace(",", ".")):
            try:
                readings.add(float(candidate))
            except ValueError:
                pass
        if readings:
            tokens.append(readings)
    return tokens


def parse_numbers(text: str) -> set[float]:
    return set().union(*number_tokens(text))


def has_number(numbers: set[float], expected: float) -> bool:
    return any(abs(n - expected) <= max(0.005 * abs(expected), 1e-9) for n in numbers)


def score_answer(answer, item: dict) -> dict:
    text = _TAG_RE.sub(" ", answer.text)
    flat = f" {norm_text(text)} "
    numbers = parse_numbers(text)
    out: dict = {"abstained": answer.abstained}
    if item.get("unanswerable"):
        out["correct"] = answer.abstained
    else:
        checks = [any(f" {norm_text(alt)} " in flat for alt in group) for group in item.get("answer_contains", [])]
        checks += [any(has_number(numbers, n) for n in group) for group in item.get("answer_numbers", [])]
        checks += [f" {norm_text(phrase)} " not in flat for phrase in item.get("answer_excludes", [])]
        out["correct"] = bool(checks) and all(checks) and not answer.abstained
    cited = [s for s in answer.sources if s.tag in answer.cited]
    out["has_citation"] = bool(cited)
    if cited and item.get("relevant"):
        good = sum(1 for s in cited if any(
            is_relevant(s.doc_name, s.text, spec) or (s.kind == "sql" and norm_text(spec["file"]) in norm_text(s.doc_name))
            for spec in item["relevant"]))
        out["citation_precision"] = good / len(cited)
    # Groundedness proxy: share of the numbers in the answer that also appear in the evidence.
    written = number_tokens(text)
    if written and not answer.abstained:
        evidence = parse_numbers(" ".join(s.text for s in answer.sources) + " " + item["question"])
        grounded = sum(any(has_number(evidence, n) for n in readings) for readings in written)
        out["numeric_groundedness"] = grounded / len(written)
    return out


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def mean(values: list) -> float | None:
    values = [float(v) for v in values if v is not None]
    return round(statistics.fmean(values), 4) if values else None


def summarize(rows: list[dict]) -> dict:
    def block(subset: list[dict]) -> dict:
        totals = [r["total_s"] for r in subset if r.get("total_s") is not None]
        return {
            "n": len(subset),
            "answer_accuracy": mean([r.get("correct") for r in subset]),
            "recall_at_ctx": mean([r.get("recall") for r in subset]),
            "hit_rate": mean([r.get("hit") for r in subset]),
            "mrr": mean([r.get("mrr") for r in subset]),
            "ndcg": mean([r.get("ndcg") for r in subset]),
            "recall_at_10": mean([r.get("recall_at_10") for r in subset]),
            "citation_precision": mean([r.get("citation_precision") for r in subset]),
            "numeric_groundedness": mean([r.get("numeric_groundedness") for r in subset]),
            "sql_ok_rate": mean([r.get("sql_ok") for r in subset]),
            "latency_total_p50_s": round(percentile(totals, 0.5), 3),
            "latency_total_p95_s": round(percentile(totals, 0.95), 3),
            "ttft_p50_s": round(percentile([r["ttft_s"] for r in subset if r.get("ttft_s")], 0.5), 3),
            "tokens_per_s": mean([r.get("tokens_per_s") for r in subset if r.get("tokens_per_s")]),
            "retrieve_mean_s": mean([r.get("retrieve_s") for r in subset]),
            "rss_peak_mb": max((r["rss_peak_mb"] for r in subset if r.get("rss_peak_mb")), default=None),
        }

    summary = {"overall": block(rows)}
    for kind in sorted({r["type"] for r in rows}):
        summary[kind] = block([r for r in rows if r["type"] == kind])
    return summary


# --------------------------------------------------------------------- run
def evaluate(pipeline, gold: list[dict], mode: str, generate: bool) -> list[dict]:
    rows = []
    for number, item in enumerate(gold, 1):
        print(f"  [{mode}] {number}/{len(gold)} {item['id']}", flush=True)
        prepared = pipeline.prepare(item["question"], mode=mode)
        row = {"id": item["id"], "type": item.get("type", "text"), "mode": mode, "question": item["question"],
               "route": prepared.route.route, "ctx_size": len(prepared.hits)}
        row.update(retrieval_metrics([(h.doc_name, f"{h.context}\n{h.text}") for h in prepared.hits],
                                     item.get("relevant", [])))
        if item.get("relevant"):
            base = "hybrid" if mode == "hybrid+entity" else mode
            wide = pipeline.retriever.search(item["question"], mode=base, k=10)
            row["recall_at_10"] = retrieval_metrics([(h.doc_name, f"{h.context}\n{h.text}") for h in wide],
                                                    item["relevant"])["recall"]
        if prepared.sql is not None:
            row["sql_ok"] = prepared.sql.ok
            row["sql"] = prepared.sql.sql
        if generate:
            for _ in pipeline.generate(prepared):
                pass
            answer = prepared.answer
            row.update(score_answer(answer, item))
            metrics = answer.metrics
            row.update(answer=answer.text, total_s=metrics["total_s"], ttft_s=metrics.get("ttft_s"),
                       tokens_per_s=metrics.get("tokens_per_s"), prompt_tokens=metrics.get("prompt_tokens"),
                       completion_tokens=metrics.get("completion_tokens"), rss_peak_mb=metrics["rss_peak_mb"],
                       retrieve_s=metrics["stages_s"].get("retrieve"), sql_s=metrics["stages_s"].get("sql"),
                       generate_s=metrics["stages_s"].get("generate"), mode_used=answer.mode)
        else:
            summary = prepared.recorder.summary()
            row.update(total_s=summary["total_s"], retrieve_s=summary["stages_s"].get("retrieve"),
                       rss_peak_mb=summary["rss_peak_mb"])
        rows.append(row)
    return rows


def write_results(out_dir: Path, rows: list[dict], summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out_dir / "per_question.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def print_summary(summary: dict) -> None:
    for mode, blocks in summary["modes"].items():
        print(f"\n== {mode} ==")
        header = f"{'grupo':<14}{'n':>3}{'exact.':>8}{'recall':>8}{'MRR':>7}{'nDCG':>7}{'p50 s':>8}{'p95 s':>8}{'tok/s':>7}"
        print(header)
        for name, b in blocks.items():
            def show(value, width, digits=2):
                return f"{'-':>{width}}" if value is None else f"{value:>{width}.{digits}f}"
            print(f"{name:<14}{b['n']:>3}{show(b['answer_accuracy'], 8)}{show(b['recall_at_ctx'], 8)}"
                  f"{show(b['mrr'], 7)}{show(b['ndcg'], 7)}{show(b['latency_total_p50_s'], 8)}"
                  f"{show(b['latency_total_p95_s'], 8)}{show(b['tokens_per_s'], 7, 1)}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Evaluate retrieval, answers, latency and memory.")
    parser.add_argument("--config")
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--corpus", type=Path, help="folder to ingest before evaluating")
    parser.add_argument("--sample", action="store_true", help="use the synthetic corpus and its gold set")
    parser.add_argument("--db", type=Path, help="index file to use (default: a separate evaluation index)")
    parser.add_argument("--modes", nargs="+", default=["hybrid+entity"],
                        choices=["dense", "bm25", "hybrid", "hybrid+entity"])
    parser.add_argument("--no-generate", action="store_true", help="retrieval metrics only")
    parser.add_argument("--model", help="override llm.model (GGUF file name)")
    parser.add_argument("--n-ctx", type=int)
    parser.add_argument("--gpu-layers", type=int)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--kv-cache", choices=["f16", "q8_0", "q4_0"], help="override llm.kv_cache_type")
    parser.add_argument("--max-tokens", type=int, help="override llm.max_tokens")
    parser.add_argument("--label", default="")
    parser.add_argument("--limit", type=int, help="evaluate only the first N questions")
    parser.add_argument("--out", type=Path, help="output folder")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if cfg.security.netguard:
        netguard.activate()
    cfg.ensure_dirs()
    if args.model:
        cfg.llm.model = args.model
    if args.n_ctx:
        cfg.llm.n_ctx = args.n_ctx
    if args.gpu_layers is not None:
        cfg.llm.n_gpu_layers = args.gpu_layers
    if args.no_think:
        cfg.llm.no_think = True
    if args.kv_cache:
        cfg.llm.kv_cache_type = args.kv_cache
    if args.max_tokens:
        cfg.llm.max_tokens = args.max_tokens
    if args.no_generate:
        cfg.llm.backend = "none"

    from edgedoc.rag import RagPipeline
    from edgedoc.store import Store

    here = Path(__file__).resolve().parent
    gold_path = args.gold or (here / "gold_sample.jsonl" if args.sample else None)
    if gold_path is None:
        parser.error("give --gold, or --sample")
    corpus = args.corpus
    if args.sample:
        from evaluation.sample_corpus import build_corpus

        corpus = cfg.home / "sample_docs"
        build_corpus(corpus)
    db_path = args.db or cfg.home / "db" / ("eval_sample.sqlite" if args.sample else "eval.sqlite")
    store = Store(db_path, cfg.retrieval.vector_backend)
    pipeline = RagPipeline(cfg, store=store)

    if corpus:
        files = sorted(p for p in Path(corpus).rglob("*") if p.is_file() and not p.name.startswith("~$"))
        started = time.perf_counter()
        for report in pipeline.ingest(files):
            print(f"  ingest {report.name}: {report.status} ({report.n_chunks} fragmentos)"
                  + (f" — {report.error}" if report.error else ""))
        print(f"  ingest total: {time.perf_counter() - started:.1f}s; {store.stats()}")

    gold = load_gold(gold_path)[: args.limit]
    generate = not args.no_generate
    if generate and pipeline.llm is None:
        print(f"AVISO: no se pudo cargar el SLM ({pipeline.llm_error or 'backend none'}). "
              "Las respuestas serán extractivas.")
    all_rows: list[dict] = []
    modes: dict = {}
    for mode in args.modes:
        rows = evaluate(pipeline, gold, mode, generate)
        all_rows += rows
        modes[mode] = summarize(rows)

    model_file = cfg.model_path(cfg.llm.model)
    summary = {
        "label": args.label, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "gold": str(gold_path),
        "llm": cfg.llm.model if generate else None,
        "llm_file_mb": round(model_file.stat().st_size / 1024**2) if generate and model_file.is_file() else None,
        "n_ctx": cfg.llm.n_ctx, "n_gpu_layers": cfg.llm.n_gpu_layers, "max_tokens": cfg.llm.max_tokens,
        "runtime": pipeline.llm.runtime_info() if generate and hasattr(pipeline.llm, "runtime_info") else None,
        "chunk_tokens": cfg.ingest.chunk_tokens, "overlap_tokens": cfg.ingest.overlap_tokens,
        "context_chunks": cfg.context_chunks,
        "embedder": pipeline.embedder.name, "index": store.stats(), "system": system_info(),
        "netguard_active": netguard.is_active(), "netguard_violations": netguard.violations(), "modes": modes,
    }
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or cfg.results_dir / f"eval-{stamp}{'-' + args.label if args.label else ''}"
    write_results(out_dir, all_rows, summary)
    print_summary(summary)
    print(f"\nResultados en: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
