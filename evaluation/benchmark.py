"""Benchmark matrix: language models x quantization levels x retrieval modes.

Each model runs in its own Python process, so peak memory is measured from a
clean start and never includes a previously loaded model.

    python -m evaluation.benchmark --sample --models microsoft_Phi-4-mini-instruct-Q4_K_M.gguf \
        microsoft_Phi-4-mini-instruct-Q8_0.gguf --modes dense hybrid hybrid+entity

Output: <home>/results/benchmark-<timestamp>/benchmark.csv plus one folder per model.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from edgedoc.config import load_config


def quantization_of(file_name: str) -> str:
    match = re.search(r"(Q\d+_K_[A-Z]+|Q\d+_\d|F16|BF16)", file_name, re.I)
    return match.group(1).upper() if match else "?"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the evaluation for several models and retrieval modes.")
    parser.add_argument("--config")
    parser.add_argument("--models", nargs="+", required=True, help="GGUF file names inside <home>/models")
    parser.add_argument("--modes", nargs="+", default=["dense", "hybrid", "hybrid+entity"])
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gpu-layers", type=int)
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = cfg.results_dir / f"benchmark-{time.strftime('%Y%m%d-%H%M%S')}"
    root.mkdir(parents=True, exist_ok=True)
    table: list[dict] = []
    for index, model in enumerate(args.models):
        out_dir = root / Path(model).stem
        command = [sys.executable, "-m", "evaluation.run_eval", "--model", model, "--modes", *args.modes,
                   "--out", str(out_dir), "--label", Path(model).stem]
        if args.config:
            command += ["--config", args.config]
        if args.sample:
            command += ["--sample"]
        if args.gold:
            command += ["--gold", str(args.gold)]
        if args.corpus and index == 0:  # the index is shared; ingest only once
            command += ["--corpus", str(args.corpus)]
        if args.limit:
            command += ["--limit", str(args.limit)]
        if args.gpu_layers is not None:
            command += ["--gpu-layers", str(args.gpu_layers)]
        if "qwen3" in model.lower():
            command += ["--no-think"]
        print(f"\n##### {model}")
        code = subprocess.call(command, cwd=str(Path(__file__).resolve().parent.parent))
        summary_path = out_dir / "summary.json"
        if code != 0 or not summary_path.is_file():
            print(f"  la evaluación de {model} falló (código {code})")
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for mode, blocks in summary["modes"].items():
            overall = blocks["overall"]
            row = {"model": model, "quantization": quantization_of(model), "file_mb": summary["llm_file_mb"],
                   "mode": mode}
            row.update({key: overall[key] for key in (
                "n", "answer_accuracy", "recall_at_ctx", "mrr", "ndcg", "citation_precision",
                "numeric_groundedness", "sql_ok_rate", "latency_total_p50_s", "latency_total_p95_s",
                "ttft_p50_s", "tokens_per_s", "rss_peak_mb")})
            for kind in ("text", "table", "cross", "unanswerable"):
                if kind in blocks:
                    row[f"accuracy_{kind}"] = blocks[kind]["answer_accuracy"]
            table.append(row)

    if table:
        fields = list(dict.fromkeys(key for row in table for key in row))
        with (root / "benchmark.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
        print(f"\nTabla comparativa: {root / 'benchmark.csv'}")
    return 0 if table else 1


if __name__ == "__main__":
    raise SystemExit(main())
