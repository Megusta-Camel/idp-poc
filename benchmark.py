#!/usr/bin/env python3
"""Performance benchmarking harness — runs pipeline N times and reports latency distribution."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from src.idp_poc.loader import DocumentLoader
from src.idp_poc.optimize import optimize_pipeline_config, profile_pipeline
from src.idp_poc.pipeline import IDPPipeline
from src.idp_poc.utils import load_config, setup_logging


def main():
    parser = argparse.ArgumentParser(description="IDP PoC — Performance Benchmark")
    parser.add_argument("--input", "-i", default="data/raw",
                        help="Directory with test documents")
    parser.add_argument("--config", "-c", default="config/default.yaml",
                        help="Configuration file")
    parser.add_argument("--n-docs", type=int, default=10,
                        help="Number of documents to benchmark on")
    parser.add_argument("--n-runs", type=int, default=3,
                        help="Number of runs per document")
    parser.add_argument("--n-warmup", type=int, default=2,
                        help="Number of warmup documents")
    parser.add_argument("--output", "-o", default="results/benchmark.json",
                        help="Output JSON path")
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args()
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    config = load_config(args.config)
    config["data"]["raw_dir"] = args.input

    pipeline = IDPPipeline(config)

    # Discover documents
    loader = DocumentLoader(args.input)
    docs = loader.discover()
    if not docs:
        print("No documents found in", args.input)
        return 1

    benchmark_docs = docs[:args.n_docs]
    print(f"Benchmarking {len(benchmark_docs)} documents, "
          f"{args.n_runs} runs each, {args.n_warmup} warmup...")

    # Profile pipeline stages
    profiles = profile_pipeline(
        lambda doc: pipeline.process_document(doc),
        benchmark_docs,
        n_warmup=args.n_warmup,
        n_runs=args.n_runs,
    )

    # Print stage breakdown
    print("\n--- Latency Profile ---")
    print(f"{'Stage':<20} {'Mean':>8} {'Median':>8} {'P95':>8} {'P99':>8}")
    print("-" * 60)
    for p in profiles:
        print(f"{p.stage:<20} {p.mean_ms:>7.0f}ms {p.median_ms:>7.0f}ms "
              f"{p.p95_ms:>7.0f}ms {p.p99_ms:>7.0f}ms")

    total_mean = sum(p.mean_ms for p in profiles)
    print(f"\n{'Total end-to-end':<20} {total_mean:>7.0f}ms")

    # Optimization suggestions
    opt = optimize_pipeline_config(config, profiles)
    print(f"\n--- Latency Target: <5000 ms ---")
    print(f"  Current: {opt['total_mean_ms']:.0f} ms")
    print(f"  Gap: {opt['gap_ms']:.0f} ms")
    print(f"  Within target: {'YES' if opt['within_target'] else 'NO'}")

    if opt["suggestions"]:
        print("\nOptimization suggestions:")
        for s in opt["suggestions"]:
            print(f"  - {s}")

    # Save benchmark report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {"n_docs": args.n_docs, "n_runs": args.n_runs,
                   "n_warmup": args.n_warmup},
        "profile": [
            {
                "stage": p.stage,
                "mean_ms": round(p.mean_ms, 1),
                "median_ms": round(p.median_ms, 1),
                "p95_ms": round(p.p95_ms, 1),
                "p99_ms": round(p.p99_ms, 1),
                "min_ms": round(p.min_ms, 1),
                "max_ms": round(p.max_ms, 1),
            }
            for p in profiles
        ],
        "total_mean_ms": round(total_mean, 1),
        "optimization": opt,
    }
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nBenchmark report saved to {output_path}")

    return 0 if opt["within_target"] else 1


if __name__ == "__main__":
    sys.exit(main())
