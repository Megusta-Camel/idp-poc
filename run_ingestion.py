#!/usr/bin/env python3
"""DO-1.3: Standalone ingestion script — OCR all documents in one command."""

import argparse
import sys
from pathlib import Path

from src.idp_poc.loader import DocumentLoader
from src.idp_poc.ocr import OCRProcessor
from src.idp_poc.utils import load_config, save_json, setup_logging


def main():
    parser = argparse.ArgumentParser(description="IDP PoC — Document Ingestion (OCR)")
    parser.add_argument("--input", "-i", default="data/raw",
                        help="Directory with input documents")
    parser.add_argument("--output", "-o", default="data/processed/ocr_output",
                        help="Output directory for OCR JSON files")
    parser.add_argument("--config", "-c", default="config/default.yaml",
                        help="Configuration file")
    parser.add_argument("--limit", "-n", type=int, default=None,
                        help="Limit number of documents")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    setup_logging()

    config = load_config(args.config)
    config["data"]["raw_dir"] = args.input

    loader = DocumentLoader(args.input)
    ocr = OCRProcessor(config)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    docs = loader.discover()
    if args.limit:
        docs = docs[:args.limit]

    print(f"Processing {len(docs)} documents...")
    success = 0
    errors = 0
    total_time_ms = 0.0

    for doc in docs:
        import time
        t0 = time.perf_counter()
        try:
            result = ocr.process(doc.path)
            elapsed = (time.perf_counter() - t0) * 1000
            total_time_ms += elapsed

            out_path = output_dir / f"{doc.doc_id}.json"
            save_json(result.to_dict(), out_path)
            status = "OK"
            success += 1
        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            total_time_ms += elapsed
            save_json({"doc_id": doc.doc_id, "error": str(e),
                        "pages": [], "ocr_engine_used": "failed"},
                       output_dir / f"{doc.doc_id}.json")
            status = f"ERROR: {e}"
            errors += 1

        if args.verbose or errors > 0:
            print(f"  [{status}] {doc.doc_id} ({elapsed:.0f}ms)")

    print(f"\nDone: {success} OK, {errors} errors")
    if success > 0:
        print(f"Mean time: {total_time_ms / (success + errors):.0f} ms/doc")
    print(f"Output: {output_dir}/")

    return 1 if errors > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
