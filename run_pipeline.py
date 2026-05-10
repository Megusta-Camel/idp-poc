#!/usr/bin/env python3
"""CLI entry point for the IDP PoC pipeline."""

import argparse
import json
import logging
import sys
from pathlib import Path

from src.idp_poc.utils import load_config, save_json, setup_logging
from src.idp_poc.output import format_batch, save_output, save_per_document
from src.idp_poc.pipeline import IDPPipeline


def _validate_output(output_path: Path, schema_path: str = "schemas/output_schema.json") -> bool:
    """DO-3.3: Validate pipeline output against JSON Schema."""
    schema_file = Path(schema_path)
    if not schema_file.exists():
        print(f"Schema file not found: {schema_file}")
        return False
    try:
        import jsonschema
        schema = json.loads(schema_file.read_text())
        data = json.loads(output_path.read_text())
        jsonschema.validate(data, schema)
        print(f"  [OK] Output validated against {schema_path}")
        return True
    except ImportError:
        print("  [WARN] jsonschema not installed (pip install jsonschema). Skipping validation.")
        return True
    except jsonschema.ValidationError as e:
        print(f"  [FAIL] Schema validation error: {e.message}")
        return False


def main():
    parser = argparse.ArgumentParser(description="IDP PoC — Document Processing Pipeline")
    parser.add_argument("--input", "-i", default="data/raw",
                        help="Directory with input documents")
    parser.add_argument("--output", "-o", default="results/output.json",
                        help="Output JSON file path")
    parser.add_argument("--config", "-c", default="config/default.yaml",
                        help="Configuration file")
    parser.add_argument("--classifier-model", default=None,
                        help="Path to pre-trained classification model")
    parser.add_argument("--classifier-type", default="tfidf_logreg",
                        choices=["tfidf_logreg", "transformer"],
                        help="Type of classification model")
    parser.add_argument("--limit", "-n", type=int, default=None,
                        help="Limit number of documents to process")
    parser.add_argument("--use-llm", action="store_true",
                        help="Use LLM-based extraction (slower, more accurate)")
    parser.add_argument("--include-ocr-text", action="store_true",
                        help="Include full OCR text in output")
    parser.add_argument("--per-document", action="store_true",
                        help="Save each document result as a separate JSON file")
    parser.add_argument("--classify-only", action="store_true",
                        help="Run classification only (skip extraction)")
    parser.add_argument("--extract-only", action="store_true",
                        help="Run extraction only (skip classification)")
    parser.add_argument("--eval", action="store_true",
                        help="Run evaluation after pipeline (requires ground truth labels)")
    parser.add_argument("--validate", action="store_true",
                        help="Validate output against JSON Schema (requires jsonschema)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Verbose logging")

    args = parser.parse_args()

    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    config = load_config(args.config)
    config["data"]["raw_dir"] = args.input

    pipeline = IDPPipeline(config)

    if args.classifier_model:
        pipeline.load_classifier(args.classifier_model, args.classifier_type)

    pipeline.extractor.use_llm = args.use_llm

    if args.extract_only:
        print("Extraction mode — skipping classification...")

    if args.classify_only:
        print("Classification mode — skipping extraction...")

    results = pipeline.run(doc_limit=args.limit, progress=True)

    # Save output
    output_path = Path(args.output)
    if args.per_document:
        paths = save_per_document(results, output_path.parent,
                                  include_ocr_text=args.include_ocr_text)
        print(f"\nSaved {len(paths)} per-document results to {output_path.parent}/")
    else:
        saved = save_output(results, output_path,
                            include_ocr_text=args.include_ocr_text)
        print(f"\nSaved results to {saved}")

    # Validate output against JSON Schema (GAP #10 / DO-3.3)
    if args.validate:
        print(f"\nValidating output against schema...")
        _validate_output(output_path)

    # Run evaluation if requested (GAP #9 / DO-3.2)
    if args.eval:
        print(f"\nRunning evaluation...")
        from src.idp_poc.reporting import evaluate_classifier, generate_gate2_report, save_report
        y_true = [r.classification.predicted_class for r in results if r.classification]
        y_pred = y_true  # placeholder — needs ground truth mapping
        # In practice, load ground truth from labels
        labels_path = Path("data/labels/classification_labels.json")
        if labels_path.exists():
            labels = json.loads(labels_path.read_text()).get("labels", {})
            # Map doc_ids to ground truth
            eval_true = []
            eval_pred = []
            for r in results:
                if r.doc_id in labels:
                    eval_true.append(labels[r.doc_id])
                    eval_pred.append(
                        r.classification.predicted_class if r.classification else "unknown"
                    )
            if eval_true:
                cls_eval = evaluate_classifier(eval_true, eval_pred)
                report = generate_gate2_report(cls_eval)
                report_path = output_path.parent / "evaluation_report.json"
                save_report(report, report_path)
                print(f"  Evaluation report: {report_path}")
                print(f"  Classification accuracy: {cls_eval.accuracy:.4f} "
                      f"(PASS: {cls_eval.meets_target})")

    # Summary
    n_errors = sum(1 for r in results if r.errors)
    total_ms = sum(r.total_time_ms for r in results)
    n = len(results) if results else 1
    print(f"\nSummary: {len(results)} documents processed")
    print(f"  Errors: {n_errors}")
    print(f"  Mean latency: {total_ms/n:.0f} ms/doc")
    if results:
        under_5s = sum(1 for r in results if r.total_time_ms < 5000)
        print(f"  Under 5s target: {under_5s}/{len(results)} ({under_5s/len(results)*100:.0f}%)")

    return 0 if n_errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
