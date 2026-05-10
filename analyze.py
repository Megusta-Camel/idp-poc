#!/usr/bin/env python3
"""Data Scientist CLI — EDA, labeling, evaluation, and reporting."""

import argparse
import sys
from pathlib import Path

from src.idp_poc.eda import (analyze_raw_documents, evaluate_ocr_quality,
                              flag_systematic_ocr_errors)
from src.idp_poc.labeling import (create_extraction_label_template,
                                  create_label_template, load_labels,
                                  validate_labels)
from src.idp_poc.schema import get_schema
from src.idp_poc.splits import create_stratified_split, save_split
from src.idp_poc.reporting import (ClassificationEval, ExtractionEval,
                                    FailureCatalog, analyze_classification_failures,
                                    calibrate_confidence, evaluate_classifier,
                                    evaluate_extraction, generate_final_report,
                                    generate_gate2_report,
                                    generate_presentation_outline,
                                    generate_production_recommendations,
                                    save_report)
from src.idp_poc.utils import load_json, setup_logging


def cmd_eda(args):
    """Run EDA on raw documents and/or OCR output."""
    print("=== Document EDA ===\n")
    summary = analyze_raw_documents(args.input)
    print(f"Documents: {summary.num_documents}")
    print(f"Total pages: {summary.total_pages}")
    print(f"Total size: {summary.total_size_mb} MB")
    print(f"File types: {summary.file_types}")
    print(f"Pages: min={summary.pages_distribution.get('min')}, "
          f"mean={summary.pages_distribution.get('mean')}, "
          f"max={summary.pages_distribution.get('max')}, "
          f"p95={summary.pages_distribution.get('p95')}")

    if summary.recommendations:
        print("\nRecommendations:")
        for r in summary.recommendations:
            print(f"  - {r}")

    if args.ocr_dir:
        print("\n=== OCR Quality Evaluation ===\n")
        quality = evaluate_ocr_quality(args.ocr_dir, args.ground_truth_dir,
                                       args.confidence_threshold)

        print(f"Documents evaluated: {quality['docs_evaluated']}")
        print(f"Mean confidence: {quality.get('mean_confidence', 'N/A')}")
        print(f"Median confidence: {quality.get('median_confidence', 'N/A')}")
        print(f"Docs below threshold ({args.confidence_threshold}): "
              f"{quality.get('docs_below_threshold', 0)}")

        if quality.get("cer"):
            print(f"CER — mean: {quality['cer']['mean']}, median: {quality['cer']['median']}")
            print(f"WER — mean: {quality['wer']['mean']}, median: {quality['wer']['median']}")

        low_q = quality.get("low_confidence_docs", [])
        if low_q:
            print(f"\nLow-quality documents:")
            for d in low_q[:10]:
                print(f"  {d['doc_id']}: conf={d['mean_confidence']}, "
                      f"pages={d['num_pages']}, scanned={d['is_scanned']}")

        flags = flag_systematic_ocr_errors(quality)
        if flags:
            print("\nSystematic OCR issues:")
            for f in flags:
                print(f"  - {f}")

    return 0


def cmd_label(args):
    """Create or validate classification labels."""
    if args.create_template:
        docs = [p.stem for p in Path(args.input).rglob("*")
                if p.is_file() and p.suffix.lower() in
                {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}]
        path = create_label_template(docs, Path(args.output))
        print(f"Label template created: {path}")
        print(f"  {len(docs)} documents to label")
        return 0

    if args.validate:
        labels = load_labels(args.labels_file)
        summary = validate_labels(labels)
        print(f"Total: {summary.total_documents}")
        print(f"Classes: {summary.num_classes}")
        print(f"Distribution: {summary.class_distribution}")
        if summary.flagged_classes:
            print(f"Flagged (<10 docs): {summary.flagged_classes}")
        if summary.unlabeled_documents:
            print(f"Unlabeled: {len(summary.unlabeled_documents)} docs")
        if summary.recommendations:
            print("\nIssues:")
            for r in summary.recommendations:
                print(f"  - {r}")
        return 0

    print("Use --create-template or --validate")
    return 1


def cmd_split(args):
    """Create stratified train/val/test split."""
    labels = load_labels(args.labels_file)
    split = create_stratified_split(labels, args.train_ratio, args.val_ratio,
                                    args.test_ratio, args.random_state)
    path = save_split(split, args.output)
    print(f"Split saved to {path}")
    print(f"  Train: {split['counts']['train']} docs")
    print(f"  Val:   {split['counts']['val']} docs")
    print(f"  Test:  {split['counts']['test']} docs")
    print(f"  Classes: {split['class_distribution']['full']}")
    return 0


def cmd_report(args):
    """Generate Gate 2 or Final report."""
    if args.gate2:
        # Load data and generate Gate 2 report
        # In practice, y_true/y_pred come from pipeline output
        cls_data = load_json(args.classification_results)
        y_true = cls_data.get("y_true", [])
        y_pred = cls_data.get("y_pred", [])

        cls_eval = evaluate_classifier(y_true, y_pred)
        report = generate_gate2_report(cls_eval)
        path = save_report(report, args.output)
        print(f"Gate 2 report saved to {path}")
        print(f"  Classification: {cls_eval.accuracy:.4f} "
              f"({'PASS' if cls_eval.meets_target else 'FAIL'})")
        return 0

    if args.final:
        cls_data = load_json(args.classification_results)
        extr_data = load_json(args.extraction_results)
        latency_data = load_json(args.latency_results)

        y_true = cls_data.get("y_true", [])
        y_pred = cls_data.get("y_pred", [])

        cls_eval = evaluate_classifier(y_true, y_pred)

        predictions = extr_data.get("predictions", [])
        ground_truth = extr_data.get("ground_truth", [])
        tolerances = extr_data.get("tolerances", {})

        extr_eval = evaluate_extraction(predictions, ground_truth, tolerances)

        latency_stats = latency_data

        # Confidence calibration
        confidences = cls_data.get("confidences", [])
        calib = calibrate_confidence(y_true, y_pred, confidences) if confidences else None

        # Failure analysis
        cls_failures = analyze_classification_failures(cls_eval.errors)

        report = generate_final_report(
            cls_eval, extr_eval, latency_stats,
            failure_catalog_cls=cls_failures,
            calibration=calib,
        )

        path = save_report(report, args.output)
        print(f"Final report saved to {path}")
        print(f"  Classification: {cls_eval.accuracy:.4f} (target: 0.95)")
        print(f"  Extraction: {extr_eval.overall_accuracy:.4f} (target: 0.90)")
        print(f"  Latency: {latency_stats.get('mean_ms', 'N/A')} ms (target: <5000)")
        print(f"  All targets met: {report['all_targets_met']}")

        # Production recommendations
        recs = generate_production_recommendations(report)
        rec_path = save_report(recs, Path(args.output).parent / "production_recommendations.json")
        print(f"Production recommendations saved to {rec_path}")

        # Presentation outline
        pres = generate_presentation_outline(report)
        pres_path = save_report(pres, Path(args.output).parent / "presentation_outline.json")
        print(f"Presentation outline saved to {pres_path}")

        return 0

    print("Use --gate2 or --final")
    return 1


def main():
    parser = argparse.ArgumentParser(description="IDP PoC — Data Scientist Tools")
    subparsers = parser.add_subparsers(dest="command")

    # EDA
    eda_p = subparsers.add_parser("eda", help="Exploratory data analysis")
    eda_p.add_argument("--input", "-i", default="data/raw")
    eda_p.add_argument("--ocr-dir", help="OCR output directory for quality eval")
    eda_p.add_argument("--ground-truth-dir", help="Ground-truth transcriptions for CER/WER")
    eda_p.add_argument("--confidence-threshold", type=float, default=60.0)

    # Labeling
    label_p = subparsers.add_parser("label", help="Document labeling")
    label_p.add_argument("--input", "-i", default="data/raw")
    label_p.add_argument("--output", "-o", default="data/labels/classification_labels.json")
    label_p.add_argument("--create-template", action="store_true")
    label_p.add_argument("--validate", action="store_true")
    label_p.add_argument("--labels-file", default="data/labels/classification_labels.json")

    # Split
    split_p = subparsers.add_parser("split", help="Create train/val/test split")
    split_p.add_argument("--labels-file", required=True)
    split_p.add_argument("--output", "-o", default="data/splits/split.json")
    split_p.add_argument("--train-ratio", type=float, default=0.70)
    split_p.add_argument("--val-ratio", type=float, default=0.20)
    split_p.add_argument("--test-ratio", type=float, default=0.10)
    split_p.add_argument("--random-state", type=int, default=42)

    # Reports
    report_p = subparsers.add_parser("report", help="Generate evaluation reports")
    report_p.add_argument("--output", "-o", default="results/evaluation_report.json")
    report_p.add_argument("--gate2", action="store_true", help="Generate Gate 2 report")
    report_p.add_argument("--final", action="store_true", help="Generate final evaluation report")
    report_p.add_argument("--classification-results")
    report_p.add_argument("--extraction-results")
    report_p.add_argument("--latency-results")

    args = parser.parse_args()
    setup_logging()

    if args.command == "eda":
        return cmd_eda(args)
    elif args.command == "label":
        return cmd_label(args)
    elif args.command == "split":
        return cmd_split(args)
    elif args.command == "report":
        return cmd_report(args)
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
