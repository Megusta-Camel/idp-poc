#!/usr/bin/env python3
"""Train classification and extraction models."""

import argparse
import logging
import sys
from pathlib import Path

from src.idp_poc.classification import ClassifierPredictor, TfidfLogRegClassifier
from src.idp_poc.optimize import tune_classification_baseline
from src.idp_poc.utils import load_config, load_json, save_json, setup_logging


def main():
    parser = argparse.ArgumentParser(description="IDP PoC — Model Training")
    parser.add_argument("--config", "-c", default="config/default.yaml",
                        help="Configuration file")
    parser.add_argument("--data-dir", default="data",
                        help="Data directory with OCR output and labels")
    parser.add_argument("--model-type", default="tfidf_logreg",
                        choices=["tfidf_logreg", "transformer"],
                        help="Model type to train")
    parser.add_argument("--output-dir", default="models/classification",
                        help="Where to save the trained model")
    parser.add_argument("--tune", action="store_true",
                        help="Run hyperparameter tuning")
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args()
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    data_dir = Path(args.data_dir)
    labels_path = data_dir / "labels" / "classification_labels.json"
    ocr_dir = data_dir / "processed" / "ocr_output"

    if not labels_path.exists():
        print(f"Labels file not found: {labels_path}")
        print("Expected format: {doc_id: document_type}")
        return 1

    labels = load_json(labels_path)

    # Load OCR texts
    texts = []
    doc_labels = []
    missing = 0

    for doc_id, doc_type in labels.items():
        ocr_path = ocr_dir / f"{doc_id}.json"
        if not ocr_path.exists():
            missing += 1
            continue
        ocr_data = load_json(ocr_path)
        text = ocr_data.get("full_text", "") or " ".join(
            p.get("text", "") for p in ocr_data.get("pages", [])
        )
        if text.strip():
            texts.append(text)
            doc_labels.append(doc_type)

    if missing:
        print(f"Warning: {missing} documents have no OCR output (skipped)")
    print(f"Training on {len(texts)} documents, {len(set(doc_labels))} classes")

    if len(texts) < 10:
        print("Not enough training data (need >= 10 documents)")
        return 1

    # Train/val split (simple 80/20)
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        texts, doc_labels, test_size=0.2, random_state=42, stratify=doc_labels,
    )
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")

    output_dir = Path(args.output_dir)

    if args.model_type == "tfidf_logreg":
        if args.tune:
            print("Running hyperparameter tuning...")
            result = tune_classification_baseline(X_train, y_train, X_val, y_val)
            model = result["model"]
            print(f"Best accuracy: {result['best_accuracy']:.4f}")
            print(f"Best params: {result['best_params']}")
        else:
            model = TfidfLogRegClassifier()
            metrics = model.train(X_train, y_train, X_val, y_val)
            print(f"Accuracy: {metrics.get('accuracy', 0):.4f}")

        model_path = output_dir / "tfidf_logreg_classifier.pkl"
        model.save(model_path)
        print(f"Model saved to {model_path}")

    elif args.model_type == "transformer":
        print("Training transformer (this may take a while)...")
        from src.idp_poc.classification import TransformerClassifier
        model = TransformerClassifier()
        metrics = model.train(X_train, y_train, X_val, y_val)
        print(f"Accuracy: {metrics.get('accuracy', 0):.4f}")

        model_path = output_dir / "transformer_classifier"
        model.save(model_path)
        print(f"Model saved to {model_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
