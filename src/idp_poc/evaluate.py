"""ML-3.5: Test set evaluation — run final models ONCE on held-out test set."""

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .utils import fuzzy_match, fuzzy_date_match, fuzzy_numeric_match

logger = logging.getLogger("idp_poc.evaluate")


@dataclass
class EvalMetrics:
    accuracy: float
    macro_f1: float
    per_class_f1: Dict[str, float]
    confusion_matrix: List[List[int]]
    class_names: List[str]
    confidence_interval_95: Tuple[float, float]  # bootstrap CI for accuracy

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accuracy": round(self.accuracy, 4),
            "accuracy_95ci": (
                round(self.confidence_interval_95[0], 4),
                round(self.confidence_interval_95[1], 4),
            ),
            "macro_f1": round(self.macro_f1, 4),
            "per_class_f1": {k: round(v, 4) for k, v in self.per_class_f1.items()},
            "confusion_matrix": self.confusion_matrix,
            "class_names": self.class_names,
        }


@dataclass
class FieldEvalMetrics:
    field_name: str
    accuracy: float
    exact_match_rate: float
    fuzzy_match_rate: float
    total_samples: int
    correct_samples: int
    error_examples: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ExtractionEval:
    overall_accuracy: float
    per_field: List[FieldEvalMetrics]
    confidence_interval_95: Tuple[float, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_accuracy": round(self.overall_accuracy, 4),
            "accuracy_95ci": (
                round(self.confidence_interval_95[0], 4),
                round(self.confidence_interval_95[1], 4),
            ),
            "per_field": [
                {
                    "field_name": f.field_name,
                    "accuracy": round(f.accuracy, 4),
                    "exact_match_rate": round(f.exact_match_rate, 4),
                    "fuzzy_match_rate": round(f.fuzzy_match_rate, 4),
                    "total_samples": f.total_samples,
                    "correct_samples": f.correct_samples,
                }
                for f in self.per_field
            ],
        }


# ---------------------------------------------------------------------------
# Classification evaluation
# ---------------------------------------------------------------------------

def evaluate_classification(
    y_true: List[str], y_pred: List[str], class_names: List[str] | None = None,
    n_bootstrap: int = 1000,
) -> EvalMetrics:
    """Calculate classification metrics with bootstrap confidence intervals."""
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")

    per_class = classification_report(y_true, y_pred, output_dict=True)
    per_class_f1 = {
        k: v["f1-score"]
        for k, v in per_class.items()
        if k not in ("accuracy", "macro avg", "weighted avg")
    }

    cm = confusion_matrix(y_true, y_pred).tolist()

    # Bootstrap 95% CI for accuracy
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    bootstraps = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        idx = rng.choice(len(y_true_arr), size=len(y_true_arr), replace=True)
        bootstraps.append(accuracy_score(y_true_arr[idx], y_pred_arr[idx]))
    ci_low = float(np.percentile(bootstraps, 2.5))
    ci_high = float(np.percentile(bootstraps, 97.5))

    return EvalMetrics(
        accuracy=float(accuracy),
        macro_f1=float(macro_f1),
        per_class_f1=per_class_f1,
        confusion_matrix=cm,
        class_names=class_names or sorted(set(y_true)),
        confidence_interval_95=(ci_low, ci_high),
    )


# ---------------------------------------------------------------------------
# Extraction evaluation
# ---------------------------------------------------------------------------

def evaluate_extraction(
    predictions: List[Dict[str, Any]],   # per-doc: {field_name: extracted_value}
    ground_truth: List[Dict[str, Any]],  # per-doc: {field_name: true_value}
    fuzzy_tolerances: Dict[str, str] | None = None,  # field_name -> tolerance
    n_bootstrap: int = 1000,
) -> ExtractionEval:
    """Calculate field-level extraction accuracy with exact and fuzzy matching."""
    if not predictions or not ground_truth:
        return ExtractionEval(overall_accuracy=0.0, per_field=[],
                              confidence_interval_95=(0.0, 0.0))

    all_fields = set()
    for gt in ground_truth:
        all_fields.update(gt.keys())

    per_field_metrics = []
    field_accuracies = []

    for field_name in sorted(all_fields):
        exact_correct = 0
        fuzzy_correct = 0
        total = 0
        tolerance = (fuzzy_tolerances or {}).get(field_name, "exact")
        error_examples = []

        for pred, gt in zip(predictions, ground_truth):
            pred_val = pred.get(field_name)
            true_val = gt.get(field_name)
            if true_val is None:
                continue
            total += 1
            exact = _values_match(pred_val, true_val, "exact")
            fuzzy = exact or _values_match(pred_val, true_val, tolerance)

            if exact:
                exact_correct += 1
            if fuzzy:
                fuzzy_correct += 1
            elif len(error_examples) < 5:
                error_examples.append({
                    "field": field_name,
                    "predicted": pred_val,
                    "expected": true_val,
                })

        accuracy = fuzzy_correct / total if total > 0 else 0.0
        field_accuracies.append(accuracy)
        per_field_metrics.append(FieldEvalMetrics(
            field_name=field_name,
            accuracy=float(accuracy),
            exact_match_rate=float(exact_correct / total) if total > 0 else 0.0,
            fuzzy_match_rate=float(fuzzy_correct / total) if total > 0 else 0.0,
            total_samples=total,
            correct_samples=fuzzy_correct,
            error_examples=error_examples,
        ))

    overall = float(np.mean(field_accuracies)) if field_accuracies else 0.0

    # Bootstrap CI
    if len(field_accuracies) > 1:
        rng = np.random.RandomState(42)
        boots = []
        arr = np.array(field_accuracies)
        for _ in range(n_bootstrap):
            idx = rng.choice(len(arr), size=len(arr), replace=True)
            boots.append(float(np.mean(arr[idx])))
        ci_low = float(np.percentile(boots, 2.5))
        ci_high = float(np.percentile(boots, 97.5))
    else:
        ci_low = ci_high = overall

    return ExtractionEval(
        overall_accuracy=overall,
        per_field=per_field_metrics,
        confidence_interval_95=(ci_low, ci_high),
    )


_values_match = fuzzy_match
_fuzzy_date_match = fuzzy_date_match
_fuzzy_numeric_match = fuzzy_numeric_match


# ---------------------------------------------------------------------------
# Full test set evaluation run (ML-3.5)
# ---------------------------------------------------------------------------

def run_test_set_evaluation(
    pipeline,
    test_doc_paths: List[Path],
    classification_ground_truth: Dict[str, str],  # doc_id -> class
    extraction_ground_truth: Dict[str, Dict[str, Any]],  # doc_id -> {field: value}
    output_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run the pipeline on the test set ONCE and compute all metrics.
    This is the final evaluation — no retraining, no hyperparameter changes after this."""

    logger.info("Running FINAL test set evaluation on %d documents", len(test_doc_paths))

    results = []
    y_true_cls = []
    y_pred_cls = []
    extraction_preds = []
    extraction_gts = []

    for path in test_doc_paths:
        doc_id = path.stem
        result = pipeline.run_single(path)
        results.append(result)

        # Collect classification
        if doc_id in classification_ground_truth:
            y_true_cls.append(classification_ground_truth[doc_id])
            y_pred_cls.append(
                result.classification.predicted_class if result.classification else "error"
            )

        # Collect extraction
        if doc_id in extraction_ground_truth:
            pred_fields = {
                name: f.normalized_value
                for name, f in (result.extraction.fields.items() if result.extraction else {})
                if not name.startswith("_")
            }
            extraction_preds.append(pred_fields)
            extraction_gts.append(extraction_ground_truth[doc_id])

    # Evaluate classification
    cls_eval = evaluate_classification(y_true_cls, y_pred_cls) if y_true_cls else None

    # Evaluate extraction
    extr_eval = evaluate_extraction(extraction_preds, extraction_gts) if extraction_preds else None

    # Latency stats
    latencies = [r.total_time_ms for r in results if r.total_time_ms > 0]
    latency_stats = {
        "mean_ms": float(np.mean(latencies)) if latencies else 0,
        "median_ms": float(np.median(latencies)) if latencies else 0,
        "p95_ms": float(np.percentile(latencies, 95)) if latencies else 0,
        "min_ms": float(np.min(latencies)) if latencies else 0,
        "max_ms": float(np.max(latencies)) if latencies else 0,
        "under_5s_pct": float(np.mean(np.array(latencies) < 5000) * 100) if latencies else 0,
    }

    report = {
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "num_test_documents": len(test_doc_paths),
        "classification": cls_eval.to_dict() if cls_eval else None,
        "extraction": extr_eval.to_dict() if extr_eval else None,
        "latency": latency_stats,
        "charter_kpis": {
            "classification_95pct_target": cls_eval is not None and cls_eval.accuracy >= 0.95,
            "extraction_90pct_target": extr_eval is not None and extr_eval.overall_accuracy >= 0.90,
            "latency_5s_target": latency_stats.get("mean_ms", 999999) < 5000,
        },
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "test_evaluation_report.json", "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info("Test evaluation report saved to %s", output_dir)

    return report
