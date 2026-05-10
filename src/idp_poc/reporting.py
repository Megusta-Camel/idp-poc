"""DS-1.5, DS-1.6, DS-2.2 through DS-3.6: Evaluation frameworks, reports, and analytics."""

import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score)

from .utils import categorize_error as _categorize_error
from .utils import fuzzy_date_match as _fuzzy_date
from .utils import fuzzy_match as _match
from .utils import fuzzy_numeric_match as _fuzzy_numeric

logger = logging.getLogger("idp_poc.reporting")


# ============================================================================
# DS-1.5 & DS-2.2: Evaluation Harness
# ============================================================================

@dataclass
class ClassificationEval:
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: Dict[str, Dict[str, float]]  # class -> {precision, recall, f1, support}
    confusion_matrix: List[List[int]]
    class_names: List[str]
    ci_95: Tuple[float, float]  # bootstrap CI for accuracy
    errors: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def meets_target(self) -> bool:
        return self.accuracy >= 0.80  # Gate 2 threshold

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accuracy": round(self.accuracy, 4),
            "accuracy_95ci": [round(self.ci_95[0], 4), round(self.ci_95[1], 4)],
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "per_class": {
                cls: {k: round(v, 4) for k, v in metrics.items()}
                for cls, metrics in self.per_class.items()
            },
            "confusion_matrix": self.confusion_matrix,
            "class_names": self.class_names,
            "num_errors": len(self.errors),
            "meets_gate2_target": self.meets_target,
        }


def evaluate_classifier(
    y_true: List[str], y_pred: List[str], y_probs: Dict[str, float] | None = None,
    n_bootstrap: int = 2000, confidence_level: float = 0.95,
) -> ClassificationEval:
    """Full classification evaluation with bootstrap CIs and per-class breakdown."""
    unique_classes = sorted(set(y_true) | set(y_pred))

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))

    report = classification_report(y_true, y_pred, output_dict=True)
    per_class = {
        cls: {
            "precision": report[cls]["precision"],
            "recall": report[cls]["recall"],
            "f1": report[cls]["f1-score"],
            "support": int(report[cls]["support"]),
        }
        for cls in unique_classes
    }

    cm = confusion_matrix(y_true, y_pred, labels=unique_classes).tolist()

    # Bootstrap CI
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    rng = np.random.RandomState(42)
    bootstraps = []
    for _ in range(n_bootstrap):
        idx = rng.choice(len(y_true_arr), size=len(y_true_arr), replace=True)
        if len(set(y_true_arr[idx])) > 1:
            bootstraps.append(accuracy_score(y_true_arr[idx], y_pred_arr[idx]))
    alpha = (1 - confidence_level) / 2
    ci_low = float(np.percentile(bootstraps, alpha * 100))
    ci_high = float(np.percentile(bootstraps, (1 - alpha) * 100))

    # Collect errors
    errors = []
    for i, (true, pred) in enumerate(zip(y_true, y_pred)):
        if true != pred:
            errors.append({
                "index": i,
                "expected": true,
                "predicted": pred,
                "confidence": round(y_probs.get(str(i), 0), 4) if y_probs else None,
            })

    return ClassificationEval(
        accuracy=accuracy, macro_f1=macro_f1, weighted_f1=weighted_f1,
        per_class=per_class, confusion_matrix=cm, class_names=unique_classes,
        ci_95=(ci_low, ci_high), errors=errors,
    )


@dataclass
class ExtractionEval:
    overall_accuracy: float
    per_field: List[Dict[str, Any]]
    ci_95: Tuple[float, float]
    low_performing_fields: List[str]
    error_summary: Dict[str, int]

    @property
    def meets_target(self) -> bool:
        return self.overall_accuracy >= 0.70  # Gate 2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_accuracy": round(self.overall_accuracy, 4),
            "ci_95": [round(self.ci_95[0], 4), round(self.ci_95[1], 4)],
            "per_field": self.per_field,
            "low_performing_fields": self.low_performing_fields,
            "error_summary": self.error_summary,
            "meets_gate2_target": self.meets_target,
        }


def evaluate_extraction(
    predictions: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
    tolerances: Dict[str, str] | None = None,
    n_bootstrap: int = 2000,
) -> ExtractionEval:
    """Full extraction evaluation with per-field accuracy and error categorization."""
    if not predictions:
        return ExtractionEval(overall_accuracy=0.0, per_field=[], ci_95=(0.0, 0.0),
                              low_performing_fields=[], error_summary={})

    tolerances = tolerances or {}
    all_fields = set()
    for gt in ground_truth:
        all_fields.update(gt.keys())

    per_field = []
    field_accuracies = []
    error_summary: Dict[str, int] = defaultdict(int)
    low_performing = []

    for field_name in sorted(all_fields):
        exact_match = 0
        fuzzy_match = 0
        total = 0
        field_errors = defaultdict(int)

        for pred, gt in zip(predictions, ground_truth):
            pred_val = pred.get(field_name)
            true_val = gt.get(field_name)
            if true_val is None:
                continue
            total += 1

            tolerance = tolerances.get(field_name, "exact")
            exact = _match(pred_val, true_val, "exact")
            fuzzy = exact or _match(pred_val, true_val, tolerance)

            if exact:
                exact_match += 1
            if fuzzy:
                fuzzy_match += 1
            else:
                error_type = _categorize_error(pred_val, true_val)
                field_errors[error_type] += 1

        acc = fuzzy_match / total if total > 0 else 0.0
        field_accuracies.append(acc)

        per_field.append({
            "field_name": field_name,
            "accuracy": round(acc, 4),
            "exact_match_rate": round(exact_match / total, 4) if total > 0 else 0,
            "fuzzy_match_rate": round(fuzzy_match / total, 4) if total > 0 else 0,
            "total_samples": total,
            "correct_samples": fuzzy_match,
            "error_breakdown": dict(field_errors),
        })

        if acc < 0.70:
            low_performing.append(field_name)

        for err_type, count in field_errors.items():
            error_summary[f"{field_name}:{err_type}"] += count

    overall = float(np.mean(field_accuracies)) if field_accuracies else 0.0

    # Bootstrap CI on field-level accuracies
    if len(field_accuracies) > 1:
        rng = np.random.RandomState(42)
        arr = np.array(field_accuracies)
        boots = []
        for _ in range(n_bootstrap):
            idx = rng.choice(len(arr), size=len(arr), replace=True)
            boots.append(float(np.mean(arr[idx])))
        ci_low = float(np.percentile(boots, 2.5))
        ci_high = float(np.percentile(boots, 97.5))
    else:
        ci_low = ci_high = overall

    return ExtractionEval(
        overall_accuracy=overall, per_field=per_field,
        ci_95=(ci_low, ci_high), low_performing_fields=low_performing,
        error_summary=dict(error_summary),
    )


# ============================================================================
# DS-2.4: Confidence scoring calibration
# ============================================================================

def plot_confusion_matrix(
    cm: List[List[int]], class_names: List[str],
    output_path: str | Path | None = None, title: str = "Confusion Matrix",
) -> str:
    """DS-1.5: Generate a matplotlib confusion matrix heatmap. Returns base64 PNG if no path."""
    import base64
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 1.2),
                                    max(5, len(class_names) * 1.0)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=ax, cbar_kws={"label": "Count"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(output_path)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def calibrate_confidence(
    y_true: List[str], y_pred: List[str],
    confidences: List[float], n_bins: int = 10,
) -> Dict[str, Any]:
    """Calibrate model confidence scores using expected calibration error (ECE)."""
    if not confidences:
        return {"ece": None, "bins": [], "reliability_curve": []}

    bins = np.linspace(0, 1, n_bins + 1)
    bin_data = []

    for i in range(n_bins):
        mask = (np.array(confidences) >= bins[i]) & (np.array(confidences) < bins[i + 1])
        if mask.sum() == 0:
            continue

        bin_conf = float(np.mean(np.array(confidences)[mask]))
        bin_acc = float(np.mean(np.array(y_true)[mask] == np.array(y_pred)[mask]))
        bin_count = int(mask.sum())

        bin_data.append({
            "bin_start": round(bins[i], 2),
            "bin_end": round(bins[i + 1], 2),
            "mean_confidence": round(bin_conf, 4),
            "accuracy": round(bin_acc, 4),
            "gap": round(abs(bin_conf - bin_acc), 4),
            "count": bin_count,
        })

    ece = sum(b["count"] * b["gap"] for b in bin_data) / sum(b["count"] for b in bin_data)
    ece = round(ece, 4)

    # Determine reliability
    if ece < 0.05:
        calibration_grade = "well_calibrated"
    elif ece < 0.10:
        calibration_grade = "moderately_calibrated"
    elif ece < 0.20:
        calibration_grade = "poorly_calibrated"
    else:
        calibration_grade = "unreliable"

    # Recommend threshold for human review
    review_threshold = _find_review_threshold(bin_data, target_precision=0.90)

    return {
        "ece": ece,
        "calibration_grade": calibration_grade,
        "bins": bin_data,
        "recommended_review_threshold": review_threshold,
        "interpretation": (
            f"ECE = {ece:.4f} ({calibration_grade}). "
            f"On average, confidence scores deviate from actual accuracy by {ece*100:.1f}%."
        ),
    }


def _find_review_threshold(bin_data: List[Dict], target_precision: float = 0.90) -> float | None:
    """Find confidence threshold below which human review is recommended."""
    for b in sorted(bin_data, key=lambda x: x["bin_start"]):
        if b["accuracy"] >= target_precision:
            return b["bin_start"]
    return None


# ============================================================================
# DS-2.3, DS-3.3: Error pattern analysis & failure catalogs
# ============================================================================

@dataclass
class FailureCatalog:
    total_errors: int
    by_category: Dict[str, int]  # poor_ocr, ambiguous_class, rare_format, model_error, other
    by_document_type: Dict[str, int]
    examples: List[Dict[str, Any]]  # doc_id, expected, predicted, category, snippet
    mitigation_suggestions: List[str]


def analyze_classification_failures(
    errors: List[Dict[str, Any]],
    doc_texts: Dict[str, str] | None = None,
    ocr_qualities: Dict[str, float] | None = None,
) -> FailureCatalog:
    """Categorize classification failures by root cause."""
    by_category: Dict[str, int] = defaultdict(int)
    by_doc_type: Dict[str, int] = defaultdict(int)
    examples = []

    for err in errors[:20]:  # sample up to 20
        doc_id = err.get("doc_id", str(err.get("index", "?")))
        expected = err.get("expected", "?")
        predicted = err.get("predicted", "?")

        # Heuristic categorization
        if ocr_qualities and ocr_qualities.get(doc_id, 100) < 40:
            category = "poor_ocr"
        elif expected and predicted and _similar_classes(expected, predicted):
            category = "ambiguous_class"
        else:
            category = "model_error"

        by_category[category] += 1
        by_doc_type[expected] += 1

        example = {
            "doc_id": doc_id, "expected": expected, "predicted": predicted,
            "category": category,
        }
        if doc_texts and doc_id in doc_texts:
            example["text_snippet"] = doc_texts[doc_id][:300]
        examples.append(example)

    suggestions = _generate_failure_suggestions(dict(by_category), dict(by_doc_type))

    return FailureCatalog(
        total_errors=len(errors),
        by_category=dict(by_category),
        by_document_type=dict(by_doc_type),
        examples=examples,
        mitigation_suggestions=suggestions,
    )


def analyze_extraction_failures(
    per_field_eval: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
) -> FailureCatalog:
    """Analyze extraction errors across fields."""
    by_category: Dict[str, int] = defaultdict(int)
    examples = []

    for field_eval in per_field_eval:
        field_name = field_eval["field_name"]
        for err_type, count in field_eval.get("error_breakdown", {}).items():
            by_category[f"{field_name}:{err_type}"] += count

        # Collect worst examples
        if field_eval["accuracy"] < 0.5:
            for i, (pred, gt) in enumerate(zip(predictions, ground_truth)):
                pv = pred.get(field_name)
                tv = gt.get(field_name)
                if pv != tv and len(examples) < 10:
                    examples.append({
                        "field": field_name,
                        "doc_index": i,
                        "predicted": pv,
                        "expected": tv,
                    })

    suggestions = _generate_extraction_suggestions(per_field_eval)

    return FailureCatalog(
        total_errors=sum(by_category.values()),
        by_category=dict(by_category),
        by_document_type={},
        examples=examples,
        mitigation_suggestions=suggestions,
    )


def _similar_classes(a: str, b: str) -> bool:
    """Check if two class names are semantically similar (share keywords)."""
    a_words = set(a.lower().replace("_", " ").split())
    b_words = set(b.lower().replace("_", " ").split())
    return len(a_words & b_words) > 0


def _generate_failure_suggestions(by_cat: Dict[str, int],
                                  by_doc: Dict[str, int]) -> List[str]:
    suggestions = []
    total = sum(by_cat.values())
    if total == 0:
        return ["No failures to analyze."]

    if by_cat.get("poor_ocr", 0) > total * 0.3:
        suggestions.append(">30% errors from poor OCR — improve scan quality or pre-processing")
    if by_cat.get("ambiguous_class", 0) > total * 0.2:
        suggestions.append(">20% ambiguous class errors — consider class merging or hierarchical classification")
    if by_cat.get("model_error", 0) > total * 0.5:
        suggestions.append("Majority are model errors — more training data or model architecture change needed")

    # Flag classes with disproportionate errors
    for cls, count in sorted(by_doc.items(), key=lambda x: -x[1]):
        if count > total * 0.3:
            suggestions.append(f"Class '{cls}' accounts for {count/total*100:.0f}% of errors — review class definition or data quality")

    return suggestions


def _generate_extraction_suggestions(per_field: List[Dict[str, Any]]) -> List[str]:
    suggestions = []
    for f in per_field:
        if f["accuracy"] < 0.5:
            suggestions.append(
                f"Field '{f['field_name']}' accuracy <50% — consider schema change or manual-only workflow"
            )
        if f.get("error_breakdown", {}).get("complete_mismatch", 0) > f.get("total_samples", 1) * 0.5:
            suggestions.append(
                f"Field '{f['field_name']}' has >50% complete mismatches — extraction method may need redesign"
            )
    return suggestions


# ============================================================================
# DS-1.6, DS-3.1, DS-3.6: Report generation
# ============================================================================

def generate_gate2_report(
    cls_eval: ClassificationEval,
    extraction_eval: ExtractionEval | None = None,
    model_comparison: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """DS-1.6: Formal Gate 2 validation report."""
    return {
        "report_type": "Gate 2 — Model Viability",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gate_criteria": {
            "classification_80pct": cls_eval.meets_target,
            "classification_accuracy": cls_eval.accuracy,
            "classification_ci_95": cls_eval.ci_95,
        },
        "classification_details": cls_eval.to_dict(),
        "extraction_details": extraction_eval.to_dict() if extraction_eval else None,
        "model_comparison": model_comparison or {},
        "verdict": "PASS" if cls_eval.meets_target else "FAIL",
        "recommendation": (
            "Proceed to Sprint 2 with current classifier"
            if cls_eval.meets_target else
            "Classification below 80% threshold — review data quality and model choice"
        ),
    }


def generate_final_report(
    cls_eval: ClassificationEval,
    extraction_eval: ExtractionEval,
    latency_stats: Dict[str, Any],
    failure_catalog_cls: FailureCatalog | None = None,
    failure_catalog_extr: FailureCatalog | None = None,
    calibration: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """DS-3.1: Comprehensive final evaluation report."""
    return {
        "report_type": "Final Evaluation — Charter KPI Validation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "charter_targets": {
            "classification_95pct": {
                "target": 0.95,
                "achieved": cls_eval.accuracy,
                "ci_95": cls_eval.ci_95,
                "pass": cls_eval.accuracy >= 0.95,
            },
            "extraction_90pct": {
                "target": 0.90,
                "achieved": extraction_eval.overall_accuracy,
                "ci_95": extraction_eval.ci_95,
                "pass": extraction_eval.overall_accuracy >= 0.90,
            },
            "latency_5s": {
                "target": "<5000 ms",
                "achieved_ms": latency_stats.get("mean_ms"),
                "pass": latency_stats.get("mean_ms", 99999) < 5000,
            },
        },
        "all_targets_met": (
            cls_eval.accuracy >= 0.95
            and extraction_eval.overall_accuracy >= 0.90
            and latency_stats.get("mean_ms", 99999) < 5000
        ),
        "classification": cls_eval.to_dict(),
        "extraction": extraction_eval.to_dict(),
        "latency": latency_stats,
        "failure_analysis": {
            "classification": {
                "total_errors": failure_catalog_cls.total_errors if failure_catalog_cls else 0,
                "by_category": failure_catalog_cls.by_category if failure_catalog_cls else {},
            },
            "extraction": {
                "total_errors": failure_catalog_extr.total_errors if failure_catalog_extr else 0,
                "by_category": failure_catalog_extr.by_category if failure_catalog_extr else {},
            },
        },
        "confidence_calibration": calibration,
    }


def generate_production_recommendations(
    final_report: Dict[str, Any],
    failure_catalogs: Tuple[FailureCatalog, FailureCatalog] | None = None,
) -> Dict[str, Any]:
    """DS-3.5: Actionable production-track recommendations."""
    targets = final_report.get("charter_targets", {})

    recommendations = {
        "immediate_actions": [],
        "before_production": [],
        "data_needs": [],
        "architecture_changes": [],
        "estimated_effort": "Medium (3–6 months to productionize)",
    }

    # Classification assessment
    cls_target = targets.get("classification_95pct", {})
    if cls_target.get("pass"):
        recommendations["immediate_actions"].append(
            "Classification at target — production model can use same architecture with more data."
        )
    else:
        gap = 0.95 - cls_target.get("achieved", 0)
        recommendations["data_needs"].append(
            f"Classification {gap:.1%} below target. Estimate {int(gap * 500)}–{int(gap * 1000)} "
            "additional labeled documents needed to close gap."
        )
        recommendations["architecture_changes"].append(
            "Consider LayoutLMv3 or DiT for layout-aware classification in production."
        )

    # Extraction assessment
    extr_target = targets.get("extraction_90pct", {})
    if extr_target.get("pass"):
        recommendations["immediate_actions"].append(
            "Extraction at target — production should add confidence-based human-in-the-loop."
        )
    else:
        gap = 0.90 - extr_target.get("achieved", 0)
        recommendations["data_needs"].append(
            f"Extraction {gap:.1%} below target. Need per-field ground truth for at least "
            f"50–100 documents per document type."
        )

    # Latency
    lat_target = targets.get("latency_5s", {})
    if not lat_target.get("pass"):
        recommendations["architecture_changes"].append(
            "Latency above 5s target. Production needs GPU inference, model quantization, "
            "or async processing with pre-loaded models."
        )

    # General production readiness
    recommendations["before_production"] = [
        "Replace regex extractor with fine-tuned LayoutLMv3 or Donut for robustness",
        "Add document pre-processing: deskew, denoise, contrast enhancement for scanned docs",
        "Implement confidence-based routing: high-confidence → auto, low-confidence → human review",
        "Set up model monitoring: drift detection on class distribution and field-value distributions",
        "Build labeling UI for continuous ground-truth collection in production",
        "Add PDF/A validation and corrupt-document handling at ingestion",
    ]

    recommendations["data_needs"].extend([
        "200+ labeled documents per document type for production-grade accuracy",
        "Quarterly re-labeling sample (5%) to detect document format drift",
        "Color Line CARGO real documents (not just anonymized subset) for full validation",
    ])

    return recommendations


def generate_presentation_outline(final_report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """DS-3.6: Generate a presentation outline (12 slides) from the final report."""
    targets = final_report.get("charter_targets", {})
    all_met = final_report.get("all_targets_met", False)

    return [
        {"slide": 1, "title": "Title Slide",
         "content": "Intelligent Document Processing PoC — Color Line CARGO\nFinal Results"},
        {"slide": 2, "title": "Problem & Approach",
         "content": "100 anonymized customs documents, 4 types, Python-based IDP pipeline"},
        {"slide": 3, "title": "Architecture Overview",
         "content": "OCR → Classify → Extract → Validate → JSON output pipeline"},
        {"slide": 4, "title": "Classification Results",
         "content": f"{targets.get('classification_95pct', {}).get('achieved', 0):.1%} accuracy"},
        {"slide": 5, "title": "Extraction Results",
         "content": f"{targets.get('extraction_90pct', {}).get('achieved', 0):.1%} field accuracy"},
        {"slide": 6, "title": "Latency Performance",
         "content": f"{targets.get('latency_5s', {}).get('achieved_ms', 0):.0f}ms avg per document"},
        {"slide": 7, "title": "Charter KPI Summary",
         "content": "ALL MET" if all_met else "Partial — see details"},
        {"slide": 8, "title": "Per-Document-Type Deep Dive",
         "content": "Bill of Lading / Customs Declaration / Commercial Invoice / Packing List breakdown"},
        {"slide": 9, "title": "Failure Analysis",
         "content": "Top error categories with root causes and examples"},
        {"slide": 10, "title": "Confidence Calibration",
         "content": "ECE score, reliability assessment, review threshold recommendation"},
        {"slide": 11, "title": "Limitations & Known Gaps",
         "content": "Student team, zero budget, open-source tools, 100 doc sample size"},
        {"slide": 12, "title": "Production Recommendations",
         "content": "Data needs, architecture changes, estimated 3–6 months to productionize"},
    ]


def mcnemar_test(y_true: List[str], y_pred_a: List[str],
                 y_pred_b: List[str]) -> Dict[str, Any]:
    """DS-3.2: McNemar's test for paired classifier comparison."""
    import numpy as np
    yt = np.array(y_true)
    a_correct = np.array(y_pred_a) == yt
    b_correct = np.array(y_pred_b) == yt

    # Contingency table: both correct, A-only correct, B-only correct, both wrong
    both_right = int(np.sum(a_correct & b_correct))
    a_only = int(np.sum(a_correct & ~b_correct))
    b_only = int(np.sum(~a_correct & b_correct))
    both_wrong = int(np.sum(~a_correct & ~b_correct))

    # McNemar's test statistic (with continuity correction)
    if a_only + b_only == 0:
        p_value = 1.0
        significant = False
    else:
        from scipy.stats import chi2
        stat = (abs(a_only - b_only) - 1) ** 2 / (a_only + b_only)
        p_value = float(1 - chi2.cdf(stat, 1))
        significant = p_value < 0.05

    return {
        "test": "McNemar",
        "contingency_table": {
            "both_correct": both_right,
            "model_a_only_correct": a_only,
            "model_b_only_correct": b_only,
            "both_wrong": both_wrong,
        },
        "statistic": round((abs(a_only - b_only) - 1) ** 2 / (a_only + b_only), 4)
            if (a_only + b_only) > 0 else 0.0,
        "p_value": round(p_value, 6),
        "significant_at_0.05": significant,
        "interpretation": (
            f"Model A correct on {a_only} cases where B failed, "
            f"B correct on {b_only} where A failed. "
            f"{'Significant difference' if significant else 'No significant difference'} "
            f"(p={p_value:.4f})."
        ),
    }


def generate_per_type_summaries(
    cls_eval: ClassificationEval,
    extraction_eval: ExtractionEval,
    y_true: List[str], y_pred: List[str],
    predictions: List[Dict[str, Any]],
    ground_truth: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """DS-3.4: Per-document-type one-page summaries with accuracy, extraction, failures."""
    unique_types = sorted(set(y_true))
    summaries = {}

    for doc_type in unique_types:
        # Indices for this document type
        indices = [i for i, t in enumerate(y_true) if t == doc_type]
        type_y_true = [y_true[i] for i in indices]
        type_y_pred = [y_pred[i] for i in indices]

        # Classification stats for this type
        type_acc = accuracy_score(type_y_true, type_y_pred)
        type_f1 = f1_score(type_y_true, type_y_pred, average="macro",
                           labels=[doc_type], zero_division=0)

        # Extraction stats
        type_preds = [predictions[i] for i in indices if i < len(predictions)]
        type_gts = [ground_truth[i] for i in indices if i < len(ground_truth)]

        field_stats = {}
        if type_preds and type_gts:
            all_fields = set()
            for gt in type_gts:
                all_fields.update(gt.keys())
            for field in sorted(all_fields):
                correct = 0
                total = 0
                for pred, gt in zip(type_preds, type_gts):
                    pv = pred.get(field)
                    tv = gt.get(field)
                    if tv is not None:
                        total += 1
                        if str(pv).strip().lower() == str(tv).strip().lower():
                            correct += 1
                field_stats[field] = {
                    "accuracy": round(correct / total, 4) if total > 0 else 0,
                    "samples": total,
                }

        # Error examples
        error_examples = []
        for i, idx in enumerate(indices):
            if type_y_true[i] != type_y_pred[i]:
                error_examples.append({
                    "index": idx,
                    "expected": type_y_true[i],
                    "predicted": type_y_pred[i],
                })
            if len(error_examples) >= 3:
                break

        summaries[doc_type] = {
            "doc_type": doc_type,
            "sample_count": len(indices),
            "classification_accuracy": round(type_acc, 4),
            "classification_f1": round(float(type_f1), 4),
            "extraction_field_stats": field_stats,
            "error_examples": error_examples[:3],
        }

    return summaries


def save_report(report: Dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str))
    logger.info("Report saved to %s", path)
    return path
