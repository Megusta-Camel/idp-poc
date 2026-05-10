"""DS-1.1, DS-1.4: Exploratory data analysis and OCR quality evaluation."""

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .utils import levenshtein_distance as _levenshtein

logger = logging.getLogger("idp_poc.eda")


@dataclass
class DocumentStats:
    doc_id: str
    file_path: str
    suffix: str
    file_size_kb: float
    num_pages: int
    has_embedded_text: bool
    ocr_mean_confidence: float = 0.0
    ocr_text_length: int = 0
    is_scanned: bool = False


@dataclass
class EDASummary:
    num_documents: int
    total_pages: int
    total_size_mb: float
    file_types: Dict[str, int]
    pages_distribution: Dict[str, float]  # min, max, mean, median, p95
    size_distribution: Dict[str, float]
    scanned_vs_embedded: Dict[str, int]
    ocr_confidence_summary: Dict[str, float]
    low_quality_docs: List[str]  # doc_ids flagged for poor OCR
    recommendations: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# DS-1.1: Document-level EDA
# ---------------------------------------------------------------------------

def analyze_raw_documents(raw_dir: str | Path) -> EDASummary:
    """Analyze all documents in raw_dir and produce summary statistics."""
    raw_dir = Path(raw_dir)
    docs: List[DocumentStats] = []

    for filepath in sorted(raw_dir.rglob("*")):
        if not filepath.is_file():
            continue
        suffix = filepath.suffix.lower()
        if suffix not in {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}:
            continue

        doc_id = filepath.stem
        file_size_kb = filepath.stat().st_size / 1024

        num_pages = 1
        if suffix == ".pdf":
            try:
                import fitz
                pdf = fitz.open(filepath)
                num_pages = pdf.page_count
                pdf.close()
            except Exception:
                num_pages = 0

        docs.append(DocumentStats(
            doc_id=doc_id,
            file_path=str(filepath),
            suffix=suffix,
            file_size_kb=round(file_size_kb, 1),
            num_pages=num_pages,
            has_embedded_text=False,  # filled after OCR
        ))

    if not docs:
        return EDASummary(num_documents=0, total_pages=0, total_size_mb=0,
                          file_types={}, pages_distribution={}, size_distribution={},
                          scanned_vs_embedded={}, ocr_confidence_summary={},
                          low_quality_docs=[])

    pages_arr = np.array([d.num_pages for d in docs])
    sizes_arr = np.array([d.file_size_kb for d in docs])
    file_types = Counter(d.suffix for d in docs)

    recommendations = []
    if np.mean(pages_arr) > 10:
        recommendations.append("Average page count >10 — consider page-level or chunk-level classification")
    if file_types.get(".pdf", 0) < len(docs) * 0.5:
        recommendations.append("Less than 50% PDFs — expect more OCR errors on image formats")
    if any(d.num_pages == 0 for d in docs):
        recommendations.append("Some documents have 0 pages (corrupt/unreadable) — investigate before OCR")

    return EDASummary(
        num_documents=len(docs),
        total_pages=int(pages_arr.sum()),
        total_size_mb=round(sizes_arr.sum() / 1024, 2),
        file_types=dict(file_types),
        pages_distribution={
            "min": int(pages_arr.min()), "max": int(pages_arr.max()),
            "mean": round(float(pages_arr.mean()), 1),
            "median": round(float(np.median(pages_arr)), 1),
            "p95": round(float(np.percentile(pages_arr, 95)), 1),
        },
        size_distribution={
            "min_kb": round(float(sizes_arr.min()), 1),
            "max_kb": round(float(sizes_arr.max()), 1),
            "mean_kb": round(float(sizes_arr.mean()), 1),
            "median_kb": round(float(np.median(sizes_arr)), 1),
        },
        scanned_vs_embedded={"scanned": 0, "embedded_text": 0, "unknown": len(docs)},
        ocr_confidence_summary={},
        low_quality_docs=[],
        recommendations=recommendations,
    )


# ---------------------------------------------------------------------------
# DS-1.4: OCR quality evaluation
# ---------------------------------------------------------------------------

def evaluate_ocr_quality(
    ocr_results_dir: str | Path,
    ground_truth_dir: str | Path | None = None,
    confidence_threshold: float = 60.0,
) -> Dict[str, Any]:
    """Evaluate OCR output quality. Compute confidence stats and flag low-quality docs.
    If ground-truth transcriptions available, compute CER/WER."""
    ocr_dir = Path(ocr_results_dir)
    quality_report: Dict[str, Any] = {
        "docs_evaluated": 0,
        "mean_confidence": 0.0,
        "median_confidence": 0.0,
        "low_confidence_docs": [],
        "per_page_stats": {},
    }

    doc_confidences = []
    all_page_confs = []

    for ocr_file in sorted(ocr_dir.glob("*.json")):
        try:
            data = json.loads(ocr_file.read_text())
        except (json.JSONDecodeError, OSError):
            continue

        doc_id = data.get("doc_id", ocr_file.stem)
        pages = data.get("pages", [])
        page_confs = [p.get("confidence", 0) for p in pages]
        doc_mean = float(np.mean(page_confs)) if page_confs else 0.0

        doc_confidences.append(doc_mean)
        all_page_confs.extend(page_confs)

        quality_report["docs_evaluated"] += 1

        if doc_mean < confidence_threshold:
            quality_report["low_confidence_docs"].append({
                "doc_id": doc_id,
                "mean_confidence": round(doc_mean, 1),
                "num_pages": len(pages),
                "is_scanned": data.get("is_scanned", False),
            })

    if doc_confidences:
        arr = np.array(doc_confidences)
        quality_report["mean_confidence"] = round(float(arr.mean()), 1)
        quality_report["median_confidence"] = round(float(np.median(arr)), 1)
        quality_report["p25_confidence"] = round(float(np.percentile(arr, 25)), 1)
        quality_report["p75_confidence"] = round(float(np.percentile(arr, 75)), 1)
        quality_report["docs_below_threshold"] = len(quality_report["low_confidence_docs"])

    if all_page_confs:
        page_arr = np.array(all_page_confs)
        quality_report["per_page_stats"] = {
            "total_pages": len(page_arr),
            "mean_confidence": round(float(page_arr.mean()), 1),
            "median_confidence": round(float(np.median(page_arr)), 1),
        }

    # CER/WER if ground truth available
    if ground_truth_dir:
        gt_dir = Path(ground_truth_dir)
        cer_scores, wer_scores = _compute_cer_wer(ocr_dir, gt_dir)
        quality_report["cer"] = {
            "mean": round(float(np.mean(cer_scores)), 4) if cer_scores else None,
            "median": round(float(np.median(cer_scores)), 4) if cer_scores else None,
            "samples": len(cer_scores),
        }
        quality_report["wer"] = {
            "mean": round(float(np.mean(wer_scores)), 4) if wer_scores else None,
            "median": round(float(np.median(wer_scores)), 4) if wer_scores else None,
            "samples": len(wer_scores),
        }

    return quality_report


def _compute_cer_wer(ocr_dir: Path, gt_dir: Path) -> Tuple[List[float], List[float]]:
    """Compute Character Error Rate and Word Error Rate."""
    cer_scores = []
    wer_scores = []

    for gt_file in gt_dir.glob("*.txt"):
        doc_id = gt_file.stem
        ocr_file = ocr_dir / f"{doc_id}.json"
        if not ocr_file.exists():
            continue

        try:
            ocr_data = json.loads(ocr_file.read_text())
        except (json.JSONDecodeError, OSError):
            continue

        gt_text = gt_file.read_text().strip()
        ocr_text = " ".join(
            p.get("text", "") for p in ocr_data.get("pages", [])
        ).strip()

        if not gt_text or not ocr_text:
            continue

        cer_scores.append(_char_error_rate(ocr_text, gt_text))
        wer_scores.append(_word_error_rate(ocr_text, gt_text))

    return cer_scores, wer_scores


def _char_error_rate(pred: str, truth: str) -> float:
    """Levenshtein-based Character Error Rate."""
    if not truth:
        return 1.0 if pred else 0.0
    d = _levenshtein(pred, truth)
    return d / len(truth)


def _word_error_rate(pred: str, truth: str) -> float:
    """Word-level error rate."""
    pred_words = pred.split()
    truth_words = truth.split()
    if not truth_words:
        return 1.0 if pred_words else 0.0
    d = _levenshtein(pred_words, truth_words)
    return d / len(truth_words)


def flag_systematic_ocr_errors(quality_report: Dict[str, Any]) -> List[str]:
    """Identify systematic OCR failure patterns from quality data."""
    flags = []
    if quality_report.get("mean_confidence", 100) < 50:
        flags.append("Mean OCR confidence <50 — likely poor scan quality or wrong language")
    if quality_report.get("docs_below_threshold", 0) > quality_report.get("docs_evaluated", 1) * 0.3:
        flags.append(">30% documents below confidence threshold — review document source quality")
    if quality_report.get("cer", {}).get("mean", 0) > 0.1:
        flags.append("Mean CER >10% — OCR errors will impact extraction accuracy")
    return flags
