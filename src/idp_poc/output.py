"""ML-3.4: Final structured JSON output format and serialization."""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .pipeline import PipelineResult


# ---------------------------------------------------------------------------
# Final output schema (matches charter deliverable spec)
# ---------------------------------------------------------------------------

OUTPUT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "IDP PoC Pipeline Output",
    "version": "1.0",
    "type": "object",
    "properties": {
        "doc_id": {"type": "string"},
        "timestamp": {"type": "string", "format": "date-time"},
        "file_path": {"type": "string"},
        "classification": {
            "type": "object",
            "properties": {
                "type": {"type": "string"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "all_probs": {"type": "object"},
            },
        },
        "extraction": {
            "type": "object",
            "properties": {
                "doc_type": {"type": "string"},
                "fields": {"type": "object"},
            },
        },
        "timing": {
            "type": "object",
            "properties": {
                "ocr_ms": {"type": "number"},
                "classification_ms": {"type": "number"},
                "extraction_ms": {"type": "number"},
                "validation_ms": {"type": "number"},
            },
        },
        "errors": {"type": "array", "items": {"type": "string"}},
    },
}


def format_output(result: PipelineResult, include_ocr_text: bool = False,
                  include_page_breakdown: bool = False) -> Dict[str, Any]:
    """Format a single PipelineResult into the final JSON structure."""
    output: Dict[str, Any] = {
        "doc_id": result.doc_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "file_path": result.file_path,
        "classification": {
            "type": result.classification.predicted_class,
            "confidence": round(result.classification.confidence, 4),
            "all_probs": {
                k: round(v, 4) for k, v in result.classification.all_probs.items()
            },
        } if result.classification else None,
        "extraction": {
            "doc_type": result.extraction.doc_type,
            "fields": {
                name: {
                    "value": f.normalized_value,
                    "raw": f.raw_value,
                    "confidence": round(f.confidence, 4),
                    "is_valid": f.is_valid,
                    "validation_reason": f.validation_reason,
                }
                for name, f in result.extraction.fields.items()
                if not name.startswith("_")  # skip internal fields
            },
        } if result.extraction else None,
        "timing": {
            "ocr_ms": round(result.timing.get("ocr_ms", 0), 1),
            "classification_ms": round(result.timing.get("classification_ms", 0), 1),
            "extraction_ms": round(result.timing.get("extraction_ms", 0), 1),
            "validation_ms": round(result.timing.get("validation_ms", 0), 1),
            "total_ms": round(result.total_time_ms, 1),
        },
        "errors": result.errors,
    }

    if include_ocr_text and result.ocr:
        output["ocr_text"] = result.ocr.full_text
        if include_page_breakdown:
            output["ocr_pages"] = result.ocr.to_dict()["pages"]

    return output


def format_batch(results: List[PipelineResult], include_ocr_text: bool = False,
                 include_page_breakdown: bool = False) -> Dict[str, Any]:
    """Format multiple PipelineResults with a summary header."""
    per_doc = [format_output(r, include_ocr_text, include_page_breakdown)
               for r in results]

    total_ms = sum(r.total_time_ms for r in results)
    n = len(results) if results else 1

    return {
        "run_metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "num_documents": len(results),
            "num_errors": sum(1 for r in results if r.errors),
            "aggregate_timing": {
                "total_ms": round(total_ms, 1),
                "mean_ms_per_doc": round(total_ms / n, 1),
            },
        },
        "documents": per_doc,
    }


def save_output(results: List[PipelineResult], output_path: Path,
                include_ocr_text: bool = False,
                include_page_breakdown: bool = False) -> Path:
    """Save pipeline results to a JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = format_batch(results, include_ocr_text, include_page_breakdown)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)

    return output_path


def save_per_document(results: List[PipelineResult], output_dir: Path,
                      include_ocr_text: bool = False) -> List[Path]:
    """Save each document result as a separate JSON file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for result in results:
        doc_path = output_dir / f"{result.doc_id}.json"
        data = format_output(result, include_ocr_text)
        with open(doc_path, "w") as f:
            json.dump(data, f, indent=2, default=str, ensure_ascii=False)
        paths.append(doc_path)

    return paths
