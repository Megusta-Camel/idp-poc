"""DS-1.2, DS-2.1: Document labeling tools for classification and extraction."""

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("idp_poc.labeling")


# ---------------------------------------------------------------------------
# DS-1.2: Classification labeling
# ---------------------------------------------------------------------------

@dataclass
class LabelingSummary:
    total_documents: int
    num_classes: int
    class_distribution: Dict[str, int]
    flagged_classes: List[str]  # classes with <10 docs
    unlabeled_documents: List[str]
    recommendations: List[str] = field(default_factory=list)


# Valid document type labels for this project
VALID_DOC_TYPES = {
    "bill_of_lading",
    "customs_declaration",
    "commercial_invoice",
    "packing_list",
}


def create_label_template(doc_ids: List[str], output_path: Path) -> Path:
    """Create a JSON template for manual labeling."""
    template = {
        "_instructions": (
            "Assign each document to one of: "
            + ", ".join(sorted(VALID_DOC_TYPES))
        ),
        "_created": "",
        "labels": {doc_id: "" for doc_id in sorted(doc_ids)},
    }
    from datetime import datetime
    template["_created"] = datetime.now().isoformat()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(template, indent=2))
    logger.info("Label template created at %s (%d documents)", output_path, len(doc_ids))
    return output_path


def validate_labels(labels: Dict[str, str]) -> LabelingSummary:
    """Validate a labeling dict. Checks class distribution, flags unknown classes."""
    if not labels:
        return LabelingSummary(
            total_documents=0, num_classes=0, class_distribution={},
            flagged_classes=[], unlabeled_documents=[], recommendations=["No labels provided"],
        )

    total = len(labels)
    unlabeled = [doc_id for doc_id, label in labels.items() if not label or label.strip() == ""]
    labeled = {k: v.strip().lower() for k, v in labels.items() if v and v.strip()}

    class_counts = Counter(labeled.values())
    unknown_classes = set(class_counts) - VALID_DOC_TYPES
    flagged = [cls for cls, count in class_counts.items() if count < 10]

    recommendations = []
    if unknown_classes:
        recommendations.append(
            f"Unknown classes found: {unknown_classes}. Valid: {sorted(VALID_DOC_TYPES)}"
        )
    if flagged:
        recommendations.append(
            f"Classes with <10 docs: {flagged}. Consider merging or requesting more data."
        )
    if unlabeled:
        recommendations.append(f"{len(unlabeled)} documents unlabeled — review before training.")
    if len(class_counts) < 2:
        recommendations.append("Only 1 class present — classification not meaningful.")

    return LabelingSummary(
        total_documents=total,
        num_classes=len(class_counts),
        class_distribution=dict(class_counts),
        flagged_classes=flagged,
        unlabeled_documents=unlabeled,
        recommendations=recommendations,
    )


def load_labels(path: str | Path) -> Dict[str, str]:
    """Load classification labels from JSON file."""
    path = Path(path)
    data = json.loads(path.read_text())
    # Support both {"labels": {...}} and direct {...} formats
    if "labels" in data:
        return data["labels"]
    # Filter out metadata keys
    return {k: v for k, v in data.items() if not k.startswith("_")}


def save_labels(labels: Dict[str, str], path: str | Path) -> Path:
    """Save classification labels to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"labels": labels}, indent=2))
    logger.info("Saved %d labels to %s", len(labels), path)
    return path


# ---------------------------------------------------------------------------
# DS-2.1: Extraction ground-truth labeling
# ---------------------------------------------------------------------------

def create_extraction_label_template(
    doc_ids: List[str],
    schema_doc_type: str,
    field_names: List[str],
    output_path: Path,
    field_descriptions: Dict[str, str] | None = None,
) -> Path:
    """Create a JSON template for manual extraction ground-truth labeling."""
    field_template = {f: "" for f in field_names}
    if field_descriptions:
        descriptions = {f: field_descriptions.get(f, f"Extract the {f}") for f in field_names}
    else:
        descriptions = {f: f"Extract the {f} from the document" for f in field_names}
    template = {
        "_instructions": f"Fill in ground-truth values for each field. Schema: {schema_doc_type}",
        "_field_descriptions": descriptions,
        "_created": "",
        "ground_truth": {doc_id: dict(field_template) for doc_id in sorted(doc_ids)},
    }
    from datetime import datetime
    template["_created"] = datetime.now().isoformat()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(template, indent=2))
    logger.info("Extraction label template saved to %s", output_path)
    return output_path


def load_extraction_labels(path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Load extraction ground-truth labels."""
    path = Path(path)
    data = json.loads(path.read_text())
    if "ground_truth" in data:
        return data["ground_truth"]
    return {k: v for k, v in data.items() if not k.startswith("_")}


def validate_extraction_labels(
    labels: Dict[str, Dict[str, Any]],
    required_fields: List[str],
) -> Dict[str, Any]:
    """Validate extraction ground-truth: check completeness, flag missing fields."""
    summary = {
        "total_documents": len(labels),
        "required_fields": required_fields,
        "completeness": {},
        "docs_with_missing": [],
    }

    for field in required_fields:
        present = sum(1 for doc in labels.values() if doc.get(field) not in (None, ""))
        summary["completeness"][field] = {
            "present": present,
            "total": len(labels),
            "rate": round(present / len(labels), 3) if labels else 0,
        }

    for doc_id, fields in labels.items():
        missing = [f for f in required_fields if fields.get(f) in (None, "")]
        if missing:
            summary["docs_with_missing"].append({"doc_id": doc_id, "missing_fields": missing})

    return summary


# ---------------------------------------------------------------------------
# Fuzzy tolerance rules for extraction matching (used in evaluation)
# ---------------------------------------------------------------------------

DEFAULT_TOLERANCES: Dict[str, str] = {
    "date": "date_1day",
    "number": "numeric_1pct",
    "currency": "numeric_1pct",
    "hs_code": "exact",
    "reference": "exact",
    "string": "exact",
}


def get_tolerances_for_schema(schema) -> Dict[str, str]:
    """Extract fuzzy tolerance rules from a DocumentTypeSchema."""
    tolerances = {}
    for field_def in schema.fields:
        ft = field_def.field_type.value
        if field_def.fuzzy_tolerance:
            tolerances[field_def.name] = field_def.fuzzy_tolerance
        elif ft in DEFAULT_TOLERANCES:
            tolerances[field_def.name] = DEFAULT_TOLERANCES[ft]
    return tolerances
