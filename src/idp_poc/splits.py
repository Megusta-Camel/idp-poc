"""DS-1.3: Stratified train/val/test split at document level."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

logger = logging.getLogger("idp_poc.splits")


def create_stratified_split(
    labels: Dict[str, str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
    test_ratio: float = 0.10,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Create a stratified train/val/test split at the document level.
    Ensures class proportions are preserved in each split and no document
    appears in more than one split."""

    doc_ids = sorted(labels.keys())
    y = [labels[doc_id] for doc_id in doc_ids]

    # Validate ratios
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 0.01:
        raise ValueError(f"Ratios must sum to 1.0, got {total}")

    # First split: separate test
    X_temp, X_test, y_temp, y_test = train_test_split(
        doc_ids, y,
        test_size=test_ratio,
        random_state=random_state,
        stratify=y,
    )

    # Second split: train/val from remaining
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_ratio_adjusted,
        random_state=random_state,
        stratify=y_temp,
    )

    split = {
        "created": "",
        "random_state": random_state,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "counts": {
            "train": len(X_train), "val": len(X_val), "test": len(X_test),
            "total": len(doc_ids),
        },
        "train": sorted(X_train),
        "val": sorted(X_val),
        "test": sorted(X_test),
        "class_distribution": {
            "train": _class_counts(y_train),
            "val": _class_counts(y_val),
            "test": _class_counts(y_test),
            "full": _class_counts(y),
        },
    }

    from datetime import datetime
    split["created"] = datetime.now().isoformat()

    # Sanity checks
    all_ids = set(split["train"] + split["val"] + split["test"])
    assert len(all_ids) == len(doc_ids), "Split lost documents!"
    assert set(split["train"]).isdisjoint(split["val"]), "Train/val overlap!"
    assert set(split["train"]).isdisjoint(split["test"]), "Train/test overlap!"
    assert set(split["val"]).isdisjoint(split["test"]), "Val/test overlap!"

    logger.info("Split created: %d train / %d val / %d test (%d total, %d classes)",
                len(X_train), len(X_val), len(X_test), len(doc_ids),
                len(set(y)))

    return split


def save_split(split: Dict[str, Any], path: str | Path) -> Path:
    """Save split definition to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2))
    logger.info("Split saved to %s", path)
    return path


def load_split(path: str | Path) -> Dict[str, Any]:
    """Load split definition from JSON."""
    return json.loads(Path(path).read_text())


def get_docs_for_split(split: Dict[str, Any], split_name: str) -> List[str]:
    """Return list of doc_ids for a given split ('train', 'val', 'test')."""
    if split_name not in ("train", "val", "test"):
        raise ValueError(f"Invalid split name: {split_name}")
    return split[split_name]


def validate_split_integrity(split: Dict[str, Any]) -> List[str]:
    """Check a split for data leakage and class balance issues. Returns warnings."""
    warnings = []

    # Check no overlap
    train_set = set(split["train"])
    val_set = set(split["val"])
    test_set = set(split["test"])

    if train_set & val_set:
        warnings.append("Train/val overlap detected!")
    if train_set & test_set:
        warnings.append("Train/test overlap detected!")
    if val_set & test_set:
        warnings.append("Val/test overlap detected!")

    # Check class balance
    full_dist = split.get("class_distribution", {}).get("full", {})
    for split_name in ("train", "val", "test"):
        dist = split.get("class_distribution", {}).get(split_name, {})
        for cls, full_count in full_dist.items():
            expected_ratio = full_count / split["counts"]["total"]
            actual_ratio = dist.get(cls, 0) / split["counts"][split_name]
            if abs(actual_ratio - expected_ratio) > 0.15:
                warnings.append(
                    f"Class '{cls}' in {split_name}: expected {expected_ratio:.1%}, "
                    f"got {actual_ratio:.1%}"
                )

    return warnings


def _class_counts(labels: List[str]) -> Dict[str, int]:
    """Count labels per class."""
    from collections import Counter
    return dict(Counter(labels))
