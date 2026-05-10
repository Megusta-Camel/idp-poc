"""Shared utilities: config loading, timing, logging."""

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger("idp_poc")


def setup_logging(level: int = logging.INFO, log_file: str | None = None) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_file)] if log_file else [logging.StreamHandler()],
    )


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if path.suffix in (".yaml", ".yml"):
        with open(path) as f:
            return yaml.safe_load(f)
    if path.suffix == ".json":
        with open(path) as f:
            return json.load(f)
    raise ValueError(f"Unsupported config format: {path.suffix}")


def load_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str, ensure_ascii=False)


@contextmanager
def timer(name: str, timing_store: Dict[str, float] | None = None):
    """Context manager to measure and optionally store elapsed time in ms."""
    start = time.perf_counter()
    yield
    elapsed_ms = (time.perf_counter() - start) * 1000
    if timing_store is not None:
        timing_store[name] = elapsed_ms
    logger.debug("%s: %.1f ms", name, elapsed_ms)


def resolve_path(config: Dict[str, Any], *keys: str, relative_to: Path | None = None) -> Path:
    """Resolve a dotted config key to an absolute path."""
    d = config
    for k in keys:
        d = d[k]
    p = Path(d)
    if not p.is_absolute() and relative_to is not None:
        p = relative_to / p
    return p


# ---------------------------------------------------------------------------
# Shared utility functions (consolidated from duplicate definitions)
# ---------------------------------------------------------------------------

def cuda_available() -> bool:
    """Check if CUDA GPU is available via PyTorch."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def fuzzy_date_match(pred: str, true: str, tolerance_days: int = 1) -> bool:
    """Check if two date strings match within tolerance_days."""
    try:
        from dateutil.parser import parse
        p_dt = parse(pred, fuzzy=True).date()
        t_dt = parse(true, fuzzy=True).date()
        return abs((p_dt - t_dt).days) <= tolerance_days
    except Exception:
        return pred.strip().lower() == true.strip().lower()


def fuzzy_numeric_match(pred: str, true: str, tolerance_pct: float = 1.0) -> bool:
    """Check if two numeric strings match within tolerance_pct percent."""
    try:
        pn = float(str(pred).replace(",", "").replace(" ", ""))
        tn = float(str(true).replace(",", "").replace(" ", ""))
        if tn == 0:
            return pn == 0
        return abs(pn - tn) / abs(tn) <= (tolerance_pct / 100)
    except (ValueError, TypeError):
        return False


def fuzzy_match(pred: Any, true: Any, tolerance: str) -> bool:
    """Generic fuzzy match dispatcher by tolerance type."""
    if pred is None and true is None:
        return True
    if pred is None or true is None:
        return False
    pred_s = str(pred).strip().lower()
    true_s = str(true).strip().lower()
    if tolerance == "exact":
        return pred_s == true_s
    if "date" in tolerance:
        return fuzzy_date_match(pred_s, true_s)
    if "numeric" in tolerance or "pct" in tolerance:
        return fuzzy_numeric_match(pred_s, true_s)
    return pred_s == true_s


def categorize_error(pred: Any, true: Any) -> str:
    """Categorize an extraction error by type."""
    if pred is None:
        return "missing_prediction"
    if true is None:
        return "missing_ground_truth"
    pred_s = str(pred).strip()
    true_s = str(true).strip()
    if pred_s == "":
        return "empty_prediction"
    if pred_s.lower() == true_s.lower():
        return "case_mismatch"
    if true_s.lower() in pred_s.lower() or pred_s.lower() in true_s.lower():
        return "partial_match"
    return "complete_mismatch"


def levenshtein_distance(a, b) -> int:
    """Levenshtein edit distance between two sequences."""
    if len(a) < len(b):
        return levenshtein_distance(b, a)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(
                prev[j + 1] + 1,
                curr[j] + 1,
                prev[j] + (0 if ca == cb else 1),
            ))
        prev = curr
    return prev[-1]
