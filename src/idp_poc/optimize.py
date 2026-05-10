"""ML-3.1, ML-3.2, ML-3.3: Model optimization, extraction tuning, latency optimization."""

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("idp_poc.optimize")


# ---------------------------------------------------------------------------
# ML-3.1: Classification model hyperparameter tuning
# ---------------------------------------------------------------------------

def tune_classification_baseline(
    train_texts: List[str], train_labels: List[str],
    val_texts: List[str], val_labels: List[str],
) -> Dict[str, Any]:
    """Grid-search hyperparameter tuning for TF-IDF + LogReg baseline."""
    from sklearn.model_selection import ParameterGrid

    from .classification import TfidfLogRegClassifier

    param_grid = ParameterGrid({
        "max_features": [3000, 5000, 10000],
        "ngram_range": [(1, 1), (1, 2), (1, 3)],
        "C": [0.1, 1.0, 10.0],
    })

    best_acc = 0.0
    best_params = {}
    best_model = None
    results = []

    for params in param_grid:
        model = TfidfLogRegClassifier(**params, max_iter=2000)
        metrics = model.train(train_texts, train_labels, val_texts, val_labels)
        acc = metrics.get("accuracy", 0)
        results.append({"params": params, "accuracy": acc, "macro_f1": metrics.get("macro_f1", 0)})

        if acc > best_acc:
            best_acc = acc
            best_params = dict(params)
            best_model = model

    logger.info("Tuned TF-IDF+LogReg: best acc=%.3f with %s", best_acc, best_params)
    return {
        "best_accuracy": best_acc,
        "best_params": best_params,
        "all_results": sorted(results, key=lambda r: r["accuracy"], reverse=True),
        "model": best_model,
    }


def tune_classification_transformer(
    train_texts: List[str], train_labels: List[str],
    val_texts: List[str], val_labels: List[str],
) -> Dict[str, Any]:
    """Lightweight tuning for transformer classifier (learning rate + epochs)."""
    from .classification import TransformerClassifier

    lr_options = [5e-5, 2e-5, 1e-5]
    epoch_options = [2, 3, 4]
    best_acc = 0.0
    best_config = {}
    results = []

    for lr in lr_options:
        for epochs in epoch_options:
            try:
                model = TransformerClassifier(
                    learning_rate=lr,
                    epochs=epochs,
                    warmup_steps=min(100, len(train_texts) // 4),
                )
                metrics = model.train(train_texts, train_labels, val_texts, val_labels)
                acc = metrics.get("accuracy", 0)
                results.append({"lr": lr, "epochs": epochs, "accuracy": acc})

                if acc > best_acc:
                    best_acc = acc
                    best_config = {"learning_rate": lr, "epochs": epochs}
            except Exception as e:
                logger.warning("Transformer tuning failed for lr=%s epochs=%d: %s", lr, epochs, e)

    logger.info("Tuned transformer: best acc=%.3f with %s", best_acc, best_config)
    return {
        "best_accuracy": best_acc,
        "best_config": best_config,
        "all_results": sorted(results, key=lambda r: r["accuracy"], reverse=True),
    }


# ---------------------------------------------------------------------------
# ML-3.3: Latency optimization
# ---------------------------------------------------------------------------

@dataclass
class LatencyProfile:
    stage: str
    mean_ms: float
    median_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float


def profile_pipeline(pipeline_fn, documents: List[Any], n_warmup: int = 2,
                     n_runs: int = 3) -> List[LatencyProfile]:
    """Profile pipeline stages across multiple documents and runs."""
    all_timings: Dict[str, List[float]] = {}

    for i, doc in enumerate(documents):
        if i < n_warmup:
            pipeline_fn(doc)  # warmup
            continue

        for run in range(n_runs):
            result = pipeline_fn(doc)
            for stage, ms in result.timing.items():
                all_timings.setdefault(stage, []).append(ms)

    profiles = []
    for stage, times in sorted(all_timings.items()):
        arr = np.array(times)
        profiles.append(LatencyProfile(
            stage=stage,
            mean_ms=float(np.mean(arr)),
            median_ms=float(np.median(arr)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
            min_ms=float(np.min(arr)),
            max_ms=float(np.max(arr)),
        ))

    return profiles


def quantize_model(model_path: Path, output_path: Path) -> Path:
    """Apply INT8 dynamic quantization to a transformer model for latency reduction."""
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(str(model_path))
    quantized = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    torch.save(quantized.state_dict(), output_path / "pytorch_model.bin")
    logger.info("Quantized model saved to %s", output_path)
    return output_path


def optimize_pipeline_config(config: Dict[str, Any], profile: List[LatencyProfile]
                             ) -> Dict[str, Any]:
    """Suggest config changes based on latency profile to hit <5 sec target."""
    total_mean = sum(p.mean_ms for p in profile)
    suggestions = []

    if total_mean > 5000:
        # Identify biggest bottleneck
        sorted_profiles = sorted(profile, key=lambda p: p.mean_ms, reverse=True)
        bottleneck = sorted_profiles[0]
        suggestions.append(
            f"Bottleneck: {bottleneck.stage} ({bottleneck.mean_ms:.0f} ms). "
            f"Consider model quantization, smaller model, or parallelization."
        )

        for p in sorted_profiles:
            if p.stage == "ocr_ms" and p.mean_ms > 2000:
                suggestions.append(
                    "OCR >2s: reduce DPI from 300 to 200, or use pdfplumber for PDFs with embedded text."
                )
            if p.stage == "extraction_ms" and p.mean_ms > 2000:
                suggestions.append(
                    "Extraction >2s: switch from LLM to regex extractor, or limit context length."
                )
            if p.stage == "classification_ms" and p.mean_ms > 500:
                suggestions.append(
                    "Classification >500ms: consider model quantization or TF-IDF fallback."
                )

    return {
        "total_mean_ms": round(total_mean, 1),
        "target_ms": 5000,
        "gap_ms": round(max(0, total_mean - 5000), 1),
        "within_target": total_mean <= 5000,
        "suggestions": suggestions,
        "profile": [
            {"stage": p.stage, "mean_ms": round(p.mean_ms, 1), "p95_ms": round(p.p95_ms, 1)}
            for p in profile
        ],
    }
