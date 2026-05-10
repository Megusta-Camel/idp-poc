"""Document classification: TF-IDF baseline, transformer fine-tuning, model registry."""

import logging
import pickle
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .utils import cuda_available as _cuda_available

logger = logging.getLogger("idp_poc.classification")


@dataclass
class ClassificationResult:
    doc_id: str
    predicted_class: str
    confidence: float
    all_probs: Dict[str, float]  # class_name -> probability
    inference_time_ms: float


# ---------------------------------------------------------------------------
# Base classifier interface
# ---------------------------------------------------------------------------

class BaseClassifier(ABC):
    @abstractmethod
    def train(self, texts: List[str], labels: List[str], val_texts: List[str] | None = None,
              val_labels: List[str] | None = None) -> Dict[str, Any]:
        """Train the classifier. Returns metrics dict."""

    @abstractmethod
    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """Return (predicted_class, confidence, {class: prob})."""

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist model to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> "BaseClassifier":
        """Load model from disk."""


# ---------------------------------------------------------------------------
# ML-1.4: TF-IDF + Logistic Regression baseline
# ---------------------------------------------------------------------------

class TfidfLogRegClassifier(BaseClassifier):
    """Fast, CPU-friendly baseline using TF-IDF features + Logistic Regression."""

    def __init__(self, max_features: int = 5000, ngram_range: Tuple[int, int] = (1, 2),
                 C: float = 1.0, max_iter: int = 1000, random_state: int = 42):
        self.pipeline = Pipeline([
            ("vectorizer", TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                stop_words="english",
                sublinear_tf=True,
            )),
            ("classifier", LogisticRegression(
                C=C, max_iter=max_iter, class_weight="balanced",
                random_state=random_state, n_jobs=-1,
            )),
        ])
        self.classes_: List[str] = []
        self.config = dict(max_features=max_features, ngram_range=ngram_range,
                           C=C, max_iter=max_iter)

    def train(self, texts: List[str], labels: List[str],
              val_texts: List[str] | None = None,
              val_labels: List[str] | None = None) -> Dict[str, Any]:
        self.classes_ = sorted(set(labels))
        start = time.perf_counter()
        self.pipeline.fit(texts, labels)
        train_time = time.perf_counter() - start

        metrics: Dict[str, Any] = {"train_time_sec": round(train_time, 2),
                                    "num_samples": len(texts),
                                    "num_classes": len(self.classes_)}

        if val_texts and val_labels:
            val_metrics = self._evaluate(val_texts, val_labels)
            metrics.update(val_metrics)

        logger.info("TF-IDF+LogReg trained: acc=%.3f (%d samples, %d classes)",
                     metrics.get("accuracy", 0), len(texts), len(self.classes_))
        return metrics

    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        probs = self.pipeline.predict_proba([text])[0]
        class_probs = {cls: float(p) for cls, p in zip(self.pipeline.classes_, probs)}
        best_idx = int(np.argmax(probs))
        return self.pipeline.classes_[best_idx], float(probs[best_idx]), class_probs

    def cross_validate(self, texts: List[str], labels: List[str],
                       n_folds: int = 5) -> Dict[str, Any]:
        """k-fold cross-validation. Returns mean ± std across folds."""
        from sklearn.model_selection import StratifiedKFold, cross_validate
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        scores = cross_validate(
            self.pipeline, texts, labels, cv=skf,
            scoring=["accuracy", "f1_macro", "f1_weighted"],
            return_train_score=True, n_jobs=-1,
        )
        return {
            "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
            "cv_accuracy_std": float(scores["test_accuracy"].std()),
            "cv_f1_macro_mean": float(scores["test_f1_macro"].mean()),
            "cv_f1_macro_std": float(scores["test_f1_macro"].std()),
            "cv_folds": n_folds,
            "cv_train_accuracy_mean": float(scores["train_accuracy"].mean()),
            "overfit_gap": float(scores["train_accuracy"].mean() - scores["test_accuracy"].mean()),
        }

    def _evaluate(self, texts: List[str], labels: List[str]) -> Dict[str, Any]:
        from sklearn.metrics import accuracy_score, classification_report, f1_score
        preds = self.pipeline.predict(texts)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "macro_f1": float(f1_score(labels, preds, average="macro")),
            "classification_report": classification_report(
                labels, preds, target_names=self.classes_, output_dict=True),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Saved TF-IDF+LogReg model to %s", path)

    @classmethod
    def load(cls, path: Path) -> "TfidfLogRegClassifier":
        with open(path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# ML-1.5: Transformer-based classifier
# ---------------------------------------------------------------------------

class TransformerClassifier(BaseClassifier):
    """Fine-tunes a HuggingFace transformer for document classification."""

    def __init__(self, model_name: str = "distilbert-base-uncased", max_length: int = 512,
                 batch_size: int = 8, learning_rate: float = 2e-5, epochs: int = 3,
                 warmup_steps: int = 100, device: str | None = None):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.warmup_steps = warmup_steps
        self.device = device or ("cuda" if _cuda_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self.classes_: List[str] = []
        self.id2label: Dict[int, str] = {}
        self.label2id: Dict[str, int] = {}

    def train(self, texts: List[str], labels: List[str],
              val_texts: List[str] | None = None,
              val_labels: List[str] | None = None) -> Dict[str, Any]:
        import torch
        from torch.utils.data import DataLoader
        from transformers import (AutoModelForSequenceClassification,
                                  AutoTokenizer, Trainer, TrainingArguments)

        self.classes_ = sorted(set(labels))
        self.label2id = {c: i for i, c in enumerate(self.classes_)}
        self.id2label = {i: c for c, i in self.label2id.items()}

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=len(self.classes_),
            id2label=self.id2label,
            label2id=self.label2id,
        ).to(self.device)

        train_enc = self._tokenize(texts, [self.label2id[l] for l in labels])

        training_args = TrainingArguments(
            output_dir="./.tmp_trainer",
            num_train_epochs=self.epochs,
            per_device_train_batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            warmup_steps=self.warmup_steps,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            remove_unused_columns=False,
        )

        datasets = {"train": train_enc}
        eval_dataset = None
        if val_texts and val_labels:
            eval_dataset = self._tokenize(val_texts, [self.label2id[l] for l in val_labels])

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_enc,
            eval_dataset=eval_dataset,
        )

        start = time.perf_counter()
        trainer.train()
        train_time = time.perf_counter() - start

        metrics: Dict[str, Any] = {"train_time_sec": round(train_time, 2),
                                    "num_samples": len(texts),
                                    "num_classes": len(self.classes_),
                                    "model_name": self.model_name}

        if val_texts and val_labels:
            preds = trainer.predict(eval_dataset) if eval_dataset else None
            if preds is not None:
                val_metrics = self._compute_metrics(preds, val_labels)
                metrics.update(val_metrics)

        logger.info("Transformer trained: acc=%.3f (%s)",
                     metrics.get("accuracy", 0), self.model_name)
        return metrics

    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        import torch
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call train() or load() first.")

        enc = self.tokenizer(text, truncation=True, padding=True,
                             max_length=self.max_length, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            logits = self.model(**enc).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        class_probs = {self.id2label[i]: float(p) for i, p in enumerate(probs)}
        best_idx = int(np.argmax(probs))
        return self.id2label[best_idx], float(probs[best_idx]), class_probs

    def _tokenize(self, texts: List[str], labels: List[int]):
        import torch
        enc = self.tokenizer(texts, truncation=True, padding=True,
                             max_length=self.max_length, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc

    def _compute_metrics(self, preds, labels: List[str]) -> Dict[str, Any]:
        import numpy as np
        from sklearn.metrics import accuracy_score, f1_score
        if hasattr(preds, "predictions"):
            pred_labels = np.argmax(preds.predictions, axis=-1).tolist()
        else:
            pred_labels = list(preds)
        return {
            "accuracy": float(accuracy_score(labels, pred_labels)),
            "macro_f1": float(f1_score(labels, pred_labels, average="macro")),
        }

    def save(self, path: Path) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("No model to save.")
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path))
        self.tokenizer.save_pretrained(str(path))
        # Save class mapping
        import json
        with open(path / "class_map.json", "w") as f:
            json.dump(self.id2label, f)
        logger.info("Saved transformer model to %s", path)

    @classmethod
    def load(cls, path: Path) -> "TransformerClassifier":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import json
        obj = cls.__new__(cls)
        obj.model_name = str(path)
        obj.model = AutoModelForSequenceClassification.from_pretrained(str(path))
        obj.tokenizer = AutoTokenizer.from_pretrained(str(path))
        with open(path / "class_map.json") as f:
            raw = json.load(f)
            obj.id2label = {int(k): v for k, v in raw.items()}
        obj.label2id = {v: k for k, v in obj.id2label.items()}
        obj.classes_ = list(obj.label2id.keys())
        return obj


# ---------------------------------------------------------------------------
# ML-1.6: Model registry / Predictor
# ---------------------------------------------------------------------------

class ClassifierPredictor:
    """Unified prediction interface over any BaseClassifier. Handles model loading,
    prediction, and serialization of results."""

    def __init__(self, model: BaseClassifier | None = None):
        self.model = model

    def load_model(self, path: Path, model_type: str = "tfidf_logreg") -> None:
        if model_type == "tfidf_logreg":
            self.model = TfidfLogRegClassifier.load(path)
        elif model_type == "transformer":
            self.model = TransformerClassifier.load(path)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
        logger.info("Loaded %s classifier from %s", model_type, path)

    def predict(self, doc_id: str, text: str) -> ClassificationResult:
        if self.model is None:
            raise RuntimeError("No model loaded.")
        start = time.perf_counter()
        pred_class, confidence, all_probs = self.model.predict(text)
        elapsed = (time.perf_counter() - start) * 1000
        return ClassificationResult(
            doc_id=doc_id,
            predicted_class=pred_class,
            confidence=confidence,
            all_probs=all_probs,
            inference_time_ms=elapsed,
        )

    @staticmethod
    def train_baseline(texts: List[str], labels: List[str],
                       val_texts: List[str] | None = None,
                       val_labels: List[str] | None = None,
                       **kwargs) -> TfidfLogRegClassifier:
        model = TfidfLogRegClassifier(**kwargs)
        model.train(texts, labels, val_texts, val_labels)
        return model

    @staticmethod
    def train_transformer(texts: List[str], labels: List[str],
                          val_texts: List[str] | None = None,
                          val_labels: List[str] | None = None,
                          **kwargs) -> TransformerClassifier:
        model = TransformerClassifier(**kwargs)
        model.train(texts, labels, val_texts, val_labels)
        return model


