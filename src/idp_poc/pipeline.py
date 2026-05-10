"""ML-2.6: End-to-end pipeline — document → classify → extract → validated output."""

import logging
import time
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

from .classification import ClassificationResult, ClassifierPredictor
from .extraction import ExtractionResult, FieldExtractor
from .loader import DocumentLoader, RawDocument
from .ocr import OCRProcessor, OCRResult
from .schema import get_schema
from .validators import validate_extracted_fields

logger = logging.getLogger("idp_poc.pipeline")

T = TypeVar("T")


def retry(max_attempts: int = 3, delay_sec: float = 1.0,
          backoff: float = 2.0, exceptions: tuple = (Exception,)):
    """DO-2.5: Retry decorator with exponential backoff for OCR and inference stages."""
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc = None
            current_delay = delay_sec
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exc = e
                    if attempt < max_attempts:
                        logger.warning(
                            "%s attempt %d/%d failed: %s. Retrying in %.1fs...",
                            func.__name__, attempt, max_attempts, e, current_delay,
                        )
                        time.sleep(current_delay)
                        current_delay *= backoff
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator


@dataclass
class PipelineResult:
    doc_id: str
    file_path: str
    ocr: Optional[OCRResult] = None
    classification: Optional[ClassificationResult] = None
    extraction: Optional[ExtractionResult] = None
    timing: Dict[str, float] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    @property
    def total_time_ms(self) -> float:
        return sum(self.timing.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "file_path": self.file_path,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "classification": {
                "type": self.classification.predicted_class,
                "confidence": self.classification.confidence,
                "all_probs": self.classification.all_probs,
            } if self.classification else None,
            "extraction": {
                "doc_type": self.extraction.doc_type,
                "fields": {
                    name: {
                        "value": f.normalized_value,
                        "raw": f.raw_value,
                        "confidence": f.confidence,
                        "is_valid": f.is_valid,
                        "validation_reason": f.validation_reason,
                    }
                    for name, f in self.extraction.fields.items()
                },
            } if self.extraction else None,
            "timing": {k: round(v, 1) for k, v in self.timing.items()},
            "errors": self.errors,
        }


class IDPPipeline:
    """Orchestrates the full document processing flow."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.loader = DocumentLoader(config["data"]["raw_dir"])
        self.ocr = OCRProcessor(config)
        self.classifier = ClassifierPredictor()
        self.extractor = FieldExtractor(config)
        self._classifier_loaded = False

    def load_classifier(self, model_path: str | Path, model_type: str = "tfidf_logreg") -> None:
        self.classifier.load_model(Path(model_path), model_type)
        self._classifier_loaded = True
        logger.info("Loaded %s classifier from %s", model_type, model_path)

    def process_document(self, doc: RawDocument) -> PipelineResult:
        """Run full pipeline on a single document with retry logic on transient failures."""
        result = PipelineResult(doc_id=doc.doc_id, file_path=str(doc.path))

        # Stage 1: OCR with retry (DO-2.5)
        t0 = time.perf_counter()
        ocr_result = None
        for attempt in range(3):
            try:
                ocr_result = self.ocr.process(doc.path)
                break
            except Exception as e:
                if attempt < 2:
                    logger.warning("%s: OCR attempt %d failed: %s. Retrying...",
                                   doc.doc_id, attempt + 1, e)
                    time.sleep(1.0 * (attempt + 1))
                else:
                    result.errors.append(f"ocr_error_after_3_attempts: {e}")
        result.timing["ocr_ms"] = (time.perf_counter() - t0) * 1000

        if ocr_result is None:
            return result
        result.ocr = ocr_result

        text = ocr_result.full_text
        if not text.strip():
            result.errors.append("empty_ocr_text")
            return result

        # Stage 2: Classification with retry
        t0 = time.perf_counter()
        if self._classifier_loaded:
            for attempt in range(3):
                try:
                    result.classification = self.classifier.predict(doc.doc_id, text)
                    break
                except Exception as e:
                    if attempt < 2:
                        logger.warning("%s: classification attempt %d failed: %s. Retrying...",
                                       doc.doc_id, attempt + 1, e)
                        time.sleep(0.5 * (attempt + 1))
                    else:
                        result.errors.append(f"classification_error_after_3_attempts: {e}")
        result.timing["classification_ms"] = (time.perf_counter() - t0) * 1000

        doc_type = result.classification.predicted_class if result.classification else "generic"

        # Stage 3: Extraction
        t0 = time.perf_counter()
        try:
            result.extraction = self.extractor.extract(
                doc_id=doc.doc_id,
                text=text,
                doc_type=doc_type,
                pdf_path=doc.path if doc.path.suffix.lower() == ".pdf" else None,
            )
        except Exception as e:
            result.errors.append(f"extraction_error: {e}")
        result.timing["extraction_ms"] = (time.perf_counter() - t0) * 1000

        # Stage 4: Validation
        t0 = time.perf_counter()
        if result.extraction and doc_type != "generic":
            try:
                schema = get_schema(doc_type)
                validated = validate_extracted_fields(
                    {n: f.raw_value for n, f in result.extraction.fields.items()},
                    schema,
                )
                for field_name, v_result in validated.items():
                    if field_name in result.extraction.fields:
                        f = result.extraction.fields[field_name]
                        f.normalized_value = v_result["normalized_value"]
                        f.is_valid = v_result["is_valid"]
                        f.validation_reason = v_result["reason"]
            except Exception as e:
                result.errors.append(f"validation_error: {e}")
        result.timing["validation_ms"] = (time.perf_counter() - t0) * 1000

        return result

    def run(self, doc_limit: int | None = None,
            progress: bool = True) -> List[PipelineResult]:
        """Run the pipeline on all discovered documents."""
        docs = self.loader.discover()
        if doc_limit:
            docs = docs[:doc_limit]

        results = []
        iterator = docs
        if progress:
            from tqdm import tqdm
            iterator = tqdm(docs, desc="Processing documents", unit="doc")

        for doc in iterator:
            result = self.process_document(doc)
            results.append(result)
            total_ms = result.total_time_ms
            if total_ms > 5000 and progress:
                logger.warning("%s: latency %.0f ms exceeds 5 sec target", doc.doc_id, total_ms)

        return results

    def run_single(self, file_path: str | Path) -> PipelineResult:
        """Process a single file by path (convenience method)."""
        path = Path(file_path)
        doc = RawDocument(doc_id=path.stem, path=path, suffix=path.suffix.lower())
        return self.process_document(doc)
