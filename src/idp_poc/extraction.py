"""ML-2.2, ML-2.3, ML-2.4: Field extraction — regex baseline, LLM-based, table extraction."""

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schema import DocumentTypeSchema, FieldDef, get_generic_schema, get_schema

from .utils import cuda_available as _cuda_available, fuzzy_match as _fuzzy_match

logger = logging.getLogger("idp_poc.extraction")


@dataclass
class ExtractedField:
    name: str
    raw_value: Any
    normalized_value: Any
    confidence: float
    is_valid: bool
    validation_reason: str = ""


@dataclass
class ExtractionResult:
    doc_id: str
    doc_type: str
    fields: Dict[str, ExtractedField] = field(default_factory=dict)
    extraction_time_ms: float = 0.0
    method: str = ""
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "fields": {
                name: {
                    "raw_value": f.raw_value,
                    "normalized_value": f.normalized_value,
                    "confidence": f.confidence,
                    "is_valid": f.is_valid,
                    "validation_reason": f.validation_reason,
                }
                for name, f in self.fields.items()
            },
            "extraction_time_ms": self.extraction_time_ms,
            "method": self.method,
            "errors": self.errors,
        }


# ---------------------------------------------------------------------------
# Regex + Heuristic Extractor (fast CPU baseline)
# ---------------------------------------------------------------------------

class RegexExtractor:
    """Pattern-based extractor using regex for structured fields. Fast baseline
    that requires no GPU and works on any hardware."""

    def __init__(self):
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        self.patterns = {
            "date": re.compile(
                r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}|\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}|"
                r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4})",
                re.IGNORECASE,
            ),
            "hs_code": re.compile(r"\b(\d{4}\.\d{2,4}|\d{6,10})\b"),
            "currency_amount": re.compile(
                r"(?:USD|EUR|GBP|NOK|SEK|DKK|CHF|[$€£¥])\s*[\d,]+\.?\d*|"
                r"[\d,]+\.?\d*\s*(?:USD|EUR|GBP|NOK|SEK|DKK|CHF)",
            ),
            "reference": re.compile(
                r"(?:Ref(?:erence)?|No|Number|#)[:.\s]*([A-Z0-9][A-Z0-9\-_/]{3,30})",
                re.IGNORECASE,
            ),
            "container": re.compile(r"\b([A-Z]{4}\d{7})\b"),
            "email": re.compile(r"\b[\w.\-]+@[\w.\-]+\.\w{2,}\b"),
            "weight_kg": re.compile(
                r"(\d[\d,.]*)\s*(?:KG|kg|KGS|kgs|kilograms?)\b"
            ),
            "volume_cbm": re.compile(
                r"(\d[\d,.]*)\s*(?:CBM|cbm|M3|m3|cubic\s*meters?)\b"
            ),
            "incoterms": re.compile(
                r"\b(FOB|CIF|CFR|DDP|DAP|EXW|FCA|CPT|CIP|DAT|FAS)\b"
            ),
            "vessel": re.compile(
                r"(?:Vessel|M/V|M\.V\.|Motor\s*Vessel)[:.\s]*([A-Z][A-Za-z\s]{2,40})",
                re.IGNORECASE,
            ),
        }

    def extract(self, text: str, schema: DocumentTypeSchema) -> ExtractionResult:
        """Extract all schema fields from text using regex patterns."""
        start = time.perf_counter()
        fields: Dict[str, ExtractedField] = {}

        for field_def in schema.fields:
            value, confidence = self._extract_field(text, field_def)
            fields[field_def.name] = ExtractedField(
                name=field_def.name,
                raw_value=value,
                normalized_value=value,
                confidence=confidence,
                is_valid=confidence > 0.3,
                validation_reason="" if confidence > 0.3 else "Low confidence regex match",
            )

        elapsed = (time.perf_counter() - start) * 1000
        return ExtractionResult(
            doc_id="",
            doc_type=schema.doc_type,
            fields=fields,
            extraction_time_ms=elapsed,
            method="regex",
        )

    def _extract_field(self, text: str, field_def: FieldDef) -> Tuple[Any, float]:
        """Try to extract a single field via regex. Returns (value, confidence)."""
        ft = field_def.field_type.value

        if ft in ("date",):
            match = self.patterns["date"].search(text)
            if match:
                return match.group(0), 0.7
            return None, 0.0

        if ft in ("hs_code",):
            matches = self.patterns["hs_code"].findall(text)
            if matches:
                return ", ".join(matches[:10]), 0.8
            return None, 0.0

        if ft in ("currency",):
            match = self.patterns["currency_amount"].search(text)
            if match:
                return match.group(0), 0.7
            return None, 0.0

        if ft in ("reference",):
            # Look for field-specific references
            keywords = field_def.name.lower().replace("_", " ").split()
            candidates = []
            for kw in keywords[:2]:  # use first 1-2 words
                pattern = re.compile(
                    rf"(?:{re.escape(kw)})[:.\s]*([A-Z0-9][A-Z0-9\-_/]{{3,30}})",
                    re.IGNORECASE,
                )
                match = pattern.search(text)
                if match:
                    candidates.append((match.group(1), 0.6))
            if candidates:
                return candidates[0][0], candidates[0][1]
            return None, 0.0

        if ft in ("number",):
            # Look for field-specific number patterns
            keywords = field_def.name.lower().replace("_", " ")
            if "weight" in keywords:
                match = self.patterns["weight_kg"].search(text)
                if match:
                    return match.group(1), 0.7
            if "volume" in keywords:
                match = self.patterns["volume_cbm"].search(text)
                if match:
                    return match.group(1), 0.7
            # Generic approach: find keyword followed by number
            for kw in keywords.split()[:2]:
                pattern = re.compile(
                    rf"(?:{re.escape(kw)})[:.\s]*([\d,]+\.?\d*)",
                    re.IGNORECASE,
                )
                match = pattern.search(text)
                if match:
                    return match.group(1), 0.5
            return None, 0.0

        if ft in ("string",):
            # For string fields, try keyword proximity
            keywords = field_def.name.lower().replace("_", " ").split()
            for kw in keywords[:2]:
                pattern = re.compile(
                    rf"(?:{re.escape(kw)})[:.\s]*([A-Z][A-Za-z\s,\.\-]{{2,60}})",
                    re.IGNORECASE,
                )
                match = pattern.search(text)
                if match:
                    return match.group(1).strip(), 0.4
            return None, 0.0

        return None, 0.0


# ---------------------------------------------------------------------------
# LLM-based Extractor (layout-aware)
# ---------------------------------------------------------------------------

class LLMExtractor:
    """Uses a HuggingFace transformer (e.g., LayoutLMv3) for context-aware field extraction.
    Supports question-answering style extraction: query the document for each field."""

    def __init__(self, model_name: str = "distilbert-base-uncased",
                 max_length: int = 512, batch_size: int = 4,
                 device: str | None = None):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or ("cuda" if _cuda_available() else "cpu")
        self.model = None
        self.tokenizer = None

    def _lazy_load(self) -> None:
        if self.model is not None:
            return
        from transformers import (AutoModelForQuestionAnswering,
                                  AutoTokenizer, pipeline)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForQuestionAnswering.from_pretrained(
                self.model_name
            ).to(self.device)
            self._qa_pipeline = pipeline(
                "question-answering",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if "cuda" in self.device else -1,
            )
        except Exception:
            # Fallback: use a general-purpose model for feature extraction
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self._qa_pipeline = None
            logger.warning("QA pipeline unavailable; using feature extraction fallback")

    def extract(self, text: str, schema: DocumentTypeSchema,
                doc_id: str = "") -> ExtractionResult:
        """Extract fields using the LLM."""
        self._lazy_load()
        start = time.perf_counter()
        fields: Dict[str, ExtractedField] = {}

        for field_def in schema.fields:
            query = self._build_query(field_def)
            if self._qa_pipeline and len(text) > 10:
                try:
                    result = self._qa_pipeline(
                        question=query,
                        context=text[:2000],  # truncate to avoid token limits
                    )
                    value = result["answer"]
                    confidence = result["score"]
                except Exception:
                    value, confidence = self._fallback_extract(text, field_def)
            else:
                value, confidence = self._fallback_extract(text, field_def)

            fields[field_def.name] = ExtractedField(
                name=field_def.name,
                raw_value=value,
                normalized_value=value,
                confidence=confidence,
                is_valid=confidence > 0.3,
                validation_reason="" if confidence > 0.3 else "Low LLM confidence",
            )

        elapsed = (time.perf_counter() - start) * 1000
        return ExtractionResult(
            doc_id=doc_id,
            doc_type=schema.doc_type,
            fields=fields,
            extraction_time_ms=elapsed,
            method=f"llm_{self.model_name}",
        )

    @staticmethod
    def _build_query(field_def: FieldDef) -> str:
        """Build a natural language query for a field."""
        desc = field_def.description or field_def.name.replace("_", " ")
        return f"What is the {desc}?"

    def _fallback_extract(self, text: str, field_def: FieldDef) -> Tuple[Any, float]:
        """Keyword-based fallback when QA pipeline is unavailable."""
        regex_extractor = RegexExtractor()
        return regex_extractor._extract_field(text, field_def)

    def save(self, path: Path) -> None:
        """Persist extraction model and tokenizer to disk."""
        if self.model is None:
            raise RuntimeError("No model to save.")
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(path))
        if self.tokenizer:
            self.tokenizer.save_pretrained(str(path))
        logger.info("Saved extraction model to %s", path)

    @classmethod
    def load(cls, path: Path) -> "LLMExtractor":
        """Load a saved extraction model from disk."""
        obj = cls.__new__(cls)
        obj.model_name = str(path)
        from transformers import AutoModel, AutoTokenizer
        obj.model = AutoModel.from_pretrained(str(path))
        obj.tokenizer = AutoTokenizer.from_pretrained(str(path))
        obj._qa_pipeline = None
        return obj


# ---------------------------------------------------------------------------
# Table Extraction (ML-2.4)
# ---------------------------------------------------------------------------

@dataclass
class TableResult:
    page_num: int
    rows: List[List[str]]
    headers: List[str] = field(default_factory=list)
    method: str = ""


class TableExtractor:
    """Extracts tabular data from PDFs using camelot or tabula-py."""

    def __init__(self, method: str = "camelot", flavor: str = "lattice"):
        self.method = method
        self.flavor = flavor

    def extract_tables(self, pdf_path: Path) -> List[TableResult]:
        """Extract all tables from a PDF. Returns list of TableResult."""
        if self.method == "camelot":
            return self._extract_camelot(pdf_path)
        else:
            return self._extract_tabula(pdf_path)

    def _extract_camelot(self, pdf_path: Path) -> List[TableResult]:
        try:
            import camelot
            tables = camelot.read_pdf(str(pdf_path), flavor=self.flavor, pages="all")
            results = []
            for i, table in enumerate(tables):
                rows = table.df.values.tolist()
                headers = [str(c) for c in table.df.columns.tolist()]
                results.append(TableResult(
                    page_num=table.page,
                    rows=rows,
                    headers=headers,
                    method="camelot",
                ))
            return results
        except ImportError:
            logger.warning("camelot-py not installed; falling back to tabula")
            return self._extract_tabula(pdf_path)
        except Exception as e:
            logger.error("Camelot extraction failed: %s", e)
            return []

    def _extract_tabula(self, pdf_path: Path) -> List[TableResult]:
        try:
            import tabula
            dfs = tabula.read_pdf(str(pdf_path), pages="all", multiple_tables=True)
            results = []
            for i, df in enumerate(dfs):
                if df.empty:
                    continue
                rows = df.values.tolist()
                headers = [str(c) for c in df.columns.tolist()]
                results.append(TableResult(
                    page_num=i + 1,
                    rows=rows,
                    headers=headers,
                    method="tabula",
                ))
            return results
        except Exception as e:
            logger.error("Tabula extraction failed: %s", e)
            return []

    def extract_line_items(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """High-level method that extracts line-item rows from tables,
        useful for HS code + description + quantity + value extraction."""
        tables = self.extract_tables(pdf_path)
        all_items = []
        for table in tables:
            for row in table.rows:
                if not row or all(c == "" or c is None for c in row):
                    continue
                item = {"source_page": table.page_num}
                for j, header in enumerate(table.headers):
                    if j < len(row):
                        item[header] = row[j]
                all_items.append(item)
        return all_items


# ---------------------------------------------------------------------------
# ML-2.6: Integrated FieldExtractor that routes by doc type
# ---------------------------------------------------------------------------

class FieldExtractor:
    """Main extraction interface: classify first, then extract with type-specific schema."""

    def __init__(self, config: Dict[str, Any]):
        extr_cfg = config.get("extraction", {})
        llm_cfg = extr_cfg.get("llm", {})
        table_cfg = extr_cfg.get("table_detection", {})

        self.regex_extractor = RegexExtractor()
        self.llm_extractor = LLMExtractor(
            model_name=llm_cfg.get("model_name", "distilbert-base-uncased"),
            max_length=llm_cfg.get("max_length", 512),
            batch_size=llm_cfg.get("batch_size", 4),
        )
        self.table_extractor = TableExtractor(
            method=table_cfg.get("method", "camelot"),
            flavor=table_cfg.get("flavor", "lattice"),
        )
        self.use_llm = False  # default to regex for speed; set True for LLM extraction

    def extract(self, doc_id: str, text: str, doc_type: str,
                pdf_path: Path | None = None) -> ExtractionResult:
        """Extract fields from document text using the appropriate schema."""
        try:
            schema = get_schema(doc_type)
        except KeyError:
            logger.warning("%s: unknown doc_type '%s', using generic schema", doc_id, doc_type)
            schema = get_generic_schema()

        if self.use_llm:
            result = self.llm_extractor.extract(text, schema, doc_id=doc_id)
        else:
            result = self.regex_extractor.extract(text, schema)

        result.doc_id = doc_id
        result.doc_type = doc_type

        # Augment with table extraction if PDF path provided
        if pdf_path and pdf_path.suffix.lower() == ".pdf":
            try:
                line_items = self.table_extractor.extract_line_items(pdf_path)
                if line_items:
                    result.fields["_table_line_items"] = ExtractedField(
                        name="_table_line_items",
                        raw_value=line_items,
                        normalized_value=line_items,
                        confidence=0.8,
                        is_valid=True,
                    )
            except Exception as e:
                result.errors.append(f"table_extraction_error: {e}")

        return result


def benchmark_extraction_models(
    texts: List[str], ground_truth: List[Dict[str, Any]],
    schema: DocumentTypeSchema,
    model_names: List[str] | None = None,
) -> Dict[str, Any]:
    """ML-2.2: Benchmark multiple LLMs for extraction accuracy and latency.

    Evaluates regex baseline + optional LLM models against labeled ground truth.
    """
    model_names = model_names or [
        "regex_baseline",
        "distilbert-base-uncased",
    ]

    results = []
    tolerances = {}
    for fd in schema.fields:
        if fd.fuzzy_tolerance:
            tolerances[fd.name] = fd.fuzzy_tolerance

    for model_name in model_names:
        print(f"  Benchmarking {model_name}...")

        if model_name == "regex_baseline":
            extractor = RegexExtractor()
        else:
            extractor = LLMExtractor(model_name=model_name)

        predictions = []
        total_ms = 0.0
        errors = 0

        for text in texts:
            t0 = time.perf_counter()
            try:
                result = extractor.extract(text, schema)
                pred_fields = {
                    name: f.normalized_value
                    for name, f in result.fields.items()
                }
                predictions.append(pred_fields)
                total_ms += result.extraction_time_ms
            except Exception as e:
                predictions.append({})
                errors += 1
                total_ms += (time.perf_counter() - t0) * 1000

        n = len(texts) if texts else 1

        # Evaluate
        field_accs = []
        per_field = {}
        for fd in schema.fields:
            correct = 0
            total = 0
            tolerance = tolerances.get(fd.name, "exact")
            for pred, gt in zip(predictions, ground_truth):
                pv = pred.get(fd.name)
                tv = gt.get(fd.name)
                if tv is not None:
                    total += 1
                    if _fuzzy_match(pv, tv, tolerance):
                        correct += 1
            acc = correct / total if total > 0 else 0.0
            field_accs.append(acc)
            per_field[fd.name] = {"accuracy": round(acc, 4), "samples": total}

        overall_acc = float(sum(field_accs) / len(field_accs)) if field_accs else 0.0

        results.append({
            "model": model_name,
            "overall_accuracy": round(overall_acc, 4),
            "per_field": per_field,
            "mean_latency_ms": round(total_ms / n, 1),
            "errors": errors,
        })

    # Sort by accuracy
    results.sort(key=lambda r: r["overall_accuracy"], reverse=True)
    best = results[0] if results else None

    return {
        "benchmark_results": results,
        "best_model": best["model"] if best else None,
        "num_models_tested": len(results),
        "num_test_docs": len(texts),
    }


