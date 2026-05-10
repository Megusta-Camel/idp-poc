"""OCR pipeline — extracts text from documents via Tesseract with pdfplumber fallback."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger("idp_poc.ocr")


@dataclass
class PageText:
    page_num: int
    text: str
    confidence: float  # 0–100, mean word confidence from Tesseract


@dataclass
class OCRResult:
    doc_id: str
    pages: List[PageText] = field(default_factory=list)
    ocr_engine_used: str = ""
    is_scanned: bool = False
    errors: List[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in sorted(self.pages, key=lambda x: x.page_num))

    @property
    def mean_confidence(self) -> float:
        if not self.pages:
            return 0.0
        return float(np.mean([p.confidence for p in self.pages]))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "pages": [{"page_num": p.page_num, "text": p.text, "confidence": p.confidence}
                      for p in self.pages],
            "ocr_engine_used": self.ocr_engine_used,
            "is_scanned": self.is_scanned,
            "errors": self.errors,
        }


class OCRProcessor:
    """Handles OCR via Tesseract with automatic fallback to pdfplumber for embedded-text PDFs."""

    def __init__(self, config: Dict[str, Any]):
        ocr_cfg = config.get("ocr", {})
        self.language = ocr_cfg.get("language", "eng")
        self.dpi = ocr_cfg.get("dpi", 300)
        self.auto_deskew = ocr_cfg.get("auto_deskew", True)
        self.fallback_to_pdfplumber = ocr_cfg.get("fallback_to_pdfplumber", True)

    def process(self, doc_path: Path) -> OCRResult:
        """Run OCR on a single document. Route based on file type."""
        doc_id = doc_path.stem
        suffix = doc_path.suffix.lower()

        if suffix == ".pdf":
            return self._process_pdf(doc_path, doc_id)
        else:
            return self._process_image(doc_path, doc_id)

    def _process_pdf(self, path: Path, doc_id: str) -> OCRResult:
        """Process a PDF: try pdfplumber first for embedded text, fall back to Tesseract."""
        result = OCRResult(doc_id=doc_id, ocr_engine_used="tesseract")

        # First, try extracting embedded text with pdfplumber
        embedded_pages = []
        if self.fallback_to_pdfplumber:
            try:
                embedded_pages = self._extract_with_pdfplumber(path)
            except Exception as e:
                logger.warning("%s: pdfplumber extraction failed: %s", doc_id, e)

        if embedded_pages and self._has_substantial_text(embedded_pages):
            result.pages = embedded_pages
            result.ocr_engine_used = "pdfplumber"
            result.is_scanned = False
            logger.debug("%s: extracted embedded text (%d pages)", doc_id, len(embedded_pages))
            return result

        # Fall back to Tesseract OCR (rendered/scanned PDF)
        result.is_scanned = True
        try:
            from pdf2image import convert_from_path
            images = convert_from_path(path, dpi=self.dpi)
            for i, img in enumerate(images):
                page_text = self._ocr_image(img, page_num=i)
                result.pages.append(page_text)
        except Exception as e:
            result.errors.append(f"pdf_ocr_error: {e}")
            logger.error("%s: PDF OCR failed: %s", doc_id, e)

        return result

    def _process_image(self, path: Path, doc_id: str) -> OCRResult:
        """Process a single image file."""
        result = OCRResult(doc_id=doc_id, ocr_engine_used="tesseract", is_scanned=True)
        try:
            from PIL import Image
            img = Image.open(path)
            page_text = self._ocr_image(img, page_num=0)
            result.pages.append(page_text)
        except Exception as e:
            result.errors.append(f"image_ocr_error: {e}")
            logger.error("%s: image OCR failed: %s", doc_id, e)
        return result

    def _ocr_image(self, image: Any, page_num: int) -> PageText:
        """Run Tesseract on a single PIL Image, returning text and confidence."""
        import pytesseract

        tess_config = f"--psm 1 -l {self.language}"
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT,
                                         config=tess_config)

        text_parts = []
        confidences = []
        for i, conf_str in enumerate(data["conf"]):
            try:
                conf = float(conf_str)
            except ValueError:
                conf = -1.0
            if conf >= 0:
                text_parts.append(data["text"][i])
                confidences.append(conf)

        text = " ".join(t for t in text_parts if t.strip())
        mean_conf = float(np.mean(confidences)) if confidences else 0.0

        return PageText(page_num=page_num, text=text, confidence=mean_conf)

    @staticmethod
    def _extract_with_pdfplumber(path: Path) -> List[PageText]:
        import pdfplumber
        pages = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                pages.append(PageText(page_num=i, text=text, confidence=100.0))
        return pages

    @staticmethod
    def _has_substantial_text(pages: List[PageText]) -> bool:
        """Check if embedded text is meaningful (not just a few stray chars)."""
        total_chars = sum(len(p.text.strip()) for p in pages)
        return total_chars > 100
