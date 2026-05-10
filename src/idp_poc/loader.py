"""Document loader — reads PDF/image files from disk and prepares them for OCR."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List

logger = logging.getLogger("idp_poc.loader")

SUPPORTED_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}


@dataclass
class RawDocument:
    doc_id: str
    path: Path
    suffix: str
    num_pages: int = 1
    is_scanned: bool | None = None  # None = unknown until OCR inspected
    errors: List[str] = field(default_factory=list)


class DocumentLoader:
    """Scans a directory for supported documents and yields RawDocument entries."""

    def __init__(self, raw_dir: str | Path, recursive: bool = True):
        self.raw_dir = Path(raw_dir)
        self.recursive = recursive

    def discover(self) -> List[RawDocument]:
        """Return all discoverable documents without loading them into memory."""
        docs = []
        glob_fn = self.raw_dir.rglob if self.recursive else self.raw_dir.glob

        for filepath in sorted(glob_fn("*")):
            if not filepath.is_file():
                continue
            suffix = filepath.suffix.lower()
            if suffix not in SUPPORTED_SUFFIXES:
                continue

            doc_id = filepath.stem
            errors = []

            if filepath.stat().st_size == 0:
                errors.append("empty_file")

            try:
                if suffix == ".pdf":
                    import fitz
                    pdf = fitz.open(filepath)
                    num_pages = pdf.page_count
                    pdf.close()
                else:
                    num_pages = 1
            except Exception as e:
                errors.append(f"unreadable: {e}")
                num_pages = 0

            docs.append(RawDocument(
                doc_id=doc_id,
                path=filepath,
                suffix=suffix,
                num_pages=num_pages,
                errors=errors,
            ))

        logger.info("Discovered %d documents in %s", len(docs), self.raw_dir)
        corrupt = [d for d in docs if d.errors]
        if corrupt:
            logger.warning("%d documents have errors: %s",
                           len(corrupt), [(d.doc_id, d.errors) for d in corrupt])
        return docs

    def iter_documents(self) -> Iterator[RawDocument]:
        """Generator yielding documents one at a time."""
        yield from self.discover()

    def load_pdf_bytes(self, doc: RawDocument) -> bytes:
        """Read raw bytes of a document file."""
        return doc.path.read_bytes()
