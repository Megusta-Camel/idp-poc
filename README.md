# IDP PoC — Intelligent Document Processing for Color Line CARGO

Proof-of-concept system for automated customs document classification and data extraction.

**Targets:** 95% classification | 90% extraction | <5 sec/doc

## Quick Start

```bash
# 1. Install system dependency (Tesseract OCR)
# Ubuntu/Debian: sudo apt install tesseract-ocr tesseract-ocr-eng
# Arch: sudo pacman -S tesseract tesseract-data-eng
# macOS: brew install tesseract

# 2. Set up Python environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Place documents in data/raw/
# 4. Run the pipeline
python run_pipeline.py --input data/raw/ --output results/output.json
```

## Project Structure

```
idp-poc/
├── config/default.yaml       # Configuration
├── data/
│   ├── raw/                  # Input PDFs/images
│   ├── processed/ocr_output/ # OCR results
│   ├── labels/               # Ground truth labels
│   └── splits/               # Train/val/test splits
├── models/
│   ├── classification/       # Trained classifiers
│   └── extraction/           # Extraction models
├── src/idp_poc/
│   ├── loader.py             # Document discovery
│   ├── ocr.py                # Tesseract + pdfplumber OCR
│   ├── classification.py     # TF-IDF + Transformer classifiers
│   ├── schema.py             # Field schemas (4 doc types)
│   ├── extraction.py         # Regex + LLM field extraction
│   ├── validators.py         # Field validation & normalization
│   ├── pipeline.py           # E2E orchestration
│   ├── output.py             # JSON output formatting
│   ├── optimize.py           # Tuning & latency optimization
│   ├── evaluate.py           # Metrics & test set evaluation
│   └── utils.py              # Config, timing, helpers
├── run_pipeline.py           # Main CLI
├── train.py                  # Model training CLI
├── benchmark.py              # Performance benchmarking
└── tests/                    # Unit tests
```

## Usage

### Process documents

```bash
python run_pipeline.py --input data/raw/ --output results/output.json

# With a trained classifier
python run_pipeline.py --classifier-model models/classification/tfidf_logreg_classifier.pkl

# LLM-based extraction (requires GPU)
python run_pipeline.py --use-llm

# Per-document output
python run_pipeline.py --per-document --output results/docs/
```

### Train a classifier

```bash
python train.py --data-dir data/ --model-type tfidf_logreg
python train.py --data-dir data/ --model-type tfidf_logreg --tune  # with tuning
```

### Benchmark performance

```bash
python benchmark.py --input data/raw/ --n-docs 20 --n-runs 3
```

## Supported Document Types

| Type | Description | Key Fields |
|---|---|---|
| bill_of_lading | Transport document | BOL#, shipper, consignee, ports, vessel, weight |
| customs_declaration | Customs entry form | Declaration#, HS codes, declared value, origin/destination |
| commercial_invoice | Seller's bill | Invoice#, buyer/seller, total value, line items |
| packing_list | Package details | Package count, weights, dimensions, container# |

## Output Format

```json
{
  "doc_id": "DOC001",
  "classification": {"type": "bill_of_lading", "confidence": 0.97},
  "extraction": {
    "doc_type": "bill_of_lading",
    "fields": {
      "bol_number": {"value": "BOL123456", "confidence": 0.85, "is_valid": true}
    }
  },
  "timing": {"ocr_ms": 1200, "classification_ms": 45, "extraction_ms": 310, "total_ms": 1555}
}
```

## Performance Targets

| KPI | Target | Measurement |
|---|---|---|
| Classification accuracy | ≥95% | Holdout test set |
| Field extraction accuracy | ≥90% | Field-level fuzzy match |
| Latency per document | <5 sec avg | End-to-end wall clock |
