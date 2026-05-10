#!/usr/bin/env bash
# DO-3.6: Final delivery packaging — creates a clean deliverable archive.
# Usage: bash deliver.sh
set -euo pipefail

DELIVERY_DIR="deliverables"
PACKAGE_NAME="idp-poc-color-line-$(date +%Y%m%d)"
PACKAGE_DIR="$DELIVERY_DIR/$PACKAGE_NAME"

echo "=== IDP PoC — Delivery Packaging ==="

# Clean previous
rm -rf "$DELIVERY_DIR"
mkdir -p "$PACKAGE_DIR"

# --- Source code ---
echo "Copying source code..."
mkdir -p "$PACKAGE_DIR/src/idp_poc"
cp -r src/idp_poc/*.py "$PACKAGE_DIR/src/idp_poc/"
cp run_pipeline.py benchmark.py train.py analyze.py "$PACKAGE_DIR/"

# --- Config & schemas ---
echo "Copying configuration..."
mkdir -p "$PACKAGE_DIR/config" "$PACKAGE_DIR/schemas"
cp config/default.yaml "$PACKAGE_DIR/config/"
cp schemas/output_schema.json "$PACKAGE_DIR/schemas/" 2>/dev/null || true

# --- Infrastructure ---
echo "Copying infrastructure files..."
cp requirements.txt setup.sh Makefile deliver.sh "$PACKAGE_DIR/"
cp .pre-commit-config.yaml "$PACKAGE_DIR/" 2>/dev/null || true
cp .gitignore "$PACKAGE_DIR/" 2>/dev/null || true
cp -r .github "$PACKAGE_DIR/" 2>/dev/null || true

# --- Documentation ---
echo "Copying documentation..."
cp README.md "$PACKAGE_DIR/" 2>/dev/null || echo "# IDP PoC" > "$PACKAGE_DIR/README.md"

# Create SETUP.md with cold-start instructions
cat > "$PACKAGE_DIR/SETUP.md" << 'EOF'
# Cold-Start Setup Instructions

## Prerequisites
- Python 3.10+
- Tesseract OCR with English language data
- Poppler utilities (for scanned PDF support)

## Quick Start
```bash
# 1. Run environment setup
bash setup.sh

# 2. Activate virtual environment
source venv/bin/activate

# 3. Place your documents in data/raw/

# 4. Run the pipeline
python run_pipeline.py --input data/raw/ --output results/output.json

# 5. View results
python src/idp_poc/dashboard.py --results results/output.json
# Open results/dashboard.html in a browser
```

## Makefile Commands
```bash
make check     # Verify environment
make pipeline  # Run full pipeline
make benchmark # Performance benchmark
make dashboard # View results dashboard
make deliver   # Create deliverable package
```

## Directory Structure
```
data/raw/              # Place input PDFs/images here
data/processed/        # Intermediate OCR output (auto-created)
results/               # Pipeline output JSON + reports
models/classification/ # Trained models (auto-created)
```
EOF

# --- Create empty data directories ---
mkdir -p "$PACKAGE_DIR/data/raw"
mkdir -p "$PACKAGE_DIR/data/processed/ocr_output"
mkdir -p "$PACKAGE_DIR/data/labels"
mkdir -p "$PACKAGE_DIR/data/splits"
mkdir -p "$PACKAGE_DIR/models/classification"
mkdir -p "$PACKAGE_DIR/models/extraction"
mkdir -p "$PACKAGE_DIR/results"
mkdir -p "$PACKAGE_DIR/experiments"

# Add .gitkeep files
for d in data/raw data/processed/ocr_output data/labels data/splits \
         models/classification models/extraction results; do
    touch "$PACKAGE_DIR/$d/.gitkeep"
done

# --- Create archive ---
echo "Creating archive..."
cd "$DELIVERY_DIR"
tar czf "${PACKAGE_NAME}.tar.gz" "$PACKAGE_NAME"
zip -r "${PACKAGE_NAME}.zip" "$PACKAGE_NAME" 2>/dev/null || true
cd ..

# --- Manifest ---
echo "Generating manifest..."
cat > "$PACKAGE_DIR/MANIFEST.txt" << EOF
IDP PoC — Color Line CARGO
===========================
Package: $PACKAGE_NAME
Date: $(date)
Python files: $(find "$PACKAGE_DIR" -name '*.py' | wc -l)
Total files: $(find "$PACKAGE_DIR" -type f | wc -l)
Size: $(du -sh "$PACKAGE_DIR" | cut -f1)

Contents:
  src/idp_poc/         — Core pipeline modules
  run_pipeline.py       — Main pipeline CLI
  train.py             — Model training CLI
  benchmark.py         — Performance benchmarking
  analyze.py           — Data analysis & reporting CLI
  setup.sh             — Environment bootstrapper
  Makefile             — Reproducibility targets
  requirements.txt     — Python dependencies
  config/default.yaml  — Default configuration
  schemas/             — JSON output schema

Charter Targets:
  Classification: ≥95% accuracy
  Extraction: ≥90% field accuracy
  Latency: <5 sec/document
EOF

echo ""
echo "=== Delivery package ready ==="
echo "  Directory: $PACKAGE_DIR"
echo "  Archive:   $DELIVERY_DIR/${PACKAGE_NAME}.tar.gz"
echo ""
echo "Cold-start test:"
echo "  cd $PACKAGE_DIR && bash setup.sh && source venv/bin/activate"
echo ""
echo "Files in package:"
find "$PACKAGE_DIR" -type f | sort | head -40
echo "  ... ($(find "$PACKAGE_DIR" -type f | wc -l) total files)"
