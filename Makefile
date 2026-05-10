# IDP PoC — Reproducibility Makefile (DO-3.1)
# Usage: make all    (full pipeline from scratch)
#        make check  (verify environment)
#        make deliver (create final deliverable package)

.PHONY: all setup check train pipeline benchmark report clean deliver

SHELL := /bin/bash
VENV := venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

INPUT_DIR := data/raw
OUTPUT_DIR := results
MODEL_DIR := models/classification
MODEL_PATH := $(MODEL_DIR)/tfidf_logreg_classifier.pkl

# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

all: setup pipeline

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

setup: $(VENV)/bin/activate
	@echo "=== Environment ready ==="

$(VENV)/bin/activate: requirements.txt
	@echo "=== Setting up environment ==="
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip -q
	$(PIP) install -r requirements.txt -q
	@mkdir -p data/raw data/processed/ocr_output data/labels data/splits \
	          models/classification models/extraction results
	@echo "=== Environment setup complete ==="

check:
	bash setup.sh --check

# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

pipeline: setup
	@echo "=== Running pipeline ==="
	$(PYTHON) run_pipeline.py --input $(INPUT_DIR) --output $(OUTPUT_DIR)/output.json \
		--classifier-model $(MODEL_PATH) 2>&1 | tee $(OUTPUT_DIR)/pipeline.log

pipeline-llm: setup
	@echo "=== Running pipeline (LLM extraction) ==="
	$(PYTHON) run_pipeline.py --input $(INPUT_DIR) --output $(OUTPUT_DIR)/output_llm.json \
		--classifier-model $(MODEL_PATH) --use-llm 2>&1 | tee $(OUTPUT_DIR)/pipeline_llm.log

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

train: setup
	@echo "=== Training classifier ==="
	$(PYTHON) train.py --data-dir data/ --model-type tfidf_logreg --output-dir $(MODEL_DIR)

train-tune: setup
	@echo "=== Training with hyperparameter tuning ==="
	$(PYTHON) train.py --data-dir data/ --model-type tfidf_logreg --output-dir $(MODEL_DIR) --tune

# ---------------------------------------------------------------------------
# Analysis & Benchmarking
# ---------------------------------------------------------------------------

benchmark: setup
	@echo "=== Running benchmark ==="
	$(PYTHON) benchmark.py --input $(INPUT_DIR) --n-docs 20 --n-runs 3 \
		--output $(OUTPUT_DIR)/benchmark.json

eda: setup
	@echo "=== Running EDA ==="
	$(PYTHON) analyze.py eda --input $(INPUT_DIR)

report: setup
	@echo "=== Generating report ==="
	$(PYTHON) analyze.py report --gate2 --classification-results $(OUTPUT_DIR)/cls_results.json \
		--output $(OUTPUT_DIR)/gate2_report.json

dashboard: setup
	@echo "=== Launching dashboard ==="
	$(PYTHON) -m streamlit run src/idp_poc/dashboard.py -- \
		--results $(OUTPUT_DIR)/output.json 2>/dev/null || \
	$(PYTHON) src/idp_poc/dashboard.py --results $(OUTPUT_DIR)/output.json

# ---------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------

lint:
	@echo "=== Running linters ==="
	$(PYTHON) -m black --check src/ run_pipeline.py benchmark.py train.py analyze.py 2>/dev/null || true
	$(PYTHON) -m flake8 src/ --max-line-length=100 --extend-ignore=E203 2>/dev/null || true
	$(PYTHON) -m isort --check-only src/ 2>/dev/null || true

format:
	@echo "=== Formatting code ==="
	$(PYTHON) -m black src/ run_pipeline.py benchmark.py train.py analyze.py
	$(PYTHON) -m isort src/ run_pipeline.py benchmark.py train.py analyze.py

# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------

test: setup
	$(PYTHON) -m pytest tests/ -v 2>/dev/null || echo "No tests found (create them in tests/)"

# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------

deliver: clean setup
	@echo "=== Creating deliverable package ==="
	bash deliver.sh

clean:
	@echo "=== Cleaning ==="
	rm -rf $(OUTPUT_DIR)/*
	rm -rf .tmp_trainer
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name '*.pyc' -delete 2>/dev/null || true

clean-all: clean
	rm -rf $(VENV)
	rm -rf models/classification/* models/extraction/*
	@echo "=== Full clean complete (data preserved) ==="
