#!/usr/bin/env bash
# DO-1.1: One-command development environment bootstrap.
# Usage: bash setup.sh [--gpu] [--check]
set -euo pipefail

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
ok()  { echo -e "  ${GREEN}[OK]${NC} $*"; }
warn(){ echo -e "  ${YELLOW}[WARN]${NC} $*"; }
fail(){ echo -e "  ${RED}[FAIL]${NC} $*"; }

CHECK_ONLY=false
WITH_GPU=false
for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=true ;;
        --gpu)   WITH_GPU=true ;;
    esac
done

echo "=== IDP PoC Environment Setup ==="
echo ""

# --- Python version ---
echo "Python:"
PYVER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "none")
if [[ "$PYVER" =~ ^3\.(1[0-9]|[2-9])$ ]]; then
    ok "Python $PYVER"
else
    fail "Python 3.10+ required (found: $PYVER)"
    $CHECK_ONLY || exit 1
fi

# --- Tesseract OCR ---
echo "Tesseract OCR:"
if command -v tesseract &>/dev/null; then
    TESSVER=$(tesseract --version 2>&1 | head -1)
    ok "$TESSVER"
    if tesseract --list-langs 2>&1 | grep -q eng; then
        ok "English language data available"
    else
        warn "English language data missing"
        if ! $CHECK_ONLY; then
            echo "  Install: sudo apt install tesseract-ocr-eng  (Debian/Ubuntu)"
            echo "          sudo pacman -S tesseract-data-eng    (Arch)"
        fi
    fi
else
    warn "Tesseract not found"
    if ! $CHECK_ONLY; then
        echo "  Install: sudo apt install tesseract-ocr        (Debian/Ubuntu)"
        echo "          sudo pacman -S tesseract                (Arch)"
        echo "          brew install tesseract                  (macOS)"
    fi
fi

# --- Poppler (pdf2image dependency) ---
echo "Poppler (PDF rendering):"
if command -v pdftoppm &>/dev/null; then
    ok "pdftoppm available"
else
    warn "pdftoppm not found (needed for scanned PDFs)"
    if ! $CHECK_ONLY; then
        echo "  Install: sudo apt install poppler-utils        (Debian/Ubuntu)"
        echo "          sudo pacman -S poppler                  (Arch)"
    fi
fi

# --- GPU check ---
echo "GPU:"
if $WITH_GPU; then
    if python3 -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null; then
        ok "CUDA GPU available"
    else
        warn "No CUDA GPU detected — transformer training will use CPU (slower)"
    fi
else
    ok "CPU mode (use --gpu flag to check CUDA)"
fi

# --- Python venv ---
echo ""
echo "Python virtual environment:"
if [[ -d venv ]]; then
    ok "venv/ exists"
else
    if ! $CHECK_ONLY; then
        python3 -m venv venv
        ok "Created venv/"
    else
        warn "venv/ not found (run without --check to create)"
    fi
fi

# --- Install dependencies ---
if ! $CHECK_ONLY; then
    echo ""
    echo "Installing Python dependencies..."
    source venv/bin/activate
    pip install --upgrade pip -q
    pip install -r requirements.txt -q
    ok "Dependencies installed"

    # PyTorch with CUDA if requested
    if $WITH_GPU; then
        pip install torch --index-url https://download.pytorch.org/whl/cu118 -q 2>/dev/null || \
            warn "Could not install CUDA PyTorch; falling back to CPU"
    fi
fi

# --- Directory structure ---
echo ""
echo "Project directories:"
for d in data/raw data/processed/ocr_output data/labels data/splits \
         models/classification models/extraction results; do
    mkdir -p "$d"
done
ok "Directory structure ready"

# --- DVC ---
echo ""
echo "DVC:"
if command -v dvc &>/dev/null; then
    ok "DVC available ($(dvc --version))"
    if [[ ! -d .dvc ]]; then
        if ! $CHECK_ONLY; then
            dvc init -q 2>/dev/null || true
            ok "DVC initialized"
        fi
    else
        ok "DVC already initialized"
    fi
else
    warn "DVC not installed (optional, for data versioning)"
    if ! $CHECK_ONLY; then
        echo "  Install: pip install dvc"
    fi
fi

# --- Pre-commit ---
echo ""
echo "Pre-commit hooks:"
if command -v pre-commit &>/dev/null; then
    if ! $CHECK_ONLY; then
        pre-commit install -q 2>/dev/null || true
        ok "Pre-commit hooks installed"
    else
        ok "pre-commit available"
    fi
else
    warn "pre-commit not installed (pip install pre-commit)"
fi

echo ""
if $CHECK_ONLY; then
    echo -e "${GREEN}Environment check complete.${NC}"
else
    echo -e "${GREEN}Environment setup complete.${NC}"
    echo ""
    echo "Next steps:"
    echo "  source venv/bin/activate"
    echo "  python run_pipeline.py --help"
    echo "  python analyze.py --help"
    echo ""
    echo "Place documents in data/raw/ and run:"
    echo "  python run_pipeline.py --input data/raw/ --output results/output.json"
fi
