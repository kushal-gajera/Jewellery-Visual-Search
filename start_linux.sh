#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# 1. Locate Python 3
PY_BIN=""
for candidate in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        PY_BIN="$(command -v "$candidate")"
        break
    fi
done

if [ -z "$PY_BIN" ]; then
    echo "[ERROR] Python 3 was not found. Install python3, python3-venv, and python3-tk."
    exit 1
fi

if ! "$PY_BIN" -c "import tkinter" >/dev/null 2>&1; then
    echo "[ERROR] Tkinter is missing in $PY_BIN."
    echo "Install it with: sudo apt install python3-tk python3-venv  (or your distro equivalent)"
    exit 1
fi

# 2. First-time setup (runs once)
if [ ! -f ".venv/.installed" ]; then
    echo "=============================================================="
    echo "  First-time setup for Jewellery Visual Search (Linux)"
    echo "  This runs ONCE. Future launches will open immediately."
    echo "=============================================================="
    echo ""

    if [ ! -x ".venv/bin/python" ]; then
        echo "[1/3] Creating virtual environment using $PY_BIN..."
        "$PY_BIN" -m venv .venv
    fi

    ".venv/bin/python" -m pip install --upgrade pip >/dev/null 2>&1 || true

    echo "[2/3] Installing PyTorch..."
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        echo "      NVIDIA GPU detected -- installing PyTorch with CUDA support..."
        ".venv/bin/python" -m pip install torch ||             ".venv/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    else
        echo "      No NVIDIA GPU detected -- installing lightweight CPU PyTorch..."
        ".venv/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    fi

    echo "[3/3] Installing application dependencies..."
    ".venv/bin/python" -m pip install -r requirements.txt

    touch ".venv/.installed"
    echo ""
    echo "Setup complete! Launching Jewellery Visual Search..."
fi

# 3. Launch application
exec ".venv/bin/python" jewellery_search.py
