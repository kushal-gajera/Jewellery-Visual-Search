#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

export PATH="$HOME/miniconda3/bin:$HOME/anaconda3/bin:$HOME/miniforge3/bin:$PATH"

pause_exit() {
    local code="${1:-1}"
    echo ""
    if [ "$code" -ne 0 ]; then
        echo "[ERROR] Jewellery Visual Search could not start (exit code $code)."
    fi
    if [ -t 0 ]; then
        read -r -p "Press Enter to close..." _
    fi
    exit "$code"
}

APP_FILE="jewellery_search.py"
if [ ! -f "$APP_FILE" ]; then
    echo "[ERROR] $APP_FILE was not found in: $SCRIPT_DIR"
    pause_exit 1
fi

check_ready_python() {
    "$1" -c "import sys, tkinter, torch, transformers, faiss, numpy, PIL; assert sys.version_info >= (3, 10)" >/dev/null 2>&1
}

check_base_python() {
    "$1" -c "import sys, venv, tkinter; assert sys.version_info >= (3, 10)" >/dev/null 2>&1
}

# 1. If an existing .venv already works, launch immediately
if [ -x ".venv/bin/python" ] && check_ready_python ".venv/bin/python"; then
    exec ".venv/bin/python" "$APP_FILE"
fi

# 2. Find Python 3.10+ with BOTH venv and tkinter working
PY_BIN=""
for candidate in python3.12 python3.11 python3.13 python3.10 python3 \
    "$HOME/miniconda3/bin/python" "$HOME/anaconda3/bin/python" "$HOME/miniforge3/bin/python"; do
    RESOLVED="$(command -v "$candidate" 2>/dev/null || true)"
    if [ -n "$RESOLVED" ] && [ -x "$RESOLVED" ] && check_base_python "$RESOLVED"; then
        PY_BIN="$RESOLVED"
        break
    fi
done

if [ -z "$PY_BIN" ]; then
    echo "[ERROR] No Python 3.10+ with Tkinter and venv support was found."
    echo "Debian/Ubuntu: sudo apt install python3 python3-venv python3-tk"
    echo "Fedora:        sudo dnf install python3 python3-tkinter"
    pause_exit 1
fi

echo "=============================================================="
echo "  First-time setup for Jewellery Visual Search (Linux)"
echo "  Using: $PY_BIN"
echo "  This runs ONCE. Future launches will open immediately."
echo "=============================================================="
echo ""

if [ ! -x ".venv/bin/python" ] || ! ".venv/bin/python" -c "import tkinter" >/dev/null 2>&1; then
    echo "[1/3] Creating virtual environment..."
    rm -rf .venv
    "$PY_BIN" -m venv .venv || pause_exit $?
fi

".venv/bin/python" -m pip install --upgrade pip >/dev/null 2>&1 || true

if ! ".venv/bin/python" -c "import torch" >/dev/null 2>&1; then
    echo "[2/3] Installing PyTorch..."
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        echo "      NVIDIA GPU detected -- installing PyTorch with CUDA support..."
        ".venv/bin/python" -m pip install torch || \
            ".venv/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || \
            pause_exit $?
    else
        echo "      No NVIDIA GPU detected -- installing lightweight CPU PyTorch..."
        ".venv/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || \
            pause_exit $?
    fi
else
    echo "[2/3] PyTorch already installed — skipping."
fi

echo "[3/3] Installing application dependencies..."
".venv/bin/python" -m pip install -r requirements.txt || pause_exit $?

echo ""
echo "Setup complete! Launching Jewellery Visual Search..."
exec ".venv/bin/python" "$APP_FILE"
