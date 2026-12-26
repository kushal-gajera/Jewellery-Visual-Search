#!/usr/bin/env bash
set -euo pipefail

# Always run from the folder containing this script
cd "$(dirname "$0")"

# Ensure Homebrew paths are available when launched by double-clicking in Finder
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

pause_on_error() {
    echo ""
    echo "[ERROR] Setup or launch failed. Check the message above."
    read -r -p "Press Enter to close this window..." _
}
trap pause_on_error ERR

# 1. Locate Python 3
PY_BIN=""
for candidate in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        PY_BIN="$(command -v "$candidate")"
        break
    fi
done

if [ -z "$PY_BIN" ]; then
    echo "Python 3 was not found."
    echo "Install it from https://www.python.org/downloads/ or run: brew install python"
    exit 1
fi

# Verify Tkinter is available
if ! "$PY_BIN" -c "import tkinter" >/dev/null 2>&1; then
    echo "Tkinter is missing in $PY_BIN."
    echo "Install it with: brew install python-tk"
    exit 1
fi

# 2. First-time setup (runs once)
if [ ! -f ".venv/.installed" ]; then
    echo "=============================================================="
    echo "  First-time setup for Jewellery Visual Search (macOS)"
    echo "  This runs ONCE. Future launches will open immediately."
    echo "=============================================================="
    echo ""

    if [ ! -x ".venv/bin/python" ]; then
        echo "[1/3] Creating virtual environment using $PY_BIN..."
        "$PY_BIN" -m venv .venv
    fi

    ".venv/bin/python" -m pip install --upgrade pip >/dev/null 2>&1 || true

    echo "[2/3] Installing PyTorch (with Apple Silicon MPS / Intel CPU support)..."
    ".venv/bin/python" -m pip install torch

    echo "[3/3] Installing application dependencies..."
    ".venv/bin/python" -m pip install -r requirements.txt

    touch ".venv/.installed"
    echo ""
    echo "Setup complete! Launching Jewellery Visual Search..."
fi

# 3. Launch application
".venv/bin/python" jewellery_search.py
