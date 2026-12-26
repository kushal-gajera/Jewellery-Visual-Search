#!/usr/bin/env bash
set -uo pipefail

# Always run from the folder containing this script (handles spaces in folder names)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Include Homebrew, python.org, and common Conda/Miniforge locations
# (Finder double-click launches with a minimal PATH that omits Conda/Homebrew)
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/miniconda3/bin:$HOME/anaconda3/bin:$HOME/miniforge3/bin:/opt/anaconda3/bin:/opt/miniconda3/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin:/Library/Frameworks/Python.framework/Versions/3.11/bin:/Library/Frameworks/Python.framework/Versions/3.13/bin:/Library/Frameworks/Python.framework/Versions/3.10/bin:$PATH"

pause_exit() {
    local code="${1:-1}"
    echo ""
    if [ "$code" -ne 0 ]; then
        echo "[ERROR] Jewellery Visual Search could not start (exit code $code)."
    fi
    read -r -p "Press Enter to close this window..." _
    exit "$code"
}

# Verify app entry file exists
APP_FILE="jewellery_search.py"
if [ ! -f "$APP_FILE" ]; then
    echo "[ERROR] $APP_FILE was not found in: $SCRIPT_DIR"
    echo "Make sure start_mac.command is in the same folder as jewellery_search.py."
    pause_exit 1
fi

check_ready_python() {
    "$1" -c "import sys, tkinter, torch, transformers, faiss, numpy, PIL; assert sys.version_info >= (3, 10)" >/dev/null 2>&1
}

check_base_python() {
    "$1" -c "import sys, venv, tkinter; assert sys.version_info >= (3, 10)" >/dev/null 2>&1
}

# 1. If an existing .venv already has every dependency working, launch immediately
if [ -x ".venv/bin/python" ] && check_ready_python ".venv/bin/python"; then
    ".venv/bin/python" "$APP_FILE" || pause_exit $?
    exit 0
fi

# 2. Find a Python 3.10+ that has BOTH venv and tkinter working
PY_BIN=""
for candidate in python3.12 python3.11 python3.13 python3.10 python3 \
    /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3 \
    /usr/local/bin/python3 \
    "$HOME/miniconda3/bin/python" "$HOME/anaconda3/bin/python" "$HOME/miniforge3/bin/python" \
    /opt/anaconda3/bin/python /opt/miniconda3/bin/python; do
    RESOLVED="$(command -v "$candidate" 2>/dev/null || true)"
    if [ -n "$RESOLVED" ] && [ -x "$RESOLVED" ] && check_base_python "$RESOLVED"; then
        PY_BIN="$RESOLVED"
        break
    fi
done

if [ -z "$PY_BIN" ]; then
    echo "[ERROR] No Python 3.10+ with Tkinter and venv support was found."
    echo ""
    echo "Quick fix (pick one):"
    echo "  * Official installer (recommended): https://www.python.org/downloads/macos/"
    echo "  * Homebrew: brew install python@3.12 python-tk@3.12"
    pause_exit 1
fi

echo "=============================================================="
echo "  First-time setup for Jewellery Visual Search (macOS)"
echo "  Using: $PY_BIN"
echo "  This runs ONCE. Future launches will open immediately."
echo "=============================================================="
echo ""

# 3. Create .venv if missing or broken
if [ ! -x ".venv/bin/python" ] || ! ".venv/bin/python" -c "import tkinter" >/dev/null 2>&1; then
    echo "[1/3] Creating virtual environment..."
    rm -rf .venv
    "$PY_BIN" -m venv .venv || pause_exit $?
fi

".venv/bin/python" -m pip install --upgrade pip >/dev/null 2>&1 || true

# 4. Install PyTorch + requirements if missing
if ! ".venv/bin/python" -c "import torch" >/dev/null 2>&1; then
    echo "[2/3] Installing PyTorch (Apple Silicon MPS / Intel CPU)..."
    ".venv/bin/python" -m pip install torch || pause_exit $?
else
    echo "[2/3] PyTorch already installed — skipping."
fi

echo "[3/3] Installing application dependencies..."
".venv/bin/python" -m pip install -r requirements.txt || pause_exit $?

echo ""
echo "Setup complete! Launching Jewellery Visual Search..."
".venv/bin/python" "$APP_FILE" || pause_exit $?
