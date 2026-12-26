@echo off
setlocal EnableExtensions
cd /d "%~dp0"

title Jewellery Visual Search

:: 1. Locate Python 3
set "PY_CMD="
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 --version >nul 2>nul
    if %errorlevel%==0 set "PY_CMD=py -3"
)
if not defined PY_CMD (
    where python >nul 2>nul
    if %errorlevel%==0 (
        python --version >nul 2>nul
        if %errorlevel%==0 set "PY_CMD=python"
    )
)
if not defined PY_CMD (
    echo [ERROR] Python 3 was not found on this PC.
    echo Please install Python 3.10 - 3.12 from https://www.python.org/downloads/
    echo Make sure to check "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)

:: 2. First-time setup (creates .venv and installs dependencies once)
if not exist ".venv\.installed" (
    echo ==============================================================
    echo   First-time setup for Jewellery Visual Search
    echo   This runs ONCE. Future launches will open immediately.
    echo ==============================================================
    echo.

    if not exist ".venv\Scripts\python.exe" (
        echo [1/3] Creating virtual environment...
        %PY_CMD% -m venv .venv
        if errorlevel 1 (
            echo [ERROR] Failed to create virtual environment.
            pause
            exit /b 1
        )
    )

    ".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul

    echo [2/3] Installing PyTorch...
    where nvidia-smi >nul 2>nul
    if %errorlevel%==0 (
        nvidia-smi >nul 2>nul
        if %errorlevel%==0 (
            echo       NVIDIA GPU detected -- installing PyTorch with CUDA support...
            ".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
            if errorlevel 1 (
                echo       CUDA install failed -- falling back to CPU PyTorch...
                ".venv\Scripts\python.exe" -m pip install torch
            )
        ) else (
            echo       Installing CPU PyTorch...
            ".venv\Scripts\python.exe" -m pip install torch
        )
    ) else (
        echo       Installing CPU PyTorch...
        ".venv\Scripts\python.exe" -m pip install torch
    )
    if errorlevel 1 (
        echo [ERROR] Failed to install PyTorch.
        pause
        exit /b 1
    )

    echo [3/3] Installing application dependencies...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install requirements.txt.
        pause
        exit /b 1
    )

    echo ok > ".venv\.installed"
    echo.
    echo Setup complete! Launching Jewellery Visual Search...
)

:: 3. Launch application
".venv\Scripts\python.exe" jewellery_search.py
if errorlevel 1 (
    echo.
    echo [ERROR] Jewellery Visual Search exited with an error.
    pause
    exit /b 1
)
