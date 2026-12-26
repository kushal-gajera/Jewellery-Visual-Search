@echo off
setlocal EnableExtensions
cd /d "%~dp0"

title Jewellery Visual Search

set "APP_FILE=jewellery_search.py"
if not exist "%APP_FILE%" (
    echo [ERROR] %APP_FILE% was not found in: %CD%
    echo Make sure start_windows.bat is in the same folder as jewellery_search.py.
    pause
    exit /b 1
)

:: 1. If an existing .venv already has all dependencies working, launch immediately
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys, tkinter, torch, transformers, faiss, numpy, PIL; assert sys.version_info >= (3, 10)" >nul 2>nul
    if not errorlevel 1 goto :launch
)

:: 2. Find a real Python 3.10+ with venv + tkinter (skips Microsoft Store stub)
set "PY_CMD="
call :try_py "py -3.12"
if not defined PY_CMD call :try_py "py -3.11"
if not defined PY_CMD call :try_py "py -3.13"
if not defined PY_CMD call :try_py "py -3.10"
if not defined PY_CMD call :try_py "py -3"
if not defined PY_CMD call :try_py "python"
if not defined PY_CMD if exist "%USERPROFILE%\miniconda3\python.exe" call :try_py_exe "%USERPROFILE%\miniconda3\python.exe"
if not defined PY_CMD if exist "%USERPROFILE%\anaconda3\python.exe" call :try_py_exe "%USERPROFILE%\anaconda3\python.exe"

if not defined PY_CMD (
    echo [ERROR] No Python 3.10+ with Tkinter and venv support was found.
    echo.
    echo Please install Python 3.12 from https://www.python.org/downloads/windows/
    echo Check "Add python.exe to PATH" and keep "tcl/tk and IDLE" enabled.
    pause
    exit /b 1
)

echo ==============================================================
echo   First-time setup for Jewellery Visual Search (Windows)
echo   This runs ONCE. Future launches will open immediately.
echo ==============================================================
echo.

:: 3. Create .venv if missing or broken
if not exist ".venv\Scripts\python.exe" goto :make_venv
".venv\Scripts\python.exe" -c "import tkinter" >nul 2>nul
if errorlevel 1 goto :make_venv
goto :install_deps

:make_venv
echo [1/3] Creating virtual environment...
if exist ".venv" rmdir /s /q ".venv"
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
)

:install_deps
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul

".venv\Scripts\python.exe" -c "import torch" >nul 2>nul
if not errorlevel 1 (
    echo [2/3] PyTorch already installed -- skipping.
    goto :install_reqs
)

echo [2/3] Installing PyTorch...
where nvidia-smi >nul 2>nul
if errorlevel 1 goto :torch_cpu
nvidia-smi >nul 2>nul
if errorlevel 1 goto :torch_cpu

echo       NVIDIA GPU detected -- installing PyTorch with CUDA support...
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu132
if not errorlevel 1 goto :install_reqs
echo       CUDA 13.2 wheel unavailable -- trying CUDA 12.6...
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
if not errorlevel 1 goto :install_reqs
echo       CUDA install failed -- falling back to CPU PyTorch...

:torch_cpu
echo       Installing CPU PyTorch...
".venv\Scripts\python.exe" -m pip install torch
if errorlevel 1 (
    echo [ERROR] Failed to install PyTorch.
    pause
    exit /b 1
)

:install_reqs
echo [3/3] Installing application dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install requirements.txt.
    pause
    exit /b 1
)

echo.
echo Setup complete! Launching Jewellery Visual Search...

:launch
".venv\Scripts\python.exe" "%APP_FILE%"
if errorlevel 1 (
    echo.
    echo [ERROR] Jewellery Visual Search exited with an error.
    pause
    exit /b 1
)
exit /b 0

:try_py
%~1 -c "import sys, venv, tkinter; assert sys.version_info >= (3, 10)" >nul 2>nul
if not errorlevel 1 set "PY_CMD=%~1"
exit /b 0

:try_py_exe
"%~1" -c "import sys, venv, tkinter; assert sys.version_info >= (3, 10)" >nul 2>nul
if not errorlevel 1 set "PY_CMD=\"%~1\""
exit /b 0
