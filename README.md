# 💎 Jewellery Visual Search

A local-only, AI-powered reverse image search desktop application for jewellery catalogues. Built with **CLIP ViT-L/14** embeddings, **FAISS** exact cosine-similarity search, and a dark-themed **Tkinter** desktop UI.

Works out of the box on **Windows**, **macOS (Apple Silicon & Intel)**, and **Linux**, automatically selecting the fastest available hardware (**NVIDIA CUDA → Apple MPS → CPU**).

---

## Step 1: Install Python (One-Time Prerequisite)

This app requires **Python 3.10 – 3.12** (recommended for prebuilt `torch` and `faiss-cpu` packages) with **Tkinter** enabled.

### Windows
1. Go to the official download page: [https://www.python.org/downloads/windows/](https://www.python.org/downloads/windows/)
2. Download the **Windows installer (64-bit)** for **Python 3.12** (or 3.10 / 3.11).
3. Run the installer:
   * ✅ **Check "Add python.exe to PATH"** at the bottom of the first screen.
   * Keep **"tcl/tk and IDLE"** checked (enabled by default).
   * Click **Install Now**.
4. Verify installation in Command Prompt:
   ```cmd
   python --version
   ```

### macOS (Apple Silicon & Intel)
Pick **one** option:
* **Option A — Official Installer (Easiest, includes Tkinter):**
  1. Go to [https://www.python.org/downloads/macos/](https://www.python.org/downloads/macos/)
  2. Download and run the **macOS universal2 installer** for **Python 3.12** (or 3.10 / 3.11).
* **Option B — Homebrew:**
  ```bash
  brew install python@3.12 python-tk@3.12
  ```
Verify installation in Terminal:
```bash
python3 --version
```

### Linux (Ubuntu / Debian / Fedora)
Install Python 3 along with `venv` and `tkinter`:
* **Ubuntu / Debian:**
  ```bash
  sudo apt update && sudo apt install -y python3 python3-venv python3-tk
  ```
* **Fedora:**
  ```bash
  sudo dnf install -y python3 python3-tkinter
  ```

---

## Step 2: Download & Launch (One-Click Launchers)

1. **Download this project:**
   * Either clone with Git:
     ```bash
     git clone https://github.com/kushal-gajera/Jewellery-Visual-Search.git
     cd Jewellery-Visual-Search
     ```
   * Or click the green **`<> Code` → `Download ZIP`** button on GitHub and unzip it.

2. **Double-click the launcher for your OS:**
   * **Windows:** Double-click `start_windows.bat`
     *(If Windows SmartScreen appears on a ZIP download, click **More info → Run anyway**.)*
   * **macOS:** Double-click `start_mac.command`
     *(If downloaded as a ZIP and macOS blocks it, open Terminal in the folder and run `xattr -d com.apple.quarantine start_mac.command && chmod +x start_mac.command`, or allow it via **System Settings → Privacy & Security → Open Anyway**.)*
   * **Linux:** Run `./start_linux.sh` (or `chmod +x start_linux.sh && ./start_linux.sh`).

### What happens automatically
* **First launch:** Creates `.venv/`, detects your hardware (NVIDIA CUDA, Apple Silicon MPS, or CPU), installs PyTorch + `requirements.txt`, and opens the app.
* **Every launch after that:** Opens immediately with no setup. You can create a Desktop shortcut/alias to the launcher file for everyday use.

---

## Key Features

* **Universal Hardware Acceleration**: Automatically uses NVIDIA CUDA (`fp16`), Apple Silicon MPS (`fp32`), or multi-threaded CPU (`fp32`), with dynamic GPU out-of-memory batch reduction and safe CPU fallback.
* **Smart Jewellery Preprocessing**: Detects white-background studio product photos for tight object cropping, applies gentle centre cropping on lifestyle photos, corrects EXIF phone rotation, and flattens transparent PNGs onto white.
* **Category-Aware Search**: Classifies images across 11 jewellery categories (`earrings`, `rings`, `necklaces`, `bracelets`, `bangles`, `pendants`, `chains`, `watches`, `brooches`, `anklets`, `other`) using folder/filename hints plus CLIP zero-shot text prototypes.
* **Incremental Index Updates**: `Update Index` embeds only newly added or modified files and removes deleted ones without rebuilding the entire database.
* **Cross-OS Index Portability**: Stores relative POSIX paths alongside local paths and handles Unicode Windows paths cleanly so indexes can be moved across machines.
* **Responsive Desktop GUI**: Background model loading, non-blocking search, smooth-scrolling 4-column results gallery, category quick-jump sidebar, click-to-copy file path, and double-click to open in the system image viewer.

---

## App Workflow

1. **Choose Dataset Folder**: Select the root folder containing your jewellery images (subfolders are scanned recursively; `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp` are supported).
2. **Build / Load / Update Index**:
   * **Build Index**: First-time indexing (~1.7 GB CLIP model downloads once). Saves index files to `~/.jewellery_search` (or your chosen directory).
   * **Load Index**: Instantly loads a previously built index.
   * **Update Index**: Incrementally embeds only new/modified images and removes deleted ones.
3. **Choose Query Image**: Pick any jewellery photo to search against the catalogue.
4. **Click Search Similar**: View matches grouped by category. Single-click a card to copy its file path; double-click to open the original image.

---

## Manual Installation (Optional)

If you prefer setting up the environment yourself instead of using the one-click launchers:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# Install PyTorch:
#   macOS (MPS / Intel) or CPU-only Windows / Linux:
pip install torch
#   Windows / Linux with NVIDIA GPU (CUDA 12.6):
pip install torch --index-url https://download.pytorch.org/whl/cu126

pip install -r requirements.txt
python jewellery_search.py
```

---

## Optional Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `JEWELLERY_DEVICE` | `auto` | Force compute backend: `auto` (CUDA → MPS → CPU), `cuda`, `mps`, or `cpu` |
| `JEWELLERY_BATCH` | Auto by device | Images per CLIP batch (32/16/8 on CUDA by VRAM, 16 on MPS, 8 on CPU) |
| `JEWELLERY_THREADS` | PyTorch default | Number of CPU threads for PyTorch |
| `JEWELLERY_PREP_WORKERS` | `min(4, CPU count)` | Background threads for image decoding and cropping |
| `JEWELLERY_MODEL` | `openai/clip-vit-large-patch14` | Hugging Face CLIP model ID (rebuild index after changing) |
| `JEWELLERY_PAD_SQUARE` | `0` | Set to `1` to letter-box crops to a square before CLIP (rebuild index after changing) |

---

## Project Files

```text
.
├── jewellery_search.py   # Complete cross-platform desktop application
├── requirements.txt      # Python dependencies (PyTorch installed by launcher or manually)
├── start_windows.bat     # One-click Windows launcher
├── start_mac.command     # One-click macOS launcher
├── start_linux.sh        # One-click Linux launcher
├── .gitignore            # Keeps .venv, caches, and local indexes out of Git
└── README.md             # Setup and usage documentation
```

Saved indexes and logs default to `~/.jewellery_search/` (`jewellery.faiss`, `jewellery_meta.json`, `category_embeddings.npy`, `manifest.json`, and `app.log`).
