# 💎 Jewellery Visual Search

A local-only, AI-powered reverse image search desktop application for jewellery catalogues. Built with **CLIP ViT-L/14** embeddings, **FAISS** exact cosine-similarity search, and a dark-themed **Tkinter** desktop UI.

Works out of the box on **Windows**, **macOS (Apple Silicon & Intel)**, and **Linux**, automatically selecting the fastest available hardware (**NVIDIA CUDA → Apple MPS → CPU**).

---

## Quick Start (One-Click Launchers)

Make sure **Python 3.10 – 3.12** is installed (on Windows, check **"Add python.exe to PATH"** during setup; on Debian/Ubuntu Linux, install `sudo apt install python3-tk python3-venv`).

1. Download or clone this repository:
   ```bash
   git clone https://github.com/kushal-gajera/Jewellery-Visual-Search.git
   ```
2. **Double-click the launcher for your OS:**
   * **Windows:** `start_windows.bat`
   * **macOS:** `start_mac.command` *(first time: right-click → **Open** if macOS asks to confirm)*
   * **Linux:** `./start_linux.sh`

On the **first run**, the launcher automatically creates `.venv/`, detects whether you have an NVIDIA GPU (CUDA) or Apple Silicon (MPS) or CPU, installs PyTorch + `requirements.txt`, and opens the app.
On **every launch after that**, it opens immediately — you can create a Desktop shortcut/alias to the launcher file for everyday use.

---

## Key Features

* **Universal Hardware Acceleration**: Automatically uses NVIDIA CUDA (`fp16`), Apple Silicon MPS (`fp32`), or multi-threaded CPU (`fp32`), with dynamic GPU out-of-memory batch reduction and safe CPU fallback.
* **Smart Jewellery Preprocessing**: Detects white-background studio product photos for tight object cropping, applies gentle centre cropping on lifestyle photos, corrects EXIF phone rotation, and flattens transparent PNGs onto white.
* **Category-Aware Search**: Classifies images across 11 jewellery categories (`earrings`, `rings`, `necklaces`, `bracelets`, `bangles`, `pendants`, `chains`, `watches`, `brooches`, `anklets`, `other`) using folder/filename hints plus CLIP zero-shot text prototypes.
* **Incremental Index Updates**: `Update Index` embeds only newly added or modified files and removes deleted ones without rebuilding the entire database.
* **Cross-OS Index Portability**: Stores relative POSIX paths alongside local paths and handles Unicode Windows paths cleanly so indexes can be moved across machines.
* **Responsive Desktop GUI**: Background model loading, non-blocking search, smooth-scrolling 4-column results gallery, category quick-jump sidebar, click-to-copy file path, and double-click to open in the system image viewer.

---

## Manual Installation (Optional)

If you prefer managing your own environment instead of using the one-click launchers:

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

## App Workflow

1. **Choose Dataset Folder**: Select the root folder containing your jewellery images (subfolders are scanned recursively; `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp` are supported).
2. **Build / Load / Update Index**:
   * **Build Index**: First-time indexing (~1.7 GB CLIP model downloads once). Saves index files to `~/.jewellery_search` (or your chosen directory).
   * **Load Index**: Instantly loads a previously built index.
   * **Update Index**: Incrementally embeds only new/modified images and removes deleted ones.
3. **Choose Query Image**: Pick any jewellery photo to search against the catalogue.
4. **Click Search Similar**: View matches grouped by category. Single-click a card to copy its file path; double-click to open the original image.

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
