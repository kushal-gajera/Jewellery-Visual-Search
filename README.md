# 💎 Jewellery Visual Search

A local-only, AI-powered reverse image search desktop application for jewellery catalogues. Built with **CLIP ViT-L/14** embeddings, **FAISS** exact cosine-similarity search, and a dark-themed **Tkinter** desktop UI.

Works out of the box on **Windows**, **macOS (Apple Silicon & Intel)**, and **Linux**, automatically selecting the fastest available hardware (**NVIDIA CUDA → Apple MPS → CPU**).

---

## Key Features

* **Universal Hardware Acceleration**: Automatically uses NVIDIA CUDA (`fp16`), Apple Silicon MPS (`fp32`), or multi-threaded CPU (`fp32`), with dynamic GPU out-of-memory batch reduction and safe CPU fallback.
* **Smart Jewellery Preprocessing**: Detects white-background studio product photos for tight object cropping, applies gentle centre cropping on lifestyle photos, corrects EXIF phone rotation, and flattens transparent PNGs onto white.
* **Category-Aware Search**: Classifies images across 11 jewellery categories (`earrings`, `rings`, `necklaces`, `bracelets`, `bangles`, `pendants`, `chains`, `watches`, `brooches`, `anklets`, `other`) using folder/filename hints plus CLIP zero-shot text prototypes.
* **Incremental Index Updates**: `Update Index` embeds only newly added or modified files and removes deleted ones without rebuilding the entire database.
* **Cross-OS Index Portability**: Stores relative POSIX paths alongside local paths and handles Unicode Windows paths cleanly so indexes can be moved across machines.
* **Responsive Desktop GUI**: Background model loading, non-blocking search, smooth-scrolling 4-column results gallery, category quick-jump sidebar, click-to-copy file path, and double-click to open in the system image viewer.

---

## Requirements

* **Python 3.10 – 3.12** (recommended for prebuilt `faiss-cpu` and `torch` wheels)
* ~2 GB free disk space on first run (automatically downloads `openai/clip-vit-large-patch14` from Hugging Face Hub)
* Tkinter (included with standard Windows/macOS Python installers; on Debian/Ubuntu Linux run `sudo apt install python3-tk`)

---

## Installation

### 1. Clone the repository & create a virtual environment

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python -m venv .venv
```

Activate the virtual environment:

* **Windows (Command Prompt):** `.venv\Scripts\activate`
* **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
* **macOS / Linux:** `source .venv/bin/activate`

### 2. Install PyTorch for your hardware

* **macOS (Apple Silicon MPS or Intel CPU), or CPU-only Windows / Linux:**
  ```bash
  pip install torch
  ```
* **Windows / Linux with an NVIDIA GPU (CUDA 12.6):**
  ```bash
  pip install torch --index-url https://download.pytorch.org/whl/cu126
  ```

### 3. Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
python jewellery_search.py
```

### Quick Start Workflow

1. **Choose Dataset Folder**: Select the root folder containing your jewellery images (subfolders are scanned recursively; `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp` are supported).
2. **Build / Load / Update Index**:
   * **Build Index**: First-time indexing of the dataset. Saves index files to `~/.jewellery_search` (or your chosen save directory).
   * **Load Index**: Instantly loads a previously built index.
   * **Update Index**: Incrementally embeds only new/modified images and removes deleted ones.
3. **Choose Query Image**: Pick any jewellery photo to search against the catalogue.
4. **Click Search Similar**: View matches grouped by category. Single-click a card to copy its file path; double-click to open the original image.

---

## Optional Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `JEWELLERY_DEVICE` | `auto` | Force compute backend: `auto` (CUDA → MPS → CPU), `cuda`, `mps`, or `cpu` |
| `JEWELLERY_BATCH` | Auto by device | Images per CLIP batch (default: 32/16/8 on CUDA by VRAM, 16 on MPS, 8 on CPU) |
| `JEWELLERY_THREADS` | PyTorch default | Number of CPU threads for PyTorch |
| `JEWELLERY_PREP_WORKERS` | `min(4, CPU count)` | Background threads for image decoding and cropping |
| `JEWELLERY_MODEL` | `openai/clip-vit-large-patch14` | Hugging Face CLIP model ID (rebuild index after changing) |
| `JEWELLERY_PAD_SQUARE` | `0` | Set to `1` to letter-box crops to a square before CLIP (rebuild index after changing) |

**Example — force CPU mode:**
* macOS / Linux: `JEWELLERY_DEVICE=cpu python jewellery_search.py`
* Windows PowerShell: `$env:JEWELLERY_DEVICE="cpu"; python jewellery_search.py`

---

## Project Files

```text
.
├── jewellery_search.py   # Complete cross-platform desktop application
├── requirements.txt      # Python dependencies (install torch separately for CUDA/CPU/MPS)
└── README.md             # Setup and usage documentation
```

Saved indexes and logs default to `~/.jewellery_search/` (`jewellery.faiss`, `jewellery_meta.json`, `category_embeddings.npy`, `manifest.json`, and `app.log`).
