#!/usr/bin/env python3
"""
jewellery_search.py
===================
Universal local jewellery reverse-image search desktop app (v3).

Cross-platform & Hardware Support
---------------------------------
  OS       : Windows 10/11, macOS (Apple Silicon & Intel), Linux
  Compute  : Auto-detects NVIDIA CUDA (fp16) -> Apple MPS (fp32) -> CPU (fp32)
             with automatic OOM batch-shrinking and safe CPU fallback.
  Stack    : CLIP ViT-Large/Patch14 (768-d L2-normalised) + FAISS IndexFlatIP + Tkinter

Environment variables (all optional)
------------------------------------
  JEWELLERY_DEVICE        auto (default: CUDA -> MPS -> CPU) | cuda | mps | cpu
  JEWELLERY_THREADS       CPU threads for PyTorch (default: PyTorch decides)
  JEWELLERY_PREP_WORKERS  image-decoding threads (default: min(4, CPU count))
  JEWELLERY_BATCH         images per CLIP call (default: auto by device)
  JEWELLERY_MODEL         Hugging Face CLIP model id (rebuild index after changing)
  JEWELLERY_PAD_SQUARE    1 = pad crops to square before CLIP (rebuild index)

Usage
-----
    python jewellery_search.py
"""

import os
import re
import sys
import json
import time
import ctypes
import datetime
import logging
import itertools
import importlib.util
import threading
import traceback
import subprocess
from collections import defaultdict, deque, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Optional, List, Dict, Tuple

# ── Cross-platform runtime guards (must be set BEFORE importing torch/faiss) ──
# Prevent duplicate OpenMP runtime aborts (torch + faiss-cpu on macOS & Windows)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# Avoid Hugging Face tokenizer fork/semaphore warnings on macOS/Linux
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Allow unsupported Apple Metal (MPS) ops to fall back to CPU instead of crashing
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Enable crisp High-DPI rendering on Windows before Tk initializes
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
except ImportError:
    print("Error: Tkinter is not installed in this Python environment.")
    if sys.platform.startswith("linux"):
        print("Install it with:  sudo apt install python3-tk   (or your distro equivalent)")
    elif sys.platform == "darwin":
        print("Install it with:  brew install python-tk")
    else:
        print("Re-run the Python installer and enable 'tcl/tk and IDLE'.")
    sys.exit(1)

import numpy as np
from PIL import Image, ImageTk, ImageOps

LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


# ═══════════════════════════════════════════════════════════════════════════════
#  0 ·  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

CLIP_MODEL_ID   = os.environ.get("JEWELLERY_MODEL", "openai/clip-vit-large-patch14")
SUPPORTED_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
DEFAULT_TOP_K   = 60
THUMB_SIZE      = (148, 148)

INDEX_FNAME     = "jewellery.faiss"
META_FNAME      = "jewellery_meta.json"
CATEMB_FNAME    = "category_embeddings.npy"
MANIFEST_FNAME  = "manifest.json"
DEFAULT_SAVEDIR = str(Path.home() / ".jewellery_search")

# Category-filtering thresholds
CAT_CONF_THRESH = 0.22   # CLIP zero-shot confidence; below -> global visual search
CROSS_CAT_FRAC  = 0.10   # <= 10% of top_k may come from non-matching categories

# Efficiency settings (all overridable via environment variables)
ENV_BATCH_SIZE  = os.environ.get("JEWELLERY_BATCH")
PREP_WORKERS    = max(1, int(os.environ.get(
    "JEWELLERY_PREP_WORKERS", str(min(4, os.cpu_count() or 1)))))
PREFETCH        = 32
DECODE_MIN_SIDE = 1024
PAD_TO_SQUARE   = os.environ.get("JEWELLERY_PAD_SQUARE", "0") == "1"
THUMB_CACHE_MAX = 600
INDEX_VERSION   = 3

log = logging.getLogger("jewellery")


# ═══════════════════════════════════════════════════════════════════════════════
#  1 ·  JEWELLERY TAXONOMY
# ═══════════════════════════════════════════════════════════════════════════════

CATEGORIES: List[str] = [
    "earrings", "rings", "necklaces", "bracelets",
    "bangles",  "pendants", "chains",  "watches",
    "brooches", "anklets",  "other",
]

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "earrings":  ["earring", "ear stud", "studs", "jhumka", "jhumki",
                  "bali", "chandbali", "hoop", "dangle", "drop earring",
                  "chandelier earring", "ear ring"],
    "rings":     ["ring", "solitaire", "cocktail ring", "engagement ring",
                  "band ring", "midi ring", "finger ring"],
    "necklaces": ["necklace", "choker", "collar", "haar", "rani haar",
                  "mangalsutra", "matinee", "layered necklace"],
    "bracelets": ["bracelet", "tennis bracelet", "charm bracelet", "wristlet"],
    "bangles":   ["bangle", "bangles", "kada", "kara"],
    "pendants":  ["pendant", "locket", "charm pendant"],
    "chains":    ["chain", "link chain", "rope chain", "figaro"],
    "watches":   ["watch", "timepiece", "wristwatch"],
    "brooches":  ["brooch", "broach", "pin brooch"],
    "anklets":   ["anklet", "payal", "ankle chain", "ankle bracelet"],
}

CATEGORY_PROMPTS: Dict[str, List[str]] = {
    "earrings": [
        "a pair of earrings jewellery",
        "gold earrings on display",
        "diamond earring stud jewellery",
        "hoop earrings fashion jewellery",
        "dangling drop earrings jewellery",
        "jhumka Indian jewellery earrings",
        "ear stud jewellery white background",
    ],
    "rings": [
        "a finger ring jewellery",
        "gold diamond ring jewellery",
        "engagement solitaire ring",
        "cocktail ring jewellery",
        "gemstone ring close up",
        "silver finger ring jewellery",
    ],
    "necklaces": [
        "a necklace jewellery",
        "gold necklace jewellery",
        "diamond necklace jewellery",
        "choker necklace jewellery",
        "layered gold necklace",
        "pearl necklace jewellery",
    ],
    "bracelets": [
        "a bracelet jewellery",
        "tennis bracelet gold",
        "gold bracelet wrist jewellery",
        "diamond bracelet jewellery",
        "charm bracelet jewellery",
    ],
    "bangles": [
        "bangles jewellery",
        "gold bangle jewellery",
        "glass bangles",
        "kada bangle Indian jewellery",
        "diamond bangle jewellery",
    ],
    "pendants": [
        "a pendant jewellery",
        "gold pendant locket jewellery",
        "diamond pendant jewellery",
        "heart pendant jewellery",
        "charm pendant necklace",
    ],
    "chains": [
        "a gold chain necklace jewellery",
        "silver chain necklace jewellery",
        "link chain jewellery",
        "rope chain gold jewellery",
        "figaro chain jewellery",
    ],
    "watches": [
        "a luxury wristwatch",
        "gold watch timepiece jewellery",
        "diamond studded watch jewellery",
        "ladies watch jewellery",
    ],
    "brooches": [
        "a brooch pin jewellery",
        "gold brooch jewellery",
        "floral brooch jewellery",
        "diamond brooch jewellery",
    ],
    "anklets": [
        "an anklet payal jewellery",
        "gold anklet jewellery",
        "silver anklet jewellery",
        "beaded anklet jewellery",
    ],
    "other": [
        "fashion jewellery accessory",
        "decorative jewellery item",
        "jewellery ornament accessory",
    ],
}


# ═══════════════════════════════════════════════════════════════════════════════
#  2 ·  PATH & CATEGORY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _to_rel_posix(path: Path, root: str) -> Optional[str]:
    """Return a POSIX-style relative path for cross-OS index portability."""
    if not root:
        return None
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except Exception:
        return None


def _norm_path(p: str) -> str:
    """Case-normalised path string (prevents drive/case mismatches on Windows)."""
    return os.path.normcase(os.path.normpath(p))


def infer_category_from_path(path: str, root: str = "") -> Optional[str]:
    """
    Guess the category from folder and file names BELOW the dataset root
    using whole-word matching.
    """
    try:
        rel = os.path.relpath(path, root) if root else path
    except ValueError:
        rel = path
    words = re.findall(r"[a-z]+", rel.lower())
    text = " " + " ".join(words) + " "
    best_cat, best_n = None, 0
    for cat, keywords in CATEGORY_KEYWORDS.items():
        n = sum((f" {kw} " in text) or (f" {kw}s " in text) for kw in keywords)
        if n > best_n:
            best_n, best_cat = n, cat
    return best_cat if best_n else None


# ═══════════════════════════════════════════════════════════════════════════════
#  3 ·  IMAGE LOADING AND PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def _flatten_to_rgb(img: Image.Image) -> Image.Image:
    """Convert image to RGB, compositing transparency onto a white background."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.getchannel("A"))
        return bg
    return img.convert("RGB")


def load_rgb(path, min_side: int = DECODE_MIN_SIDE) -> Image.Image:
    """Open an image upright (EXIF-aware) as RGB, down-decoding huge JPEGs."""
    with Image.open(path) as img:
        if min_side and img.format == "JPEG":
            img.draft("RGB", (min_side, min_side))
        img = ImageOps.exif_transpose(img)
        return _flatten_to_rgb(img)


def pad_to_square(img: Image.Image, fill=(255, 255, 255)) -> Image.Image:
    """Letter-box to a square so CLIP's centre-crop cannot cut off long items."""
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def _finish(crop: Image.Image) -> Image.Image:
    return pad_to_square(crop) if PAD_TO_SQUARE else crop


def preprocess_for_clip(img: Image.Image) -> Image.Image:
    """
    Two-branch preprocessing to focus CLIP on the jewellery item:
      Branch A - white-background product photos (>35% near-white): tight crop + 8% pad.
      Branch B - model / lifestyle photos: gentle 92% centre crop.
    """
    rgb = img if img.mode == "RGB" else _flatten_to_rgb(img)
    arr = np.array(rgb)

    white_frac = float(np.mean(np.all(arr > 245, axis=2)))
    if white_frac > 0.35:
        content = np.any(arr < 230, axis=2)
        rows = np.where(content.any(axis=1))[0]
        cols = np.where(content.any(axis=0))[0]

        if len(rows) > 20 and len(cols) > 20:
            r1, r2 = int(rows[0]), int(rows[-1])
            c1, c2 = int(cols[0]), int(cols[-1])
            pr = max(8, int((r2 - r1) * 0.08))
            pc = max(8, int((c2 - c1) * 0.08))
            r1 = max(0, r1 - pr)
            r2 = min(arr.shape[0], r2 + pr)
            c1 = max(0, c1 - pc)
            c2 = min(arr.shape[1], c2 + pc)
            return _finish(rgb.crop((c1, r1, c2, r2)))

    w, h = rgb.size
    nw, nh = int(w * 0.92), int(h * 0.92)
    l, t = (w - nw) // 2, (h - nh) // 2
    return _finish(rgb.crop((l, t, l + nw, t + nh)))


# ═══════════════════════════════════════════════════════════════════════════════
#  4 ·  UNIVERSAL CLIP MODEL SINGLETON (CUDA / MPS / CPU)
# ═══════════════════════════════════════════════════════════════════════════════

_model:        object = None
_processor:    object = None
_device:       str    = ""
_device_label: str    = ""
_clip_lock = threading.Lock()


def _mps_available(torch) -> bool:
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(mps and mps.is_built() and mps.is_available())


def _pick_device(torch) -> str:
    """
    JEWELLERY_DEVICE = auto | cuda | mps | cpu.
    Default 'auto' picks: CUDA (NVIDIA) -> MPS (Apple Silicon) -> CPU.
    """
    want = os.environ.get("JEWELLERY_DEVICE", "auto").strip().lower()
    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = _mps_available(torch)

    if want == "cuda":
        if cuda_ok:
            return "cuda"
        log.warning("JEWELLERY_DEVICE=cuda requested but CUDA is unavailable; falling back.")
    elif want == "mps":
        if mps_ok:
            return "mps"
        log.warning("JEWELLERY_DEVICE=mps requested but MPS is unavailable; falling back.")
    elif want == "cpu":
        return "cpu"

    if cuda_ok:
        return "cuda"
    if mps_ok:
        return "mps"
    return "cpu"


def _describe_device(dev: str, torch) -> str:
    if dev == "cuda":
        try:
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            return f"CUDA · {name} ({vram_gb:.1f} GB)"
        except Exception:
            return "CUDA GPU"
    if dev == "mps":
        return "Apple MPS (Metal GPU)"
    return f"CPU ({torch.get_num_threads()} threads)"


def _default_batch_size(dev: str, torch) -> int:
    """Pick a safe default batch size for the detected hardware."""
    if ENV_BATCH_SIZE:
        try:
            return max(1, int(ENV_BATCH_SIZE))
        except ValueError:
            pass
    if dev == "cuda":
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            return 32 if vram_gb >= 8.0 else (16 if vram_gb >= 5.0 else 8)
        except Exception:
            return 16
    if dev == "mps":
        return 16
    return 8


def _clear_accel_cache(dev: str, torch):
    if dev == "cuda":
        torch.cuda.empty_cache()
    elif dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _is_oom_error(ex: Exception) -> bool:
    msg = str(ex).lower()
    return any(tok in msg for tok in (
        "out of memory", "mps backend out of memory", "cuda error: out of memory",
        "not enough memory", "alloc"
    ))


def load_clip():
    """
    Thread-safe singleton loader for CLIP.
    Uses fp16 on CUDA (half VRAM, faster) and fp32 on MPS/CPU (maximum stability).
    Automatically falls back to CPU if GPU initialisation fails.
    """
    global _model, _processor, _device, _device_label
    if _model is not None:
        return _model, _processor, _device

    with _clip_lock:
        if _model is not None:
            return _model, _processor, _device

        import torch
        from transformers import CLIPModel, CLIPProcessor

        threads = os.environ.get("JEWELLERY_THREADS")
        if threads:
            torch.set_num_threads(max(1, int(threads)))

        dev = _pick_device(torch)
        proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
        model = CLIPModel.from_pretrained(CLIP_MODEL_ID)

        if dev != "cpu":
            try:
                target_dtype = torch.float16 if dev == "cuda" else torch.float32
                model = model.to(device=dev, dtype=target_dtype)
            except Exception as ex:
                log.warning("Failed to initialise CLIP on %s (%s); falling back to CPU.", dev, ex)
                _clear_accel_cache(dev, torch)
                dev = "cpu"
                model = model.to(device="cpu", dtype=torch.float32)
        else:
            model = model.to(device="cpu", dtype=torch.float32)

        model.eval()
        label = _describe_device(dev, torch)
        log.info("Loaded %s on %s", CLIP_MODEL_ID, label)

        _processor, _device, _device_label = proc, dev, label
        _model = model  # assign last so lock-free readers only see fully ready state
        return _model, _processor, _device


def get_device_label() -> str:
    return _device_label or _device or "detecting…"


def _as_tensor(f, torch):
    """Handle both transformers v4 (Tensor) and v5+ (BaseModelOutputWithPooling)."""
    if isinstance(f, torch.Tensor):
        return f
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        if hasattr(f, attr) and getattr(f, attr) is not None:
            return getattr(f, attr)
    return f[0]


def _img_emb(images: List[Image.Image], batch: int = 0) -> np.ndarray:
    """
    L2-normalised float32 image embeddings, shape (N, dim).
    Automatically shrinks batch size on GPU OOM instead of crashing.
    """
    import torch
    model, proc, dev = load_clip()
    model_dtype = next(model.parameters()).dtype
    cur_batch = batch or _default_batch_size(dev, torch)
    parts: List[np.ndarray] = []

    i = 0
    while i < len(images):
        chunk = images[i : i + cur_batch]
        try:
            inp = proc(images=chunk, return_tensors="pt", padding=True)
            inp = {
                k: (v.to(device=dev, dtype=model_dtype) if k == "pixel_values" else v.to(dev))
                for k, v in inp.items()
            }
            with torch.inference_mode():
                f = _as_tensor(model.get_image_features(**inp), torch)
                f = torch.nn.functional.normalize(f.float(), dim=-1)
            parts.append(f.detach().cpu().numpy().astype(np.float32))
            i += len(chunk)
        except RuntimeError as ex:
            if dev != "cpu" and _is_oom_error(ex) and cur_batch > 1:
                _clear_accel_cache(dev, torch)
                cur_batch = max(1, cur_batch // 2)
                log.warning("GPU OOM on %s — retrying with batch size %d", dev, cur_batch)
                continue
            raise

    return np.vstack(parts)


def _txt_emb(texts: List[str]) -> np.ndarray:
    """L2-normalised float32 text embeddings, shape (N, dim)."""
    import torch
    model, proc, dev = load_clip()
    inp = proc(text=texts, return_tensors="pt", padding=True, truncation=True)
    inp = {k: v.to(dev) for k, v in inp.items()}
    with torch.inference_mode():
        f = _as_tensor(model.get_text_features(**inp), torch)
        f = torch.nn.functional.normalize(f.float(), dim=-1)
    return f.detach().cpu().numpy().astype(np.float32)


def _build_cat_protos() -> np.ndarray:
    """One prototype per category: normalised mean of its prompt embeddings."""
    rows: List[np.ndarray] = []
    for cat in CATEGORIES:
        embs = _txt_emb(CATEGORY_PROMPTS[cat])
        proto = embs.mean(axis=0)
        proto /= np.linalg.norm(proto) + 1e-9
        rows.append(proto)
    return np.vstack(rows).astype(np.float32)


def classify_emb(img_emb: np.ndarray,
                 cat_protos: np.ndarray) -> Tuple[str, float]:
    """Best category and its raw cosine similarity."""
    sims = cat_protos @ img_emb
    idx = int(np.argmax(sims))
    return CATEGORIES[idx], float(sims[idx])


# ── FAISS: import once, single-threaded, Windows Unicode-safe I/O ──────────
_faiss_mod = None


def _faiss():
    global _faiss_mod
    if _faiss_mod is None:
        import faiss
        try:
            faiss.omp_set_num_threads(1)
        except Exception:
            pass
        _faiss_mod = faiss
    return _faiss_mod


def _faiss_write(index, path: Path):
    """Write FAISS index safely even on Windows paths with Unicode characters."""
    faiss = _faiss()
    p_str = str(path)
    try:
        if sys.platform == "win32" and not p_str.isascii():
            raise UnicodeError("Non-ASCII path on Windows")
        faiss.write_index(index, p_str)
    except Exception:
        raw = faiss.serialize_index(index)
        path.write_bytes(raw.tobytes())


def _faiss_read(path: Path):
    """Read FAISS index safely even on Windows paths with Unicode characters."""
    faiss = _faiss()
    p_str = str(path)
    try:
        if sys.platform == "win32" and not p_str.isascii():
            raise UnicodeError("Non-ASCII path on Windows")
        return faiss.read_index(p_str)
    except Exception:
        buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return faiss.deserialize_index(buf)


# ── File scanning & bounded-memory prefetching ─────────────────────────────
def scan_images(root) -> List[Path]:
    """Find every supported image under *root*, de-duplicated and sorted."""
    found: Dict[str, Path] = {}
    for p in Path(root).rglob("*"):
        try:
            if (p.suffix.lower() in SUPPORTED_EXTS
                    and not p.name.startswith("._") and p.is_file()):
                rp = p.resolve()
                found[_norm_path(str(rp))] = rp
        except OSError:
            continue
    return sorted(found.values())


def _prefetch(items, fn, workers: int = PREP_WORKERS, window: int = PREFETCH):
    """Yield fn(item) in order with bounded look-ahead on a thread pool."""
    if workers <= 1:
        for x in items:
            yield fn(x)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        it = iter(items)
        pending = deque(pool.submit(fn, x) for x in itertools.islice(it, window))
        while pending:
            result = pending.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(pool.submit(fn, nxt))
            yield result


# ═══════════════════════════════════════════════════════════════════════════════
#  5 ·  INDEX  (build · update · search · save · load)
# ═══════════════════════════════════════════════════════════════════════════════

class JewelleryIndex:
    """Single FAISS IndexFlatIP over all jewellery images with portable metadata."""

    def __init__(self):
        self.faiss_index = None
        self.metadata: List[Dict] = []
        self.cat_protos: Optional[np.ndarray] = None
        self.dataset_root: Optional[str] = None
        self.skipped: List[Tuple[str, str]] = []
        self.warnings: List[str] = []
        self.known_bad: Dict[str, List[float]] = {}

    def resolve_record_path(self, rec: Dict, fallback_root: Optional[str] = None) -> str:
        """
        Return an existing local path for *rec*.
        If an index was copied from another OS/machine, resolves via rel_path.
        """
        p = rec.get("path", "")
        if p and os.path.exists(p):
            return p
        rel = rec.get("rel_path")
        if rel:
            for base in (fallback_root, self.dataset_root):
                if base:
                    cand = Path(base) / Path(*PurePosixPath(rel).parts)
                    if cand.exists():
                        return str(cand)
        return p

    def _prep_one(self, p: Path, root: str):
        try:
            st = p.stat()
            pil = preprocess_for_clip(load_rgb(p))
            rec = {
                "path":     str(p),
                "rel_path": _to_rel_posix(p, root),
                "filename": p.name,
                "parent":   p.parent.name,
                "category": infer_category_from_path(str(p), root),
                "mtime":    st.st_mtime,
                "size":     st.st_size,
            }
            return rec, pil, None
        except Exception as ex:
            return {"path": str(p)}, None, ex

    def _embed_files(self, paths: List[Path], root: str,
                     progress_cb=None, label: str = "Indexed"):
        import torch
        _, _, dev = load_clip()
        batch_size = _default_batch_size(dev, torch)

        total = len(paths)
        metas: List[Dict] = []
        parts: List[np.ndarray] = []
        skipped: List[Tuple[str, str]] = []
        bad_sigs: Dict[str, List[float]] = {}
        buf_imgs: List[Image.Image] = []
        buf_meta: List[Dict] = []
        done = 0

        def flush():
            nonlocal done
            if not buf_imgs:
                return
            try:
                embs = _img_emb(buf_imgs, batch=batch_size)
                cats = [rec["category"] or classify_emb(e, self.cat_protos)[0]
                        for rec, e in zip(buf_meta, embs)]
                for rec, e, c in zip(buf_meta, embs, cats):
                    rec["category"] = c
                    metas.append(rec)
                    parts.append(e)
                    done += 1
            except Exception as ex:
                log.exception("Embedding a batch of %d images failed", len(buf_meta))
                skipped.extend((r["path"], f"embedding failed: {ex!r}") for r in buf_meta)
            finally:
                buf_imgs.clear()
                buf_meta.clear()

        for rec, pil, err in _prefetch(paths, lambda p: self._prep_one(p, root)):
            if err is not None:
                log.warning("Skipped %s: %r", rec["path"], err)
                skipped.append((rec["path"], repr(err)))
                try:
                    st = os.stat(rec["path"])
                    bad_sigs[_norm_path(rec["path"])] = [st.st_mtime, st.st_size]
                except OSError:
                    pass
                continue
            buf_imgs.append(pil)
            buf_meta.append(rec)
            if len(buf_imgs) >= batch_size:
                flush()
                _cb(progress_cb, done, total, f"{label} {done} / {total} images…")
        flush()

        vecs = (np.vstack(parts).astype(np.float32) if parts
                else np.zeros((0, 0), dtype=np.float32))
        return metas, vecs, skipped, bad_sigs

    def _is_known_bad(self, p: Path) -> bool:
        sig = self.known_bad.get(_norm_path(str(p))) or self.known_bad.get(str(p))
        if not sig:
            return False
        try:
            st = p.stat()
        except OSError:
            return False
        return abs(sig[0] - st.st_mtime) <= 1e-3 and sig[1] == st.st_size

    def _install(self, metas: List[Dict], vecs: np.ndarray):
        faiss = _faiss()
        rows = []
        for i, m in enumerate(metas):
            rec = {"id": i}
            rec.update({k: v for k, v in m.items() if k != "id"})
            rows.append(rec)
        index = faiss.IndexFlatIP(int(vecs.shape[1]))
        index.add(np.ascontiguousarray(vecs, dtype=np.float32))
        self.faiss_index = index
        self.metadata = rows

    def build(self, root: str, progress_cb=None):
        paths = scan_images(root)
        total = len(paths)
        if total == 0:
            raise ValueError(f"No supported images found in: {root}")

        _cb(progress_cb, 0, total, f"Found {total} images — loading CLIP model…")
        load_clip()

        _cb(progress_cb, 0, total, "Computing category text prototypes…")
        self.cat_protos = _build_cat_protos()

        metas, vecs, skipped, bad = self._embed_files(paths, root, progress_cb)
        if not metas:
            raise ValueError("No valid images could be embedded.")

        self._install(metas, vecs)
        self.skipped = skipped
        self.known_bad = bad
        self.dataset_root = str(Path(root).resolve())

        note = f", {len(skipped)} skipped" if skipped else ""
        _cb(progress_cb, total, total,
            f"✓ Index built — {len(metas)} images, {vecs.shape[1]}-d embeddings{note}.")

    def update(self, root: str, progress_cb=None) -> Dict[str, int]:
        if not self.is_ready:
            raise RuntimeError("Load or build an index first.")

        root_res = Path(root).resolve()
        prefix_norm = _norm_path(str(root_res)) + os.sep
        on_disk = {_norm_path(str(p)): p for p in scan_images(root)}
        old_rows = set()

        keep_rows: List[int] = []
        changed: List[Path] = []
        removed = 0

        for i, m in enumerate(self.metadata):
            pth_norm = _norm_path(m["path"])
            if not pth_norm.startswith(prefix_norm):
                keep_rows.append(i)
                old_rows.add(pth_norm)
                continue
            if pth_norm not in on_disk:
                removed += 1
                continue
            old_rows.add(pth_norm)
            st = on_disk[pth_norm].stat()
            if "mtime" in m:
                if abs(m["mtime"] - st.st_mtime) > 1e-3 or m.get("size") != st.st_size:
                    changed.append(on_disk[pth_norm])
                    continue
            else:
                m["mtime"], m["size"] = st.st_mtime, st.st_size
            if not m.get("rel_path"):
                m["rel_path"] = _to_rel_posix(on_disk[pth_norm], str(root_res))
            keep_rows.append(i)

        new_paths = [p for k, p in on_disk.items()
                     if k not in old_rows and not self._is_known_bad(p)]
        todo = new_paths + changed
        stats = {"added": 0, "changed": 0, "removed": removed,
                 "kept": len(keep_rows), "skipped": 0, "modified": False}

        if not todo and not removed:
            _cb(progress_cb, 1, 1, "Index is already up to date.")
            return stats

        if self.cat_protos is None:
            load_clip()
            self.cat_protos = _build_cat_protos()

        all_vecs = self.faiss_index.reconstruct_n(0, self.faiss_index.ntotal)
        kept_vecs = all_vecs[keep_rows] if keep_rows else all_vecs[:0]
        kept_meta = [self.metadata[i] for i in keep_rows]

        new_meta: List[Dict] = []
        new_vecs = np.zeros((0, kept_vecs.shape[1]), dtype=np.float32)
        skipped: List[Tuple[str, str]] = []
        bad: Dict[str, List[float]] = {}
        if todo:
            _cb(progress_cb, 0, len(todo), f"Embedding {len(todo)} new/changed images…")
            load_clip()
            new_meta, nv, skipped, bad = self._embed_files(
                todo, str(root_res), progress_cb, label="Embedded")
            if len(nv):
                if nv.shape[1] != kept_vecs.shape[1]:
                    raise ValueError("Embedding size changed (different model?). "
                                     "Rebuild the index instead of updating it.")
                new_vecs = nv

        final_meta = kept_meta + new_meta
        if not final_meta:
            raise ValueError("The update would leave the index empty.")
        self._install(final_meta, np.vstack([kept_vecs, new_vecs]))

        embedded_norm = {_norm_path(m["path"]) for m in new_meta}
        stats["added"] = sum(1 for p in new_paths if _norm_path(str(p)) in embedded_norm)
        stats["changed"] = sum(1 for p in changed if _norm_path(str(p)) in embedded_norm)
        stats["skipped"] = len(skipped)
        stats["modified"] = True

        self.known_bad = {
            k: sig for k, sig in self.known_bad.items()
            if not _norm_path(k).startswith(prefix_norm)
            or (_norm_path(k) in on_disk and _norm_path(k) not in embedded_norm)
        }
        self.known_bad.update(bad)
        self.skipped = skipped
        self.dataset_root = self.dataset_root or str(root_res)
        _cb(progress_cb, len(todo), max(1, len(todo)),
            f"✓ Index updated — {stats['added']} added, {stats['changed']} re-embedded, "
            f"{stats['removed']} removed"
            + (f", {stats['skipped']} skipped." if stats["skipped"] else "."))
        return stats

    def search(self, query_img: Image.Image, top_k: int = DEFAULT_TOP_K,
               fallback_root: Optional[str] = None) -> List[Dict]:
        if not self.is_ready:
            raise RuntimeError("Index not built or loaded.")
        if self.cat_protos is None:
            self.cat_protos = _build_cat_protos()

        pre = preprocess_for_clip(query_img)
        q_emb = _img_emb([pre], batch=1)[0]

        q_cat, q_conf = classify_emb(q_emb, self.cat_protos)
        use_cat = q_conf >= CAT_CONF_THRESH

        pool_k = min(len(self.metadata), max(top_k * 6, 600))
        scores, idxs = self.faiss_index.search(q_emb.reshape(1, -1), pool_k)
        scores, idxs = scores[0], idxs[0]

        matching: List[Dict] = []
        others: List[Dict] = []

        for s, i in zip(scores, idxs):
            if i < 0 or i >= len(self.metadata):
                continue
            rec = dict(self.metadata[i])
            rec["path"] = self.resolve_record_path(rec, fallback_root=fallback_root)
            rec["score"] = float(s)
            rec["query_category"] = q_cat
            rec["query_cat_conf"] = q_conf

            if use_cat and rec["category"] == q_cat:
                matching.append(rec)
            else:
                others.append(rec)

        if use_cat:
            n_match = min(len(matching), top_k)
            n_others = min(len(others), max(int(top_k * CROSS_CAT_FRAC), 3))
        else:
            n_match = 0
            n_others = min(len(others), top_k)

        matching.sort(key=lambda r: r["score"], reverse=True)
        others.sort(key=lambda r: r["score"], reverse=True)
        return (matching[:n_match] + others[:n_others])[:top_k]

    def save(self, save_dir: str):
        d = Path(save_dir)
        d.mkdir(parents=True, exist_ok=True)
        names = (INDEX_FNAME, CATEMB_FNAME, META_FNAME, MANIFEST_FNAME)
        tmp = {n: d / (n + ".tmp") for n in names}

        _faiss_write(self.faiss_index, tmp[INDEX_FNAME])
        tmp[META_FNAME].write_text(
            json.dumps(self.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.cat_protos is not None:
            with open(tmp[CATEMB_FNAME], "wb") as f:
                np.save(f, self.cat_protos)
        manifest = {
            "version":      INDEX_VERSION,
            "model":        CLIP_MODEL_ID,
            "dim":          int(getattr(self.faiss_index, "d", 0) or 0),
            "count":        len(self.metadata),
            "created":      time.strftime("%Y-%m-%dT%H:%M:%S"),
            "platform":     sys.platform,
            "dataset_root": self.dataset_root,
            "known_bad":    self.known_bad,
            "preprocess":   {"decode_min_side": DECODE_MIN_SIDE,
                             "pad_to_square":   PAD_TO_SQUARE,
                             "orientation_alpha_fix": True},
        }
        tmp[MANIFEST_FNAME].write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        for n in names:
            if tmp[n].exists():
                os.replace(tmp[n], d / n)

    def load(self, load_dir: str):
        d = Path(load_dir)
        idx_p = d / INDEX_FNAME
        meta_p = d / META_FNAME

        if not idx_p.exists():
            raise FileNotFoundError(f"Index file not found: {idx_p}")
        if not meta_p.exists():
            raise FileNotFoundError(f"Metadata not found: {meta_p}")

        index = _faiss_read(idx_p)
        metadata = json.loads(meta_p.read_text(encoding="utf-8"))
        if index.ntotal != len(metadata):
            raise RuntimeError(
                f"The saved files do not match: {index.ntotal} vectors but "
                f"{len(metadata)} metadata records. Rebuild the index.")

        warnings: List[str] = []
        root = None
        known_bad: Dict[str, List[float]] = {}
        man_p = d / MANIFEST_FNAME
        if man_p.exists():
            mf = json.loads(man_p.read_text(encoding="utf-8"))
            if mf.get("model") and mf["model"] != CLIP_MODEL_ID:
                raise RuntimeError(
                    f"This index was built with {mf['model']} but the app uses "
                    f"{CLIP_MODEL_ID}. Set JEWELLERY_MODEL to match, or rebuild.")
            pre = mf.get("preprocess", {})
            if bool(pre.get("pad_to_square", False)) != PAD_TO_SQUARE:
                warnings.append("Index and app disagree about JEWELLERY_PAD_SQUARE — "
                                "rebuild for consistent results.")
            root = mf.get("dataset_root")
            known_bad = mf.get("known_bad", {})
            if root and not os.path.isdir(root):
                warnings.append(
                    "Original dataset folder does not exist on this machine. "
                    "Choose the local dataset folder so thumbnails can resolve.")
        else:
            warnings.append("Index was built by v1 (no manifest). Rebuild once for "
                            "identical preprocessing and cross-platform portability.")

        cat_p = d / CATEMB_FNAME
        if cat_p.exists():
            protos = np.load(str(cat_p))
        else:
            load_clip()
            protos = _build_cat_protos()
        dim = getattr(index, "d", None)
        if dim is not None and protos.shape[1] != dim:
            raise RuntimeError("Category prototypes and index have different sizes "
                               "(different model?). Rebuild the index.")

        self.faiss_index, self.metadata, self.cat_protos = index, metadata, protos
        self.dataset_root, self.warnings = root, warnings
        self.known_bad = known_bad

    @property
    def is_ready(self) -> bool:
        return self.faiss_index is not None and bool(self.metadata)

    @property
    def category_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = defaultdict(int)
        for m in self.metadata:
            counts[m["category"]] += 1
        return dict(counts)


# ═══════════════════════════════════════════════════════════════════════════════
#  6 ·  UI UTILITIES & CROSS-PLATFORM FONTS
# ═══════════════════════════════════════════════════════════════════════════════

def _cb(fn, done: int, total: int, msg: str):
    if fn:
        fn(done, total, msg)


if sys.platform == "darwin":
    _UI_FONT, _MONO_FONT = "Helvetica Neue", "Menlo"
elif sys.platform == "win32":
    _UI_FONT, _MONO_FONT = "Segoe UI", "Consolas"
else:
    _UI_FONT, _MONO_FONT = "DejaVu Sans", "DejaVu Sans Mono"

PALETTE = {
    "bg":       "#1a1a2e",
    "surface":  "#16213e",
    "surface2": "#0f3460",
    "accent":   "#e94560",
    "accent2":  "#d4a843",
    "text":     "#eaeaea",
    "text_dim": "#8a8fa8",
    "border":   "#2a2a4a",
    "score_hi": "#38ef7d",
    "score_lo": "#f7971e",
}

FONT_HEAD  = (_UI_FONT, 15, "bold")
FONT_SUB   = (_UI_FONT, 9,  "bold")
FONT_LABEL = (_UI_FONT, 10)
FONT_SMALL = (_UI_FONT, 8)
FONT_MONO  = (_MONO_FONT, 8)
FONT_BTN   = (_UI_FONT, 10, "bold")


def _add_tooltip(widget: tk.Widget, text: str):
    tip = None

    def show(_e):
        nonlocal tip
        if tip is not None:
            return
        tip = tk.Toplevel(widget)
        tip.wm_overrideredirect(True)
        tip.wm_geometry(f"+{widget.winfo_rootx() + 12}+{widget.winfo_rooty() + 12}")
        tk.Label(
            tip, text=text,
            bg="#ffffcc", fg="#111111",
            font=(_UI_FONT, 8),
            relief="solid", bd=1,
            wraplength=440, justify=tk.LEFT,
            padx=5, pady=3,
        ).pack()

    def hide(_e):
        nonlocal tip
        if tip is not None:
            tip.destroy()
            tip = None

    widget.bind("<Enter>", show, add="+")
    widget.bind("<Leave>", hide, add="+")


def _apply_dark_theme(root: tk.Tk):
    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure("TFrame", background=PALETTE["bg"])
    style.configure("Surface.TFrame", background=PALETTE["surface"])
    style.configure("TLabel", background=PALETTE["bg"], foreground=PALETTE["text"], font=FONT_LABEL)
    style.configure("Dim.TLabel", background=PALETTE["bg"], foreground=PALETTE["text_dim"], font=FONT_SMALL)
    style.configure("Surface.TLabel", background=PALETTE["surface"], foreground=PALETTE["text"], font=FONT_LABEL)
    style.configure("Head.TLabel", background=PALETTE["bg"], foreground=PALETTE["accent2"], font=FONT_HEAD)
    style.configure("TScrollbar",
                    troughcolor=PALETTE["surface"],
                    background=PALETTE["surface2"],
                    arrowcolor=PALETTE["text_dim"])
    style.configure("TEntry",
                    fieldbackground=PALETTE["surface2"],
                    foreground=PALETTE["text"],
                    insertcolor=PALETTE["text"],
                    bordercolor=PALETTE["border"])

    # Dark-themed Radiobutton (fixes bright grey boxes on Windows/Linux)
    style.configure("TRadiobutton",
                    background=PALETTE["surface"],
                    foreground=PALETTE["text"],
                    indicatorcolor=PALETTE["surface2"],
                    font=FONT_SMALL)
    style.map("TRadiobutton",
              background=[("active", PALETTE["surface"])],
              foreground=[("active", PALETTE["accent2"])],
              indicatorcolor=[("selected", PALETTE["accent"])])

    style.configure("Accent.TButton",
                    background=PALETTE["accent"], foreground="#ffffff",
                    font=FONT_BTN, padding=(10, 6), relief="flat", borderwidth=0)
    style.map("Accent.TButton",
              background=[("active", "#c73652"), ("disabled", "#444444")])

    style.configure("Gold.TButton",
                    background=PALETTE["accent2"], foreground="#1a1a2e",
                    font=FONT_BTN, padding=(10, 6), relief="flat", borderwidth=0)
    style.map("Gold.TButton",
              background=[("active", "#b8932f"), ("disabled", "#555555")])

    style.configure("Ghost.TButton",
                    background=PALETTE["surface2"], foreground=PALETTE["text"],
                    font=FONT_BTN, padding=(8, 5), relief="flat", borderwidth=0)
    style.map("Ghost.TButton",
              background=[("active", "#1a3a6e"), ("disabled", "#333333")])

    # Consistent dark sidebar category button across macOS, Windows, and Linux
    style.configure("Sidebar.TButton",
                    background=PALETTE["surface"], foreground=PALETTE["text"],
                    font=FONT_SMALL, padding=(6, 4), relief="flat", borderwidth=0, anchor="w")
    style.map("Sidebar.TButton",
              background=[("active", PALETTE["surface2"])],
              foreground=[("active", PALETTE["accent2"])])

    style.configure("TSeparator", background=PALETTE["border"])
    style.configure("TProgressbar",
                    troughcolor=PALETTE["surface"],
                    background=PALETTE["accent"],
                    lightcolor=PALETTE["accent"],
                    darkcolor=PALETTE["accent"],
                    borderwidth=0)


# ═══════════════════════════════════════════════════════════════════════════════
#  7 ·  SMOOTH SCROLLER, RESULT CARD & GALLERY
# ═══════════════════════════════════════════════════════════════════════════════

class SmoothScroller:
    APPROACH = 0.18
    FRAME_MS = 14
    STOP_GAP = 0.00025

    def __init__(self, canvas: tk.Canvas):
        self._canvas = canvas
        self._target: Optional[float] = None
        self._job: Optional[str] = None
        canvas._smoother = self  # type: ignore[attr-defined]

    def push(self, normalised_delta: float):
        try:
            top, bottom = self._canvas.yview()
        except tk.TclError:
            return
        view_h = max(bottom - top, 0.01)
        step = normalised_delta * 0.055
        current_target = self._target if self._target is not None else top
        self._target = max(0.0, min(1.0 - view_h, current_target + step))
        if self._job is None:
            self._tick()

    def _tick(self):
        try:
            top, _ = self._canvas.yview()
        except tk.TclError:
            self._job = self._target = None
            return
        if self._target is None:
            self._job = None
            return
        gap = self._target - top
        if abs(gap) < self.STOP_GAP:
            self._canvas.yview_moveto(self._target)
            self._job = self._target = None
            return
        self._canvas.yview_moveto(top + gap * self.APPROACH)
        self._job = self._canvas.after(self.FRAME_MS, self._tick)


_THUMB_CACHE: "OrderedDict[tuple, Image.Image]" = OrderedDict()


def _thumb_for(path: str) -> Image.Image:
    """148x148 EXIF-corrected thumbnail, cached in memory."""
    try:
        key = (path, os.stat(path).st_mtime_ns)
    except OSError:
        return Image.new("RGB", THUMB_SIZE, (60, 30, 50))
    hit = _THUMB_CACHE.get(key)
    if hit is not None:
        _THUMB_CACHE.move_to_end(key)
        return hit
    try:
        with Image.open(path) as img:
            if img.format == "JPEG":
                img.draft("RGB", (THUMB_SIZE[0] * 2, THUMB_SIZE[1] * 2))
            img = ImageOps.exif_transpose(img)
            img.thumbnail(THUMB_SIZE, LANCZOS)
            img = _flatten_to_rgb(img)
        tile = Image.new("RGB", THUMB_SIZE, (26, 26, 46))
        tile.paste(img, ((THUMB_SIZE[0] - img.width) // 2,
                         (THUMB_SIZE[1] - img.height) // 2))
    except Exception:
        tile = Image.new("RGB", THUMB_SIZE, (60, 30, 50))
    _THUMB_CACHE[key] = tile
    while len(_THUMB_CACHE) > THUMB_CACHE_MAX:
        _THUMB_CACHE.popitem(last=False)
    return tile


class ResultCard(tk.Frame):
    def __init__(self, parent, result: Dict, rank: int, **kwargs):
        super().__init__(parent, bg=PALETTE["surface"], relief="flat", bd=0, **kwargs)
        self._path = result["path"]
        score = result["score"]
        cat = result["category"]

        self._photo = ImageTk.PhotoImage(_thumb_for(self._path))
        thumb_label = tk.Label(self, image=self._photo, bg=PALETTE["surface"], cursor="hand2")
        thumb_label.pack(fill="x")

        tk.Label(self, text=f" #{rank} ", bg=PALETTE["accent"], fg="#ffffff",
                 font=FONT_SMALL).place(relx=0.0, rely=0.0, x=0, y=0)
        tk.Label(self, text=f" {cat} ", bg=PALETTE["accent2"], fg=PALETTE["bg"],
                 font=FONT_SMALL).place(relx=1.0, rely=0.0, x=0, y=0, anchor="ne")

        score_colour = PALETTE["score_hi"] if score > 0.7 else PALETTE["score_lo"]
        tk.Label(self, text=f"▸ {score:.4f}", bg=PALETTE["surface"],
                 fg=score_colour, font=FONT_SMALL).pack(fill="x", padx=4, pady=(2, 0))

        fname = result["filename"]
        if len(fname) > 26:
            fname = fname[:13] + "…" + fname[-10:]
        tk.Label(self, text=fname, bg=PALETTE["surface"], fg=PALETTE["text"],
                 font=FONT_SMALL, anchor="w").pack(fill="x", padx=4)

        folder = result.get("parent", "")
        if len(folder) > 26:
            folder = folder[:22] + "…"
        tk.Label(self, text=folder, bg=PALETTE["surface"], fg=PALETTE["text_dim"],
                 font=FONT_SMALL, anchor="w").pack(fill="x", padx=4, pady=(0, 4))

        for w in (thumb_label, self):
            w.bind("<Button-1>", self._copy_path)
            w.bind("<Double-Button-1>", self._open_file)

        _add_tooltip(self, f"Click: copy path  |  Double-click: open file\n{self._path}")

    def _copy_path(self, _e=None):
        self.clipboard_clear()
        self.clipboard_append(self._path)

    def _open_file(self, _e=None):
        if not os.path.exists(self._path):
            messagebox.showwarning("File Not Found",
                                   f"Image file could not be found:\n{self._path}")
            return
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", self._path])
            elif sys.platform == "win32":
                os.startfile(self._path)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", self._path])
        except Exception as ex:
            messagebox.showerror("Open Failed", f"Could not open file:\n{ex}")


class GalleryPane(tk.Frame):
    COLS = 4

    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=PALETTE["bg"], **kwargs)
        self._results: List[Dict] = []
        self._anchor_widgets: Dict[str, tk.Widget] = {}

        sidebar = tk.Frame(self, bg=PALETTE["surface"], width=148)
        sidebar.pack(side="left", fill="y", padx=(0, 2))
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="Categories", bg=PALETTE["surface"],
                 fg=PALETTE["accent2"], font=FONT_SUB, pady=6).pack(fill="x")

        self._cat_frame = tk.Frame(sidebar, bg=PALETTE["surface"])
        self._cat_frame.pack(fill="both", expand=True)

        right = tk.Frame(self, bg=PALETTE["bg"])
        right.pack(side="left", fill="both", expand=True)

        vbar = ttk.Scrollbar(right, orient="vertical")
        vbar.pack(side="right", fill="y")

        self._canvas = tk.Canvas(right, bg=PALETTE["bg"],
                                 yscrollcommand=vbar.set, highlightthickness=0)
        self._canvas.pack(fill="both", expand=True)
        vbar.configure(command=self._canvas.yview)

        self._grid = tk.Frame(self._canvas, bg=PALETTE["bg"])
        self._win = self._canvas.create_window((0, 0), window=self._grid, anchor="nw")

        self._grid.bind("<Configure>",
                        lambda _e: self._canvas.configure(scrollregion=self._canvas.bbox("all")))
        self._canvas.bind("<Configure>", self._on_canvas_resize)
        self._smoother = SmoothScroller(self._canvas)

    def display(self, results: List[Dict]):
        self._results = results
        self._clear()
        if not results:
            tk.Label(self._grid, text="No results found.", bg=PALETTE["bg"],
                     fg=PALETTE["text_dim"], font=FONT_LABEL).grid(row=0, column=0, padx=20, pady=40)
            return

        q_cat = results[0].get("query_category", "?")
        q_conf = results[0].get("query_cat_conf", 0.0)
        top_s = results[0].get("score", 0.0)
        conf_colour = PALETTE["score_hi"] if q_conf >= 0.5 else PALETTE["accent2"]

        sumbar = tk.Frame(self._grid, bg=PALETTE["surface"])
        sumbar.grid(row=0, column=0, columnspan=self.COLS, sticky="ew", padx=4, pady=(6, 2))

        tk.Label(sumbar, text=f"  🔍  {len(results)} results", bg=PALETTE["surface"],
                 fg=PALETTE["text"], font=FONT_SUB, pady=5).pack(side="left")
        tk.Label(sumbar, text=f"Detected category:  {q_cat}", bg=PALETTE["surface"],
                 fg=conf_colour, font=FONT_SMALL).pack(side="left", padx=12)
        tk.Label(sumbar, text=f"Confidence: {q_conf:.0%}", bg=PALETTE["surface"],
                 fg=conf_colour, font=FONT_SMALL).pack(side="left")
        tk.Label(sumbar, text=f"Best score: {top_s:.4f}  ", bg=PALETTE["surface"],
                 fg=PALETTE["text_dim"], font=FONT_SMALL).pack(side="right")

        groups: Dict[str, List[Dict]] = {}
        cat_order: List[str] = []
        for r in results:
            c = r["category"]
            if c not in groups:
                groups[c] = []
                cat_order.append(c)
            groups[c].append(r)

        for c in cat_order:
            btn = ttk.Button(
                self._cat_frame,
                text=f"  {c}  ({len(groups[c])})",
                style="Sidebar.TButton",
                command=lambda cat=c: self._jump_to(cat),
            )
            btn.pack(fill="x", padx=2, pady=1)

        row, rank = 1, 1
        for cat in cat_order:
            hdr = tk.Frame(self._grid, bg=PALETTE["surface2"])
            hdr.grid(row=row, column=0, columnspan=self.COLS, sticky="ew", padx=4, pady=(14, 2))
            self._anchor_widgets[cat] = hdr

            tk.Label(hdr, text=f"  {cat.upper()}", bg=PALETTE["surface2"],
                     fg=PALETTE["accent2"], font=FONT_SUB, pady=4).pack(side="left")
            tk.Label(hdr, text=f"{len(groups[cat])} result(s)  ", bg=PALETTE["surface2"],
                     fg=PALETTE["text_dim"], font=FONT_SMALL).pack(side="right")
            row += 1

            col = 0
            for res in groups[cat]:
                card = ResultCard(self._grid, res, rank)
                card.grid(row=row, column=col, padx=4, pady=4, sticky="n")
                col += 1
                rank += 1
                if col == self.COLS:
                    col = 0
                    row += 1
            if col:
                row += 1

        for c in range(self.COLS):
            self._grid.columnconfigure(c, weight=1)

    def clear(self):
        self._clear()

    def _clear(self):
        for w in self._grid.winfo_children():
            w.destroy()
        for w in self._cat_frame.winfo_children():
            w.destroy()
        self._anchor_widgets.clear()
        self._canvas.yview_moveto(0)

    def _jump_to(self, cat: str):
        hdr = self._anchor_widgets.get(cat)
        if not hdr:
            return
        self._grid.update_idletasks()
        bbox = self._canvas.bbox("all")
        if not bbox:
            return
        total_h = bbox[3] - bbox[1]
        if total_h > 0:
            self._canvas.yview_moveto(hdr.winfo_y() / total_h)

    def _on_canvas_resize(self, e):
        self._canvas.itemconfig(self._win, width=e.width)


# ═══════════════════════════════════════════════════════════════════════════════
#  8 ·  MAIN APPLICATION WINDOW
# ═══════════════════════════════════════════════════════════════════════════════

class JewelleryApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("💎 Jewellery Visual Search")
        self.geometry("1360x820")
        self.minsize(900, 600)
        self.configure(bg=PALETTE["bg"])

        _apply_dark_theme(self)

        self._index = JewelleryIndex()
        self._dataset_dir: Optional[str] = None
        self._save_dir = DEFAULT_SAVEDIR
        self._query_img: Optional[Image.Image] = None
        self._query_path: Optional[str] = None
        self._busy = False
        self._top_k_var = tk.IntVar(value=DEFAULT_TOP_K)
        self._preload_state = "idle"
        self._op_title = "Building Index"

        self._build_ui()

        self._log("💎 Jewellery Visual Search started (universal v3)", "success")
        self._log("─────────────────────────────", "dim")
        self._log("Quick Start Guide:", "info")
        self._log("  1 · Choose dataset folder", "info")
        self._log("  2 · Build Index (first time)", "info")
        self._log("       OR Load Index (if built before)", "info")
        self._log("       Update Index = only new/changed files", "info")
        self._log("  3 · Choose a query image", "info")
        self._log("  4 · Click Search Similar", "info")
        self._log("─────────────────────────────", "dim")

        self.after(100, self._prewarm_clip)

    def _build_ui(self):
        hdr = tk.Frame(self, bg=PALETTE["surface2"], height=52)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)

        tk.Label(hdr, text="💎  Jewellery Visual Search", bg=PALETTE["surface2"],
                 fg=PALETTE["accent2"], font=(_UI_FONT, 16, "bold"),
                 padx=16).pack(side="left", fill="y")

        short_model = CLIP_MODEL_ID.split("/")[-1]
        self._hw_lbl = tk.Label(
            hdr,
            text=f"{short_model} · FAISS · Detecting hardware…",
            bg=PALETTE["surface2"], fg=PALETTE["text_dim"], font=FONT_SMALL)
        self._hw_lbl.pack(side="right", padx=16)

        self._progress = ttk.Progressbar(self, orient="horizontal", mode="determinate")
        self._progress.pack(fill="x", side="top")
        self._progress.pack_forget()

        body = tk.Frame(self, bg=PALETTE["bg"])
        body.pack(fill="both", expand=True)

        _left_outer = tk.Frame(body, bg=PALETTE["surface"], width=278)
        _left_outer.pack(side="left", fill="y", padx=(0, 2))
        _left_outer.pack_propagate(False)

        _left_vbar = ttk.Scrollbar(_left_outer, orient="vertical")
        _left_vbar.pack(side="right", fill="y")

        self._left_canvas = tk.Canvas(
            _left_outer, bg=PALETTE["surface"],
            yscrollcommand=_left_vbar.set, highlightthickness=0)
        self._left_canvas.pack(side="left", fill="both", expand=True)
        _left_vbar.configure(command=self._left_canvas.yview)

        self._left = tk.Frame(self._left_canvas, bg=PALETTE["surface"])
        _left_win = self._left_canvas.create_window((0, 0), window=self._left, anchor="nw")

        self._left.bind("<Configure>",
                        lambda _e: self._left_canvas.configure(
                            scrollregion=self._left_canvas.bbox("all")))
        self._left_canvas.bind("<Configure>",
                               lambda e: self._left_canvas.itemconfig(_left_win, width=e.width))
        self._left_smoother = SmoothScroller(self._left_canvas)

        self._gallery = GalleryPane(body)
        self._gallery.pack(side="left", fill="both", expand=True)

        self._build_left_panel()
        self._setup_scroll_routing()

    def _setup_scroll_routing(self):
        def _normalise(e) -> float:
            if sys.platform == "darwin":
                return -float(e.delta)
            return -float(e.delta) / 120.0

        def _find_smoother(widget) -> Optional[SmoothScroller]:
            # Let Text widgets (e.g. Activity Log) scroll natively
            if isinstance(widget, tk.Text):
                return None
            w = widget
            while w is not None:
                smoother = getattr(w, "_smoother", None)
                if isinstance(smoother, SmoothScroller):
                    return smoother
                try:
                    w = w.master
                except Exception:
                    break
            return None

        def on_wheel(e):
            delta = _normalise(e)
            if delta == 0.0:
                return
            s = _find_smoother(e.widget)
            if s:
                s.push(delta)

        def on_btn4(e):
            s = _find_smoother(e.widget)
            if s:
                s.push(-1.0)

        def on_btn5(e):
            s = _find_smoother(e.widget)
            if s:
                s.push(1.0)

        self.bind_all("<MouseWheel>", on_wheel)
        self.bind_all("<Button-4>", on_btn4)
        self.bind_all("<Button-5>", on_btn5)

    def _build_left_panel(self):
        p = self._left
        self._badges: Dict[str, tk.Label] = {}

        def section(key: str, title: str):
            row = tk.Frame(p, bg=PALETTE["surface"])
            row.pack(fill="x", padx=(10, 8), pady=(10, 2))
            tk.Label(row, text=title, bg=PALETTE["surface"],
                     fg=PALETTE["accent2"], font=FONT_SUB).pack(side="left")
            badge = tk.Label(row, text="○", bg=PALETTE["surface"],
                             fg=PALETTE["text_dim"], font=(_UI_FONT, 10))
            badge.pack(side="right")
            self._badges[key] = badge
            tk.Frame(p, bg=PALETTE["border"], height=1).pack(fill="x", padx=6, pady=(0, 3))

        # Status banner
        self._banner_frame = tk.Frame(p, bg=PALETTE["surface2"], pady=8, padx=8)
        self._banner_frame.pack(fill="x", padx=0, pady=(0, 6))

        self._banner_icon = tk.Label(
            self._banner_frame, text="⚡", bg=PALETTE["surface2"],
            fg=PALETTE["accent2"], font=(_UI_FONT, 15))
        self._banner_icon.pack(side="left", padx=(4, 6))

        banner_right = tk.Frame(self._banner_frame, bg=PALETTE["surface2"])
        banner_right.pack(side="left", fill="x", expand=True)

        self._banner_title = tk.Label(
            banner_right, text="Ready", bg=PALETTE["surface2"],
            fg=PALETTE["text"], font=(_UI_FONT, 10, "bold"), anchor="w")
        self._banner_title.pack(fill="x")

        self._banner_sub = tk.Label(
            banner_right, text="Choose a folder to get started",
            bg=PALETTE["surface2"], fg=PALETTE["text_dim"],
            font=FONT_SMALL, anchor="w", wraplength=175)
        self._banner_sub.pack(fill="x")

        # 1 · Dataset Folder
        section("folder", "1 · Dataset Folder")
        self._folder_lbl = tk.Label(
            p, text="No folder chosen", bg=PALETTE["surface"], fg=PALETTE["text_dim"],
            font=FONT_SMALL, wraplength=225, justify="left", anchor="w")
        self._folder_lbl.pack(fill="x", padx=10, pady=(0, 2))

        self._folder_count_lbl = tk.Label(
            p, text="", bg=PALETTE["surface"], fg=PALETTE["text_dim"],
            font=FONT_SMALL, wraplength=225, justify="left", anchor="w")
        self._folder_count_lbl.pack(fill="x", padx=10, pady=(0, 3))

        ttk.Button(p, text="📁  Choose Folder", style="Ghost.TButton",
                   command=self._choose_folder).pack(fill="x", padx=10, pady=2)

        # 2 · Index Storage
        section("savedir", "2 · Index Storage")
        self._savedir_lbl = tk.Label(
            p, text=self._save_dir, bg=PALETTE["surface"], fg=PALETTE["text_dim"],
            font=FONT_SMALL, wraplength=225, justify="left", anchor="w")
        self._savedir_lbl.pack(fill="x", padx=10, pady=(0, 3))

        ttk.Button(p, text="🗂  Change Save Dir", style="Ghost.TButton",
                   command=self._change_savedir).pack(fill="x", padx=10, pady=2)

        # 3 · Index Actions
        section("index", "3 · Index")
        self._build_btn = ttk.Button(
            p, text="⚙  Build Index", style="Accent.TButton", command=self._build_index)
        self._build_btn.pack(fill="x", padx=10, pady=2)
        _add_tooltip(self._build_btn,
                     "Scan the dataset folder, extract CLIP embeddings for every image,\n"
                     "build the FAISS index, and save to disk.\n"
                     "⚠ First run downloads the CLIP model (~1.7 GB).")

        self._load_btn = ttk.Button(
            p, text="📂  Load Index", style="Ghost.TButton", command=self._load_index)
        self._load_btn.pack(fill="x", padx=10, pady=2)
        _add_tooltip(self._load_btn, "Load a previously saved index from the storage directory.")

        self._update_btn = ttk.Button(
            p, text="↻  Update Index", style="Ghost.TButton", command=self._update_index)
        self._update_btn.pack(fill="x", padx=10, pady=2)
        _add_tooltip(self._update_btn,
                     "Embed only NEW or CHANGED images and drop deleted ones.\n"
                     "Load an index first.")

        self._pct_lbl = tk.Label(
            p, text="", bg=PALETTE["surface"], fg=PALETTE["accent2"],
            font=(_UI_FONT, 8, "bold"), anchor="center")
        self._pct_lbl.pack(fill="x", padx=10)

        self._idx_info_lbl = tk.Label(
            p, text="", bg=PALETTE["bg"], fg=PALETTE["text"], font=FONT_SMALL,
            wraplength=225, justify="left", anchor="nw", relief="flat", padx=6, pady=4)
        self._idx_info_lbl.pack(fill="x", padx=8, pady=(2, 4))

        # 4 · Query Image
        section("query", "4 · Query Image")
        ttk.Button(p, text="🖼  Choose Query Image", style="Gold.TButton",
                   command=self._choose_query).pack(fill="x", padx=10, pady=2)

        prev_frame = tk.Frame(p, bg=PALETTE["bg"], width=240, height=190)
        prev_frame.pack(padx=10, pady=5)
        prev_frame.pack_propagate(False)

        self._preview_canvas = tk.Canvas(
            prev_frame, bg=PALETTE["bg"],
            highlightthickness=1, highlightbackground=PALETTE["border"],
            width=240, height=190)
        self._preview_canvas.pack(fill="both", expand=True)
        self._preview_canvas.create_text(
            120, 95, text="Query preview\nwill appear here",
            fill=PALETTE["text_dim"], font=FONT_SMALL, justify="center", tags="placeholder")

        self._query_info = tk.Label(
            p, text="", bg=PALETTE["surface"], fg=PALETTE["text_dim"],
            font=FONT_SMALL, wraplength=225, justify="left", anchor="w")
        self._query_info.pack(fill="x", padx=10, pady=(0, 2))

        # 5 · Search Controls
        section("search", "5 · Search")
        tk.Label(p, text="Max results", bg=PALETTE["surface"],
                 fg=PALETTE["text_dim"], font=FONT_SMALL).pack(anchor="w", padx=10)

        topk_frame = tk.Frame(p, bg=PALETTE["surface"])
        topk_frame.pack(fill="x", padx=10, pady=(0, 3))
        for v in (20, 60, 100):
            ttk.Radiobutton(topk_frame, text=str(v),
                            variable=self._top_k_var, value=v).pack(side="left", padx=(0, 8))

        self._search_btn = ttk.Button(
            p, text="🔍  Search Similar", style="Accent.TButton", command=self._do_search)
        self._search_btn.pack(fill="x", padx=10, pady=(3, 2))
        _add_tooltip(self._search_btn,
                     "Find the most visually similar jewellery items.\nResults are grouped by category.")

        ttk.Button(p, text="✕  Clear Results", style="Ghost.TButton",
                   command=self._clear_results).pack(fill="x", padx=10, pady=(0, 4))

        # 6 · Activity Log
        tk.Label(p, text="📋  Activity Log", bg=PALETTE["surface"],
                 fg=PALETTE["accent2"], font=FONT_SUB).pack(fill="x", padx=10, pady=(8, 2))
        tk.Frame(p, bg=PALETTE["border"], height=1).pack(fill="x", padx=6, pady=(0, 3))

        log_frame = tk.Frame(p, bg="#0d1117", relief="flat", height=160)
        log_frame.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        log_scroll = ttk.Scrollbar(log_frame, orient="vertical")
        log_scroll.pack(side="right", fill="y")

        self._log_text = tk.Text(
            log_frame, bg="#0d1117", fg=PALETTE["text"], font=FONT_MONO,
            wrap="word", state="disabled", relief="flat", bd=0,
            padx=4, pady=4, height=10, yscrollcommand=log_scroll.set, cursor="arrow")
        self._log_text.pack(fill="both", expand=True)
        log_scroll.configure(command=self._log_text.yview)

        self._log_text.tag_configure("time",     foreground="#555e70")
        self._log_text.tag_configure("info",     foreground=PALETTE["text"])
        self._log_text.tag_configure("success",  foreground=PALETTE["score_hi"])
        self._log_text.tag_configure("error",    foreground=PALETTE["accent"])
        self._log_text.tag_configure("progress", foreground=PALETTE["accent2"])
        self._log_text.tag_configure("search",   foreground="#7ec8e3")
        self._log_text.tag_configure("dim",      foreground=PALETTE["text_dim"])

    # ── Log & Banner Helpers ────────────────────────────────────────────

    def _log(self, msg: str, level: str = "info"):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        icon = {"info": "ℹ", "success": "✓", "error": "✗",
                "progress": "…", "search": "🔍"}.get(level, "·")
        self._log_text.configure(state="normal")
        self._log_text.insert("end", f"{ts} ", "time")
        self._log_text.insert("end", f"{icon} ", level)
        self._log_text.insert("end", f"{msg}\n", level)
        self._log_text.configure(state="disabled")
        self._log_text.see("end")

    def _badge_ok(self, key: str):
        if key in self._badges:
            self._badges[key].configure(text="●", fg=PALETTE["score_hi"])

    def _badge_err(self, key: str):
        if key in self._badges:
            self._badges[key].configure(text="●", fg=PALETTE["accent"])

    def _badge_busy(self, key: str):
        if key in self._badges:
            self._badges[key].configure(text="⋯", fg=PALETTE["accent2"])

    def _badge_reset(self, key: str):
        if key in self._badges:
            self._badges[key].configure(text="○", fg=PALETTE["text_dim"])

    def _set_banner(self, title: str, sub: str = "", kind: str = "info"):
        cfg = {
            "info":     ("⚡", PALETTE["surface2"], PALETTE["accent2"], PALETTE["text"],     PALETTE["text_dim"]),
            "success":  ("✅", "#0a2e18",           PALETTE["score_hi"], PALETTE["score_hi"], "#6bcf96"),
            "error":    ("❌", "#2e0a0a",           PALETTE["accent"],   PALETTE["accent"],   "#ee8888"),
            "progress": ("⏳", "#1e1600",           PALETTE["accent2"],  PALETTE["text"],     PALETTE["accent2"]),
            "search":   ("🔍", "#001525",           "#7ec8e3",           PALETTE["text"],     "#7ec8e3"),
        }
        icon, bg, icon_fg, title_fg, sub_fg = cfg.get(kind, cfg["info"])
        self._banner_frame.configure(bg=bg)
        self._banner_icon.configure(text=icon, bg=bg, fg=icon_fg)
        self._banner_title.configure(text=title, bg=bg, fg=title_fg)
        self._banner_sub.configure(text=sub, bg=bg, fg=sub_fg)

    # ── Actions ─────────────────────────────────────────────────────────

    def _choose_folder(self):
        d = filedialog.askdirectory(title="Select jewellery image folder")
        if not d:
            return
        self._dataset_dir = d
        short = d if len(d) < 34 else "…" + d[-32:]
        self._folder_lbl.configure(text=short, fg=PALETTE["text"])
        self._badge_busy("folder")
        self._log("Scanning folder…", "progress")
        self.update_idletasks()

        count, folders = 0, 0
        try:
            found = scan_images(d)
            count = len(found)
            folders = len({f.parent for f in found})
        except Exception:
            pass

        if count:
            self._folder_count_lbl.configure(
                text=f"📁 {count:,} images in {folders} folder(s)", fg=PALETTE["score_hi"])
            self._badge_ok("folder")
            self._log(f"Folder set — {count:,} images in {folders} subfolder(s)", "success")
            self._set_banner("✓ Folder ready",
                             f"{count:,} images · {folders} subfolder(s)\nClick Build Index to index them",
                             "success")
        else:
            self._folder_count_lbl.configure(
                text="⚠ No supported images found", fg=PALETTE["accent"])
            self._badge_err("folder")
            self._log("No supported images found in that folder", "error")
            self._set_banner("No images found",
                             "Folder contains no .jpg/.png/.webp files", "error")

    def _change_savedir(self):
        d = filedialog.askdirectory(title="Select index save / load directory")
        if d:
            self._save_dir = d
            self._savedir_lbl.configure(text=d, fg=PALETTE["text"])
            self._badge_ok("savedir")
            self._log(f"Save directory set: {d}", "success")

    def _build_index(self):
        if not self._dataset_dir:
            messagebox.showwarning("No Folder", "Please choose a dataset folder first.")
            self._log("Build aborted — no dataset folder chosen", "error")
            return
        if self._busy:
            return

        self._busy = True
        self._op_title = "Building Index"
        self._set_buttons_state("disabled")
        self._show_progress(True)
        self._gallery.clear()
        self._badge_busy("index")
        self._pct_lbl.configure(text="Starting…")
        self._idx_info_lbl.configure(text="")
        self._log("Starting index build…", "progress")
        self._log("⚠ First run downloads CLIP model (~1.7 GB)", "info")
        self._set_banner("Building Index…", "Scanning images & extracting embeddings", "progress")
        t0 = time.time()

        def worker():
            try:
                self._index.build(self._dataset_dir, progress_cb=self._on_progress)
                self._index.save(self._save_dir)
                self.after(0, self._on_index_done, True, time.time() - t0, "build")
            except Exception:
                self.after(0, self._on_index_done, False, traceback.format_exc(), "build")

        threading.Thread(target=worker, daemon=True).start()

    def _load_index(self):
        if self._busy:
            return
        self._busy = True
        self._set_buttons_state("disabled")
        self._badge_busy("index")
        self._idx_info_lbl.configure(text="")
        self._log("Loading index from disk…", "progress")
        self._set_banner("Loading Index…", f"Reading from {self._save_dir}", "progress")
        t0 = time.time()

        def worker():
            try:
                self._index.load(self._save_dir)
                self.after(0, self._on_index_done, True, time.time() - t0, "load")
            except Exception as ex:
                self.after(0, self._on_index_done, False, str(ex), "load")

        threading.Thread(target=worker, daemon=True).start()

    def _update_index(self):
        if not self._index.is_ready:
            messagebox.showwarning("No Index", "Load or build an index first, then use Update.")
            self._log("Update aborted — no index loaded", "error")
            return
        if not self._dataset_dir:
            messagebox.showwarning("No Folder", "Please choose the dataset folder first.")
            self._log("Update aborted — no dataset folder chosen", "error")
            return
        if self._busy:
            return

        self._busy = True
        self._op_title = "Updating Index"
        self._set_buttons_state("disabled")
        self._show_progress(True)
        self._gallery.clear()
        self._badge_busy("index")
        self._pct_lbl.configure(text="Starting…")
        self._idx_info_lbl.configure(text="")
        self._log("Updating index (new / changed / deleted images only)…", "progress")
        self._set_banner("Updating Index…", "Comparing folder with saved index", "progress")
        t0 = time.time()

        def worker():
            try:
                stats = self._index.update(self._dataset_dir, progress_cb=self._on_progress)
                if stats["modified"]:
                    self._index.save(self._save_dir)
                self.after(0, self._on_index_done, True, time.time() - t0, "update", stats)
            except Exception:
                self.after(0, self._on_index_done, False, traceback.format_exc(), "update")

        threading.Thread(target=worker, daemon=True).start()

    def _choose_query(self):
        types = [("Images", "*.jpg *.jpeg *.png *.bmp *.gif *.webp"), ("All files", "*.*")]
        path = filedialog.askopenfilename(title="Select query image", filetypes=types)
        if not path:
            return
        try:
            img = load_rgb(path, min_side=0)
            self._query_img = img
            self._query_path = path

            prev = img.copy()
            prev.thumbnail((236, 186), LANCZOS)
            self._preview_photo = ImageTk.PhotoImage(prev)
            self._preview_canvas.delete("all")
            self._preview_canvas.create_image(120, 95, image=self._preview_photo, anchor="center")

            fname = Path(path).name
            fsize_kb = Path(path).stat().st_size / 1024
            size_str = f"{fsize_kb:.0f} KB" if fsize_kb < 1024 else f"{fsize_kb / 1024:.1f} MB"
            w, h = img.size

            disp = fname if len(fname) < 28 else fname[:12] + "…" + fname[-12:]
            self._query_info.configure(text=f"{disp}\n{w}×{h} px  ·  {size_str}", fg=PALETTE["text"])
            self._badge_ok("query")
            self._log(f"Query image: {fname} ({w}×{h} px, {size_str})", "success")
            self._set_banner("Query Image Ready",
                             f"{disp}\n{w}×{h} px  ·  {size_str}\nClick Search Similar to find matches",
                             "success")
        except Exception as ex:
            self._badge_err("query")
            self._log(f"Failed to open image: {ex}", "error")
            self._set_banner("Image Load Failed", str(ex)[:80], "error")
            messagebox.showerror("Image Error", f"Could not open query image:\n{ex}")

    def _do_search(self):
        if not self._index.is_ready:
            messagebox.showwarning("No Index", "Please build or load an index first.")
            self._log("Search aborted — no index loaded", "error")
            return
        if self._query_img is None:
            messagebox.showwarning("No Query", "Please choose a query image first.")
            self._log("Search aborted — no query image chosen", "error")
            return
        if self._busy:
            return
        if self._preload_state == "loading":
            messagebox.showinfo("Please wait",
                                "The AI model is still loading in the background.\n"
                                "Try again in a few seconds.")
            self._log("Search postponed — model still loading", "info")
            return

        top_k = self._top_k_var.get()
        query_copy = self._query_img.copy()
        fallback_root = self._dataset_dir
        self._busy = True
        self._set_buttons_state("disabled")
        self._gallery.clear()
        self._badge_busy("search")
        self._log(f"Searching for top {top_k} similar images…", "search")
        self._set_banner("Searching…", f"Finding top {top_k} similar jewellery items", "search")
        t0 = time.time()

        def worker():
            try:
                results = self._index.search(query_copy, top_k=top_k, fallback_root=fallback_root)
                self.after(0, self._on_search_done, True, results, time.time() - t0)
            except Exception:
                self.after(0, self._on_search_done, False, traceback.format_exc(), time.time() - t0)

        threading.Thread(target=worker, daemon=True).start()

    def _prewarm_clip(self):
        if self._preload_state in ("loading", "ready"):
            return
        self._preload_state = "loading"
        self._log("Loading CLIP model in the background…", "progress")
        self._set_banner("Loading CLIP Model…",
                         "You can already choose a folder.\n(first run downloads ~1.7 GB)",
                         "progress")

        def worker():
            try:
                load_clip()
                self.after(0, self._on_clip_ready, True, get_device_label())
            except Exception as ex:
                log.exception("CLIP pre-load failed")
                self.after(0, self._on_clip_ready, False, str(ex))

        threading.Thread(target=worker, daemon=True).start()

    def _on_clip_ready(self, ok: bool, info: str):
        short_model = CLIP_MODEL_ID.split("/")[-1]
        if ok:
            self._preload_state = "ready"
            self._hw_lbl.configure(text=f"{short_model} · FAISS · {info}")
            self._log(f"✓ CLIP model ready on {info}", "success")
            if not self._busy:
                self._set_banner("App Ready ✓", f"Running on {info}", "success")
        else:
            self._preload_state = "failed"
            self._hw_lbl.configure(text=f"{short_model} · Model load failed")
            self._log(f"CLIP pre-load failed: {info}", "error")
            if not self._busy:
                self._set_banner("Model not loaded",
                                 info[:100] + "\nIt will be retried when needed.", "error")

    def _clear_results(self):
        self._gallery.clear()
        self._badge_reset("search")
        self._log("Results cleared", "info")

    # ── Main-Thread Completion Callbacks ────────────────────────────────

    def _on_progress(self, done: int, total: int, msg: str):
        self.after(0, self._update_progress, done, total, msg)

    def _update_progress(self, done: int, total: int, msg: str):
        if total > 0:
            pct = int(done / total * 100)
            self._progress["value"] = pct
            self._pct_lbl.configure(text=f"{done:,} / {total:,}  ({pct}%)")
            self._set_banner(f"{self._op_title}…  {pct}%",
                             f"Embedded {done:,} of {total:,} images\n{msg}", "progress")
        else:
            self._set_banner(f"{self._op_title}…", msg, "progress")

        if total > 0 and done > 0 and (done % max(1, total // 10) == 0 or done == total):
            self._log(msg, "progress")

    def _on_index_done(self, ok: bool, payload, mode: str, extra=None):
        self._show_progress(False)
        self._pct_lbl.configure(text="")

        if ok:
            elapsed = payload
            n = len(self._index.metadata)
            cats = self._index.category_counts
            verb = {"build": "built & saved", "load": "loaded", "update": "updated"}[mode]
            title = {"build": "Built", "load": "Loaded", "update": "Updated"}[mode]

            self._log(f"Index {verb} in {elapsed:.1f}s ({n:,} images)", "success")
            if mode == "update" and extra:
                self._log(f"  +{extra['added']} new · {extra['changed']} re-embedded · "
                          f"-{extra['removed']} removed · {extra['kept']} unchanged", "info")
            if mode != "load" and self._index.skipped:
                self._log(f"  ⚠ {len(self._index.skipped)} file(s) skipped "
                          f"(see {Path(DEFAULT_SAVEDIR) / 'app.log'})", "info")
            if mode == "load":
                for w in self._index.warnings:
                    self._log(f"  ⚠ {w}", "info")
            self._log(f"  Index dir: {self._save_dir}", "info")

            info_lines = [f"✓ {n:,} images  ({elapsed:.1f}s)", ""]
            for cat, cnt in sorted(cats.items(), key=lambda x: -x[1]):
                if cnt:
                    info_lines.append(f"  {cat:<12} {cnt:>4}")
            self._idx_info_lbl.configure(text="\n".join(info_lines), fg=PALETTE["text"])

            self._badge_ok("index")
            self._badge_ok("savedir")
            top_cat = max(cats, key=cats.get) if cats else "—"
            detail = (f"{n:,} images indexed in {elapsed:.1f}s\n"
                      f"Most images: {top_cat} ({cats.get(top_cat, 0):,})\n")
            if mode == "update" and extra:
                detail += (f"+{extra['added']} new, {extra['changed']} changed, "
                           f"-{extra['removed']} removed\n")
            self._set_banner(f"Index {title} Successfully ✓",
                             detail + "Now choose a query image & search!", "success")
        else:
            err_msg = str(payload)[-300:]
            self._log(f"Index {mode} FAILED", "error")
            self._log(err_msg, "error")
            self._idx_info_lbl.configure(text=f"✗ {mode.capitalize()} failed", fg=PALETTE["accent"])
            self._badge_err("index")
            self._set_banner(f"Index {mode.capitalize()} Failed ❌", str(payload)[-100:], "error")
            messagebox.showerror(f"Index {mode.capitalize()} Error",
                                 f"The index could not be {mode}d:\n\n{err_msg}")

        self._unlock()

    def _on_search_done(self, ok: bool, payload, elapsed: float = 0.0):
        if not ok:
            err = str(payload)[-300:]
            self._badge_err("search")
            self._log(f"Search error:\n{err}", "error")
            self._set_banner("Search Failed ❌", err[-100:], "error")
            self._unlock()
            return

        results: List[Dict] = payload
        if not results:
            self._badge_err("search")
            self._log("Search returned no results", "error")
            self._set_banner("No Results Found",
                             "Try a different query image or rebuild the index", "error")
        else:
            q_cat = results[0].get("query_category", "?")
            q_conf = results[0].get("query_cat_conf", 0.0)
            top_score = results[0].get("score", 0.0)

            cat_counts: Dict[str, int] = {}
            for r in results:
                cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1
            top_cats = sorted(cat_counts.items(), key=lambda x: -x[1])
            cat_str = "  ·  ".join(f"{c}: {n}" for c, n in top_cats[:3])

            self._badge_ok("search")
            self._log(f"Search done in {elapsed:.2f}s — {len(results)} results "
                      f"({q_cat}, {q_conf:.0%}, best {top_score:.4f})", "success")
            self._set_banner(
                f"Search Complete — {len(results)} Results ✓",
                f"Detected: {q_cat} ({q_conf:.0%})\n"
                f"Best score: {top_score:.4f}  ·  {elapsed:.2f}s\n{cat_str}",
                "success")

        self._gallery.display(results)
        self._unlock()

    def _show_progress(self, visible: bool):
        if visible:
            self._progress["value"] = 0
            self._progress.pack(fill="x")
        else:
            self._progress.pack_forget()

    def _set_buttons_state(self, state: str):
        for btn in (self._build_btn, self._load_btn, self._update_btn, self._search_btn):
            btn.configure(state=state)

    def _unlock(self):
        self._busy = False
        self._set_buttons_state("normal")


# ═══════════════════════════════════════════════════════════════════════════════
#  9 ·  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def _setup_logging():
    try:
        Path(DEFAULT_SAVEDIR).mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=str(Path(DEFAULT_SAVEDIR) / "app.log"),
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s")
    except Exception:
        pass


def main():
    missing = [pkg for pkg in ("torch", "transformers", "faiss", "numpy", "PIL")
               if importlib.util.find_spec(pkg) is None]
    if missing:
        print("Missing dependencies:", ", ".join(missing))
        print("Run:  pip install -r requirements.txt")
        sys.exit(1)

    _setup_logging()
    app = JewelleryApp()

    # macOS-only black-window precaution (avoid on Linux/Windows where -alpha can flicker/fail)
    if sys.platform == "darwin":
        try:
            app.attributes("-alpha", 0.0)
            app.update_idletasks()
            app.update()
            app.lift()
            app.focus_force()
            app.after(150, lambda: app.attributes("-alpha", 1.0))
        except tk.TclError:
            pass

    app.mainloop()


if __name__ == "__main__":
    main()
