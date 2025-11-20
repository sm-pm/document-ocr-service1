"""Download PaddleOCR English detection/recognition/classification models locally.

Purpose:
  Offline deployments (air-gapped / production) should pin model files in
  `data/models/paddleocr/{det,rec,cls}` instead of relying on first-request
  auto-download. This script uses the official PaddleOCR release URLs.

Behavior:
  - Creates directories under data/models/paddleocr
  - Downloads model archives if missing
  - Extracts required files
  - Performs a light integrity check (file size sanity)

Usage (Windows PowerShell):
  python scripts/download_paddle_models.py

NOTE:
  Adjust BASE_URL or model variant if you need multilingual support later.
  For current Aadhaar English-only MVP we fetch the standard ch_PP-OCRv3 models.
"""

from __future__ import annotations
import os
import sys
import tarfile
import shutil
from pathlib import Path
import urllib.request

import sys
from pathlib import Path as _Path
# Ensure project root (parent of scripts/) is on sys.path for 'config' imports
_project_root = _Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.config import PADDLEOCR_MODEL_DIR, get_logger

logger = get_logger()

BASE_URL = "https://paddleocr.bj.bcebos.com/PP-OCRv3"  # May change upstream

# Known archive names can drift; prefer cache warm-up on failures
MODELS = {
    "det": "ch_PP-OCRv3_det_infer.tar",
    "rec": "en_PP-OCRv3_rec_infer.tar",
    "cls": "ch_ppocr_mobile_v2.0_cls_infer.tar",
}

REQUIRED_FILES = ["inference.pdiparams", "inference.yml"]  # minimal integrity check

def download_file(url: str, dest: Path):
    logger.info(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f)

def extract_archive(archive: Path, target_dir: Path):
    logger.info(f"Extracting {archive} -> {target_dir}")
    with tarfile.open(archive, "r") as tf:
        tf.extractall(target_dir)

def ensure_model(model_key: str, archive_name: str):
    subdir = PADDLEOCR_MODEL_DIR / model_key
    subdir.mkdir(parents=True, exist_ok=True)

    # If required files already present, skip
    present = all((subdir / rf).exists() for rf in REQUIRED_FILES)
    if present:
        logger.info(f"Model '{model_key}' already present; skipping download")
        return

    archive_path = subdir / archive_name
    url = f"{BASE_URL}/{archive_name}"

    try:
        download_file(url, archive_path)
    except Exception as e:
        logger.error(f"Failed to download {archive_name}: {e}")
        return

    try:
        extract_archive(archive_path, subdir)
    except Exception as e:
        logger.error(f"Failed to extract {archive_name}: {e}")
        return
    finally:
        # Clean archive to save space
        try:
            archive_path.unlink(missing_ok=True)
        except Exception:
            pass

    # Integrity check
    missing = [rf for rf in REQUIRED_FILES if not (subdir / rf).exists()]
    if missing:
        logger.error(f"Model '{model_key}' incomplete; missing: {missing}")
    else:
        size_info = {rf: (subdir / rf).stat().st_size for rf in REQUIRED_FILES}
        logger.info(f"Model '{model_key}' ready. File sizes: {size_info}")

def warm_cache():
    """Fallback: instantiate PaddleOCR(lang='en') to auto-download into cache."""
    import numpy as np
    try:
        from paddleocr import PaddleOCR
    except Exception as e:
        logger.error(f"PaddleOCR import failed: {e}")
        return False
    try:
        ocr = PaddleOCR(lang='en')
        # tiny blank image to trigger model load
        img = (np.zeros((8, 8, 3))).astype('uint8')
        _ = ocr.ocr(img)
        logger.info("PaddleOCR cache warm-up completed (lang='en')")
        return True
    except Exception as e:
        logger.error(f"PaddleOCR cache warm-up failed: {e}")
        return False

def main():  # pragma: no cover
    logger.info("Starting PaddleOCR model download process")
    for key, archive in MODELS.items():
        ensure_model(key, archive)

    # Check if any local model files exist now; if not, warm cache
    any_local = False
    try:
        for sub in (PADDLEOCR_MODEL_DIR / 'det', PADDLEOCR_MODEL_DIR / 'rec', PADDLEOCR_MODEL_DIR / 'cls'):
            if sub.exists() and any(sub.glob('inference.*')):
                any_local = True
                break
    except Exception:
        pass

    if not any_local:
        logger.info("No local model files present; falling back to cache warm-up...")
        warm_cache()

    logger.info("Download process completed")
    print("Done. Models stored under:", PADDLEOCR_MODEL_DIR)

if __name__ == "__main__":  # pragma: no cover
    main()
