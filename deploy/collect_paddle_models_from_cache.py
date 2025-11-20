"""Collect PaddleOCR models from local cache into repo `data/models/paddleocr/`.

Usage (PowerShell or bash):
  # activate your venv first if needed
  python deploy/collect_paddle_models_from_cache.py --dry-run
  python deploy/collect_paddle_models_from_cache.py

What it does:
  - Searches your home directory for files named `inference.pdiparams` and related
    model files (common pattern used by PaddleOCR model folders).
  - Infers the model type (det/rec/cls) from parent directories when possible.
  - Copies the discovered model directories into `data/models/paddleocr/<det|rec|cls>`.

This is a safe helper to make your local cache portable into the repo for offline
deploys. It will not overwrite files unless you pass `--overwrite`.
"""

from __future__ import annotations
import argparse
import shutil
from pathlib import Path
import sys
import os

REPO_ROOT = Path(__file__).resolve().parent.parent
DEST_BASE = REPO_ROOT / "data" / "models" / "paddleocr"

COMMON_MODEL_NAMES = {"det": ["det", "ch_PP-OCRv3_det", "det_infer"],
                      "rec": ["rec", "en_PP-OCRv3_rec", "rec_infer"],
                      "cls": ["cls", "ppocr_mobile_v2.0_cls", "cls_infer"]}


def find_candidate_dirs(home: Path):
    """Search for directories that likely contain PaddleOCR model files.

    We look for files named 'inference.pdiparams' under the user's home.
    """
    candidates = set()
    # Limit search depth by only walking common hidden/cache dirs first
    likely = [home / ".paddleocr", home / ".cache" / "paddleocr", home / ".cache", home / "AppData" / "Local"]
    for base in likely:
        if not base.exists():
            continue
        for p in base.rglob("inference.pdiparams"):
            candidates.add(p.parent)

    # As a fallback, do a wider search for 'inference.pdiparams' under home (may be slower)
    if not candidates:
        try:
            for p in home.rglob("inference.pdiparams"):
                candidates.add(p.parent)
        except Exception:
            pass

    return sorted(candidates)


def infer_model_type(p: Path) -> str | None:
    name = p.name.lower()
    # direct match
    for t, patterns in COMMON_MODEL_NAMES.items():
        for pat in patterns:
            if pat.lower() in name:
                return t
    # look one level up
    if p.parent:
        return infer_model_type(p.parent)
    return None


def copy_model_dir(src: Path, dest_base: Path, model_type: str, overwrite: bool = False):
    dest = dest_base / model_type
    dest.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        # copytree-like behavior but do not overwrite existing files
        for item in src.iterdir():
            target = dest / item.name
            if target.exists():
                continue
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
    else:
        # remove and copy
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="List discovered model dirs without copying")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing model dirs in repo")
    parser.add_argument("--home", type=str, default=None, help="Home directory to search (defaults to current user home)")
    args = parser.parse_args()

    home = Path(args.home) if args.home else Path.home()
    print(f"Searching for PaddleOCR model cache under: {home}")
    found = find_candidate_dirs(home)
    if not found:
        print("No PaddleOCR model directories found in cache locations.")
        print("You can run a small warm-up to create them: python -c \"from paddleocr import PaddleOCR; PaddleOCR(lang='en')\"")
        sys.exit(1)

    print(f"Found {len(found)} candidate model directory(ies):")
    for p in found:
        print(" -", p)

    if args.dry_run:
        print("Dry-run complete. Use without --dry-run to copy models into repo.")
        return

    print(f"Copying discovered model dirs into {DEST_BASE}")
    for p in found:
        mtype = infer_model_type(p) or "det"
        print(f"Copying {p} -> {DEST_BASE / mtype} (assumed type: {mtype})")
        try:
            copy_model_dir(p, DEST_BASE, mtype, overwrite=args.overwrite)
        except Exception as e:
            print(f"Failed to copy {p}: {e}")

    print("Copy complete. Verify with: ls -la data/models/paddleocr/<det|rec|cls>")


if __name__ == "__main__":
    main()
