"""
OCR Package - Lean PaddleOCR Implementation
Factory wires model directories and OCR params from central CONFIG.
"""

from pathlib import Path
from .lean_paddle_wrapper import LeanPaddleOCR
from config.config import CONFIG, PADDLEOCR_MODEL_DIR

def _dir_if_present(p: Path) -> str | None:
    try:
        if p.exists() and (p / "inference.yml").exists():
            return str(p)
    except Exception:
        pass
    return None

def create_ocr_engine(use_onnx: bool = False):
    """Create OCR engine using explicit local models if present; else allow auto-download.

    Preference order per component (det/rec/cls):
      1) CONFIG["ocr"]["*_model_dir"] if provided
      2) data/models/paddleocr/* if files exist
      3) Fallback to auto-download (Lean wrapper will set lang='en')
    """
    ocr_cfg = CONFIG.get("ocr", {})

    det_dir = ocr_cfg.get("det_model_dir")
    rec_dir = ocr_cfg.get("rec_model_dir")
    cls_dir = ocr_cfg.get("cls_model_dir")

    if not det_dir:
        det_dir = _dir_if_present(PADDLEOCR_MODEL_DIR / "det")
    if not rec_dir:
        rec_dir = _dir_if_present(PADDLEOCR_MODEL_DIR / "rec")
    if not cls_dir:
        cls_dir = _dir_if_present(PADDLEOCR_MODEL_DIR / "cls")

    model_dirs = {
        "det": det_dir,
        "rec": rec_dir,
        "cls": cls_dir,
    }

    ocr_params = {
        "det_db_thresh": ocr_cfg.get("det_db_thresh", 0.3),
        "det_db_box_thresh": ocr_cfg.get("det_db_box_thresh", 0.6),
        "det_db_unclip_ratio": ocr_cfg.get("det_db_unclip_ratio", 1.5),
    }

    return LeanPaddleOCR(model_dirs, ocr_params)

__all__ = ["LeanPaddleOCR", "create_ocr_engine"]