# src/ocr/lean_paddle_wrapper.py
"""
Lean PaddleOCR Wrapper - Following Article Recommendations
Separates detect(), recognize(), and ocr() functions for better control
Exposes create_ocr_engine(...) factory used by pipeline.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import asyncio
import time
import os

from config.config import get_logger, validate_paddle_models, CONFIG

class LeanPaddleOCR:
    """
    Thin wrapper around PaddleOCR with separated functions
    """
    
    def __init__(self, model_dirs: Dict[str, str] | None = None, ocr_params: Dict[str, Any] | None = None, use_onnx: bool = False):
        self.logger = get_logger()
        self.model_dirs = model_dirs or {}
        self.ocr_params = ocr_params or {}
        self.use_onnx = use_onnx
        
        self._ocr_engine = None
        self.det_db_thresh = self.ocr_params.get("det_db_thresh", 0.3)
        self.det_db_box_thresh = self.ocr_params.get("det_db_box_thresh", 0.6)
        self.det_db_unclip_ratio = self.ocr_params.get("det_db_unclip_ratio", 1.5)
        self.is_initialized = False
        self.model_source: Dict[str, Any] = {
            "mode": "unknown",
            "det": None,
            "rec": None,
            "cls": None,
        }

    async def initialize(self) -> bool:
        try:
            self.logger.info("Initializing Lean PaddleOCR wrapper...")
            if not validate_paddle_models():
                # If validation fails but model_dirs are None (cache mode) we still proceed.
                if not self.model_dirs or not any(self.model_dirs.values()):
                    self.logger.info("Proceeding in cache mode (model dirs not provided).")
                else:
                    raise RuntimeError("PaddleOCR models not found")
            # Patch requests in offline mode to shorten network checks
            if os.getenv("AOS_OFFLINE", "0") == "1":
                try:
                    import requests
                    def _fast_head(url, *args, **kwargs):
                        class _Resp:
                            status_code = 200
                            headers = {}
                            def close(self):
                                pass
                        return _Resp()
                    requests.head = _fast_head  # type: ignore
                    self.logger.info("Offline mode: patched requests.head for paddlex hoster checks")
                except Exception:
                    pass

            from paddleocr import PaddleOCR  # type: ignore

            loop = asyncio.get_event_loop()
            det_dir = self.model_dirs.get('det') if self.model_dirs else None
            rec_dir = self.model_dirs.get('rec') if self.model_dirs else None
            cls_dir = self.model_dirs.get('cls') if self.model_dirs else None

            def _make_paddleocr():
                kwargs = {
                    'use_angle_cls': True,
                    'det_db_thresh': self.det_db_thresh,
                    'det_db_box_thresh': self.det_db_box_thresh,
                    'det_db_unclip_ratio': self.det_db_unclip_ratio,
                    'lang': CONFIG.get('ocr', {}).get('lang', 'en')
                }
                if det_dir or rec_dir or cls_dir:
                    if det_dir:
                        kwargs['det_model_dir'] = det_dir
                    if rec_dir:
                        kwargs['rec_model_dir'] = rec_dir
                    if cls_dir:
                        kwargs['cls_model_dir'] = cls_dir
                    self.model_source.update({
                        "mode": "local",
                        "det": det_dir,
                        "rec": rec_dir,
                        "cls": cls_dir,
                    })
                else:
                    kwargs['lang'] = 'en'
                    self.model_source.update({
                        "mode": "cache",
                        "det": None,
                        "rec": None,
                        "cls": None,
                    })
                return PaddleOCR(**kwargs)

            self._ocr_engine = await loop.run_in_executor(None, _make_paddleocr)
            self.is_initialized = True
            self.logger.info("Lean PaddleOCR initialized successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to initialize Lean PaddleOCR: {e}")
            return False

    def get_model_source(self) -> Dict[str, Any]:
        return dict(self.model_source)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        try:
            denoised = cv2.fastNlMeansDenoisingColored(image, None, 5, 5, 7, 21)
            lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l2 = clahe.apply(l)
            lab2 = cv2.merge((l2, a, b))
            enhanced = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
            self.logger.debug("Image preprocessing (notebook-style) completed")
            return enhanced
        except Exception as e:
            self.logger.warning(f"Preprocessing failed, using original: {e}")
            return image

    async def detect(self, image: np.ndarray) -> List[List[List[float]]]:
        if not self.is_initialized:
            raise RuntimeError("OCR not initialized")
        try:
            loop = asyncio.get_event_loop()
            ocr_result = await loop.run_in_executor(None, lambda: self._ocr_engine.ocr(image))
            boxes = []
            if ocr_result:
                result_obj = ocr_result[0]
                if isinstance(result_obj, dict):
                    for key in ('dt_polys', 'rec_polys'):
                        if key in result_obj:
                            boxes = [box.tolist() if hasattr(box, 'tolist') else box for box in result_obj[key]]
                            break
                else:
                    for line in result_obj:
                        if line and isinstance(line[0], list):
                            boxes.append(line[0])
            self.logger.debug(f"Detected {len(boxes)} text regions")
            return boxes
        except Exception as e:
            self.logger.error(f"Text detection failed: {e}")
            return []

    async def recognize(self, image: np.ndarray, boxes: List[List[List[float]]]) -> List[Tuple[str, float]]:
        if not self.is_initialized:
            raise RuntimeError("OCR not initialized")
        try:
            loop = asyncio.get_event_loop()
            ocr_result = await loop.run_in_executor(None, self._ocr_engine.ocr, image)
            texts_with_confidence = []
            if ocr_result:
                result_obj = ocr_result[0]
                if isinstance(result_obj, dict) and 'rec_texts' in result_obj and 'rec_scores' in result_obj:
                    for text, score in zip(result_obj['rec_texts'], result_obj['rec_scores']):
                        texts_with_confidence.append((text, float(score)))
                else:
                    for line in result_obj:
                        if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                            texts_with_confidence.append((line[1][0], float(line[1][1])))
            self.logger.debug(f"Recognized {len(texts_with_confidence)} text segments")
            return texts_with_confidence
        except Exception as e:
            self.logger.error(f"Text recognition failed: {e}")
            return []

    def postprocess(self, texts_with_confidence: List[Tuple[str, float]]) -> Dict[str, Any]:
        try:
            MIN_CONF = float(CONFIG.get('ocr', {}).get('min_line_conf', 0.5))
            texts_with_confidence = [
                (t, c) for (t, c) in texts_with_confidence if c >= MIN_CONF
            ]
            all_texts = [text for text, conf in texts_with_confidence]
            confidences = [conf for text, conf in texts_with_confidence]
            full_text = " ".join(all_texts)
            cleaned_text = self._clean_text_for_aadhaar(full_text)
            avg_confidence = float(np.mean(confidences)) if confidences else 0.0
            result = {
                "text": cleaned_text,
                "original_text": full_text,
                "lines": all_texts,
                "line_confidences": confidences,
                "avg_confidence": avg_confidence,
                "total_lines": len(all_texts)
            }
            self.logger.debug(f"Postprocessing completed: {len(cleaned_text)} chars")
            return result
        except Exception as e:
            self.logger.error(f"Postprocessing failed: {e}")
            return {
                "text": "",
                "original_text": "",
                "lines": [],
                "line_confidences": [],
                "avg_confidence": 0.0,
                "total_lines": 0
            }

    def _clean_text_for_aadhaar(self, text: str) -> str:
        cleaned = ' '.join(text.split())
        import string
        allowed_chars = string.ascii_letters + string.digits + string.punctuation + ' '
        english_only = ''.join(char for char in cleaned if char in allowed_chars)
        replacements = {
            'DOB:': 'DOB: ',
            'D/O:': 'D/O: ',
            'S/O:': 'S/O: ',
            'W/O:': 'W/O: ',
            'Address:': 'Address: ',
        }
        for old, new in replacements.items():
            english_only = english_only.replace(old, new)
        return english_only

    async def ocr(self, image: np.ndarray, preprocessed: bool = False) -> Dict[str, Any]:
        if not self.is_initialized:
            raise RuntimeError("OCR not initialized")
        try:
            start_time = time.time()
            img_for_ocr = image if preprocessed else self.preprocess(image)
            loop = asyncio.get_event_loop()
            ocr_result = await loop.run_in_executor(None, self._ocr_engine.ocr, img_for_ocr)
            boxes = []
            texts_with_confidence = []
            if ocr_result and len(ocr_result) > 0:
                result_obj = ocr_result[0]
                if isinstance(result_obj, dict):
                    if 'dt_polys' in result_obj:
                        boxes = [b.tolist() if hasattr(b, 'tolist') else b for b in result_obj['dt_polys']]
                    elif 'rec_polys' in result_obj:
                        boxes = [b.tolist() if hasattr(b, 'tolist') else b for b in result_obj['rec_polys']]
                    if 'rec_texts' in result_obj and 'rec_scores' in result_obj:
                        for t, s in zip(result_obj['rec_texts'], result_obj['rec_scores']):
                            texts_with_confidence.append((t, float(s)))
                else:
                    for line in result_obj:
                        if line and isinstance(line[0], list):
                            boxes.append(line[0])
                        if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                            texts_with_confidence.append((line[1][0], float(line[1][1])))

            result = self.postprocess(texts_with_confidence)
            result["processing_time_ms"] = (time.time() - start_time) * 1000
            result["detected_boxes"] = len(boxes)
            result["boxes"] = boxes

            self.logger.info(f"OCR completed: {len(texts_with_confidence)} segments in {result['processing_time_ms']:.2f}ms")
            return result
        except Exception as e:
            self.logger.error(f"OCR pipeline failed: {e}")
            return {
                "text": "",
                "original_text": "",
                "lines": [],
                "line_confidences": [],
                "avg_confidence": 0.0,
                "total_lines": 0,
                "processing_time_ms": 0,
                "detected_boxes": 0,
                "boxes": []
            }

    async def cleanup(self):
        try:
            if self._ocr_engine:
                del self._ocr_engine
            import gc
            gc.collect()
            self.is_initialized = False
            self.logger.info("Lean PaddleOCR cleanup completed")
        except Exception as e:
            self.logger.error(f"Cleanup error: {e}")

# Factory used by pipeline
def create_ocr_engine(use_onnx: bool = False) -> LeanPaddleOCR:
    model_paths = {}
    mp = get_logger  # dummy to avoid flake in some linters; the pipeline sets model dirs via config.get_model_paths if needed
    # Prefer explicit model dirs from CONFIG if present
    from config.config import OCR_CONFIG, get_model_paths
    mpaths = get_model_paths()
    model_paths = {
        "det": OCR_CONFIG.get("det_model_dir") or mpaths.get("paddleocr_det"),
        "rec": OCR_CONFIG.get("rec_model_dir") or mpaths.get("paddleocr_rec"),
        "cls": OCR_CONFIG.get("cls_model_dir") or mpaths.get("paddleocr_cls"),
    }
    ocr_params = {
        "det_db_thresh": OCR_CONFIG.get("det_db_thresh", 0.3),
        "det_db_box_thresh": OCR_CONFIG.get("det_db_box_thresh", 0.6),
        "det_db_unclip_ratio": OCR_CONFIG.get("det_db_unclip_ratio", 1.5)
    }
    return LeanPaddleOCR(model_dirs=model_paths, ocr_params=ocr_params, use_onnx=use_onnx)

# Simple test runner
if __name__ == "__main__":
    import asyncio
    async def _t():
        engine = create_ocr_engine()
        ok = await engine.initialize()
        print("Initialized:", ok)
        await engine.cleanup()
    asyncio.run(_t())