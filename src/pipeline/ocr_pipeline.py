# ocr_pipeline.py
"""
Notebook-aligned OCR Pipeline for Aadhaar front extraction.
- Mirrors notebook thresholds and heuristics (confidence=0.6, blur>=100)
- GOV→DOB window for name, robust DOB patterns, gender fallback (M/F)
- Returns API-compatible entity map via `process`
"""

import cv2
import numpy as np
import re
import time
import json
from typing import Any, Dict, List, Optional, Sequence

from src.ocr import create_ocr_engine
from src.utils.masking import mask_aadhaar
from config.config import CONFIG, get_logger
from src.api.errors import (
    AppError,
    InvalidPayload,
    ImageTooBlurry,
    OCREngineError,
    AadhaarNotFound,
)

# Optional helpers (fallbacks if module missing)
try:
    from src.utils.image import assess_blur, adaptive_preprocess  # type: ignore
except Exception:
    def assess_blur(img: np.ndarray) -> float:
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return float(cv2.Laplacian(gray, cv2.CV_64F).var())
        except Exception:
            return 0.0

    def adaptive_preprocess(img: np.ndarray):
        try:
            denoised = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
            lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l2 = clahe.apply(l)
            lab2 = cv2.merge((l2, a, b))
            enhanced = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
            return enhanced, {"preprocess": "denoise+clahe"}
        except Exception:
            return img, {}


VERHOEFF_D_TABLE: Sequence[Sequence[int]] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

VERHOEFF_P_TABLE: Sequence[Sequence[int]] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

VERHOEFF_INV_TABLE: Sequence[int] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def _verhoeff_validate(num: str) -> bool:
    try:
        checksum = 0
        for idx, ch in enumerate(reversed(num)):
            checksum = VERHOEFF_D_TABLE[checksum][VERHOEFF_P_TABLE[idx % 8][int(ch)]]
        return checksum == 0
    except Exception:
        return False


def _verhoeff_calc_check_digit(num_without_check: str) -> Optional[str]:
    try:
        checksum = 0
        for idx, ch in enumerate(reversed(num_without_check)):
            checksum = VERHOEFF_D_TABLE[checksum][VERHOEFF_P_TABLE[(idx + 1) % 8][int(ch)]]
        return str(VERHOEFF_INV_TABLE[checksum])
    except Exception:
        return None


def _format_aadhaar(digits: str) -> str:
    return f"{digits[0:4]} {digits[4:8]} {digits[8:12]}"


class AadhaarOCRPipeline:
    """Main OCR pipeline aligned with notebook extractor logic."""

    def __init__(self) -> None:
        self.logger = get_logger()
        self.ocr_engine = None
        self.is_initialized = False
        self.STRICT_BLUR_THRESHOLD = float(CONFIG.get("quality", {}).get("strict_blur_threshold", 100.0))
        self.MIN_TEXT_CONFIDENCE = float(CONFIG.get("ocr", {}).get("min_text_confidence", 0.6))

    async def initialize(self) -> bool:
        try:
            self.logger.info("Initializing Lean PaddleOCR engine…")
            self.ocr_engine = create_ocr_engine(use_onnx=False)
            ok = await self.ocr_engine.initialize()
            if not ok:
                raise RuntimeError("Failed to initialize OCR engine")
            self.is_initialized = True
            self.logger.info("Lean PaddleOCR initialized")
            return True
        except Exception as e:
            self.logger.error(f"OCR pipeline init failed: {e}")
            return False

    async def process_image(self, image_path: str) -> Dict[str, Any]:
        """Run OCR + extraction on a single Aadhaar front image."""
        if not self.is_initialized:
            await self.initialize()

        start_time = time.time()
        img = cv2.imread(image_path)
        if img is None:
            if CONFIG.get("errors", {}).get("debug_mode", False):
                return {"status": "failed", "error": "Failed to load image"}
            raise InvalidPayload("Failed to load image")

        # Optional: clip width before OCR to improve latency and avoid excessive segments
        try:
            max_w = int(CONFIG.get("processing", {}).get("ocr_max_width", 0) or 0)
            if max_w and img.shape[1] > max_w:
                scale = max_w / float(img.shape[1])
                new_h = max(1, int(img.shape[0] * scale))
                img = cv2.resize(img, (max_w, new_h), interpolation=cv2.INTER_AREA)
                self.logger.info(f"Resized image to width={max_w} for OCR (scale={scale:.3f})")
        except Exception:
            pass

        # 1) Blur gate (strict)
        blur_metric = assess_blur(img)
        if blur_metric < self.STRICT_BLUR_THRESHOLD:
            if CONFIG.get("errors", {}).get("debug_mode", False):
                return {
                    "status": "failed",
                    "error": f"Image too blurry (blur={blur_metric:.1f})",
                    "blur_metric": blur_metric,
                }
            raise ImageTooBlurry(detail=f"Image blur metric {blur_metric:.1f} is below threshold",
                                  extra={"errors": [{"field": "image", "message": "blur below threshold", "value": round(blur_metric, 2)}]})

        # 2) Preprocess
        enhanced, _ = adaptive_preprocess(img)

        # 3) OCR
        try:
            result = await self.ocr_engine.ocr(enhanced, preprocessed=True)
        except Exception as e:
            self.logger.error(f"OCR failed: {e}")
            if CONFIG.get("errors", {}).get("debug_mode", False):
                return {"status": "failed", "error": str(e)}
            raise OCREngineError("OCR execution failed")

        raw_texts = [str(t or "").strip() for t in (result.get("lines") or [])]
        raw_scores = [float(s) for s in (result.get("line_confidences") or [0.9] * len(raw_texts))]
        raw_pairs: List[tuple[str, float]] = list(zip(raw_texts, raw_scores))
        # Filter lines by OCR confidence threshold but do not compute per-entity confidences
        filtered: list[tuple[str, float]] = [
            (t, s) for (t, s) in raw_pairs if s >= self.MIN_TEXT_CONFIDENCE
        ]
        original_texts = [t for t, _ in filtered]
        if not original_texts:
            if CONFIG.get("errors", {}).get("debug_mode", False):
                return {"status": "failed", "error": "No text extracted"}
            raise AadhaarNotFound("No text extracted")
        self.logger.info(f"OCR extracted {len(original_texts)} lines with blur={blur_metric:.1f}")

        # Preserve original_texts for anchor-based heuristics (parity with notebook)
        joined = " ".join(original_texts)

        # 4) Aadhaar
        aadhaar: Optional[str] = None
        aadhaar_idx: Optional[int] = None
        m = re.search(r"\b(\d{4})\s?(\d{4})\s?(\d{4})\b", joined)
        if m:
            aadhaar = f"{m.group(1)} {m.group(2)} {m.group(3)}"
            # Try to locate full 12 digits as a single line
            target_full = aadhaar.replace(" ", "") if aadhaar else None
            for i, t in enumerate(original_texts):
                if target_full and target_full in t.replace(" ", ""):
                    aadhaar_idx = i
                    break
            # If not found, anchor by 4-digit groups (last -> middle -> first)
            if aadhaar_idx is None:
                parts = aadhaar.split()
                for anchor in (parts[2], parts[1], parts[0]):
                    found = False
                    for i, t in enumerate(original_texts):
                        if anchor in t.replace(" ", ""):
                            aadhaar_idx = i
                            found = True
                            break
                    if found:
                        break

        if not aadhaar:
            # Fallback: strip punctuation inside high-digit lines (handles cases like 2712.9582 4951)
            skip_tokens = ("vid", "virtual id", "mobile", "phone")
            for i, (line, _) in enumerate(raw_pairs):
                if not line:
                    continue
                low_line = line.lower()
                if any(tok in low_line for tok in skip_tokens):
                    continue
                digits_only = re.sub(r"[^0-9]", "", line)
                if len(digits_only) < 12:
                    continue
                for start in range(0, len(digits_only) - 11):
                    chunk = digits_only[start:start + 12]
                    if len(set(chunk)) == 1 and chunk[0] in {"0", "1"}:
                        continue
                    aadhaar = _format_aadhaar(chunk)
                    aadhaar_idx = i
                    break
                if aadhaar:
                    break

        if aadhaar:
            digits_only = re.sub(r"[^0-9]", "", aadhaar)
            if len(digits_only) == 12 and not _verhoeff_validate(digits_only):
                corrected = _verhoeff_calc_check_digit(digits_only[:-1])
                if corrected and corrected != digits_only[-1]:
                    digits_only = digits_only[:-1] + corrected
                    aadhaar = _format_aadhaar(digits_only)

        # 5) DOB
        dob: Optional[str] = None
        dob_idx: Optional[int] = None
        def _find_line_index_for_fragment(fragment: str, haystack: Optional[List[str]] = None) -> Optional[int]:
            if not fragment:
                return None
            fr = re.sub(r"\s+", "", fragment.lower())
            lines = haystack or original_texts
            for i, t in enumerate(lines):
                tl = re.sub(r"\s+", "", (t or "").lower())
                if fr and fr in tl:
                    return i
            return None
        # Expand DOB patterns to support single-digit days and full month names (e.g. "10 November 1990")
        dob_patterns = [
            r"D[0O]B\s*[:=]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})",
            r"DOB\s*[:=]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{4})",
            r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b",
            # Loose date pattern (no word-boundary) to catch dates glued to letters like '/DB10/10/1965'
            r"(\d{1,2}[/-]\d{1,2}[/-]\d{4})",
            r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
            r"\b([O0-9]{1,2}[/-][O0-9]{1,2}[/-][O0-9]{4})\b",
            r"\b(\d{1,2} [A-Za-z]{3,9} \d{4})\b",
            r"\b([A-Za-z]{3,9} \d{1,2},? \d{4})\b",
            r"(?:Year\s+of\s+Birth)[:=]?\s*(\d{4})",
        ]
        # Primary DOB selection (unchanged)
        for pat in dob_patterns:
            m = re.search(pat, joined, re.IGNORECASE)
            if m:
                cand = m.group(1).replace("O", "0").replace("-", "/").strip()
                span = joined.find(cand)
                ctx = joined[max(0, span - 20): span + 20].lower() if span != -1 else ""
                if "download" not in ctx:
                    dob = cand
                    # best-effort map to line index
                    dob_idx = _find_line_index_for_fragment(cand)
                    break
        if not dob:
            # If primary joined search didn't find a DOB, look per-line for DOB markers
            dob_markers_ln = ["date of birth", "dob", "birth/dob", "year of birth", "db"]
            for i, t in enumerate(original_texts):
                tl = (t or "").strip()
                low = tl.lower()
                # If the line explicitly mentions DOB, try multiple patterns on this line and the next line
                if any(mk in low for mk in dob_markers_ln):
                    # Check current line first
                    for pat in dob_patterns:
                        mm = re.search(pat, tl, re.IGNORECASE)
                        if mm:
                            cand = mm.group(1).replace("O", "0").replace("-", "/").strip()
                            dob = cand
                            dob_idx = i
                            break
                    if dob:
                        break
                    # Check next line as a likely place for the date value
                    if i + 1 < len(original_texts):
                        next_line = original_texts[i + 1]
                        for pat in dob_patterns:
                            mm = re.search(pat, next_line, re.IGNORECASE)
                            if mm:
                                cand = mm.group(1).replace("O", "0").replace("-", "/").strip()
                                dob = cand
                                dob_idx = i + 1
                                break
                        if dob:
                            break
            # If still not found, scan all lines for common date formats (prefer earliest plausible date)
            if not dob:
                candidates: list[tuple[int, str, int]] = []
                for i, t in enumerate(original_texts):
                    for pat in dob_patterns:
                        for mm in re.finditer(pat, t, re.IGNORECASE):
                            d = mm.group(1).replace("O", "0").replace("-", "/").strip()
                            # Basic year sanity check
                            try:
                                y = int(d[-4:])
                            except Exception:
                                continue
                            if 1900 <= y <= time.localtime().tm_year:
                                candidates.append((y, d, i))
                if candidates:
                    # prefer earliest year (older DOB)
                    candidates.sort(key=lambda x: x[0])
                    _, d, i_sel = candidates[0]
                    dob = d
                    dob_idx = i_sel

        # Fallback: if selected DOB is likely an issue/validity date, prefer a DOB from a DOB-labeled line.
        if dob:
            span = joined.find(dob)
            # Broaden window a bit to catch 'issued/valid' farther away
            window = joined[max(0, span - 80): span + 80].lower() if span != -1 else ""
            issue_context_words = {"issued", "issue", "valid", "validity", "till", "enrol", "enroll", "enrolment", "enrollment", "qr", "xml", "vid"}
            # Also check the specific line containing the date
            line_has_issue = False
            try:
                _idx_line = _find_line_index_for_fragment(dob)
                if _idx_line is not None:
                    if any(w in (original_texts[_idx_line] or "").lower() for w in issue_context_words):
                        line_has_issue = True
            except Exception:
                line_has_issue = False
            if any(w in window for w in issue_context_words) or line_has_issue:
                # Try per-line DOB on lines containing DOB markers
                replaced = False
                for i, t in enumerate(original_texts):
                    tl = t.lower()
                    if ("dob" in tl) or ("date of birth" in tl) or ("birth/dob" in tl):
                        mm = re.search(r"(\d{2}[/-]\d{2}[/-]\d{4})", t)
                        if mm:
                            dob = mm.group(1).replace("-", "/").strip()
                            dob_idx = i
                            replaced = True
                            break
                # Safety net: if we couldn't find a DOB-labeled alternative, null out likely issue/valid date
                if not replaced:
                    dob = None
                    dob_idx = None
                    # Fallback A: check for Year of Birth lines anywhere
                    for i, t in enumerate(original_texts):
                        tl = (t or "").lower()
                        if "year of birth" in tl or re.search(r"\byob\b", tl):
                            mm = re.search(r"(\d{4})", t)
                            if mm:
                                dob = mm.group(1)
                                dob_idx = i
                                replaced = True
                                break
                    # Fallback B: choose earliest non-issue date in the document
                    if not replaced:
                        candidates: list[tuple[int, str, int]] = []
                        for i, t in enumerate(original_texts):
                            tl = (t or "").lower()
                            if any(w in tl for w in issue_context_words):
                                continue
                            for mm in re.finditer(r"(\d{2}[/-]\d{2}[/-]\d{4})", t):
                                d = mm.group(1).replace("-", "/").strip()
                                try:
                                    y = int(d[-4:])
                                except Exception:
                                    continue
                                if 1900 <= y <= time.localtime().tm_year:
                                    candidates.append((y, d, i))
                        if candidates:
                            candidates.sort(key=lambda x: x[0])
                            _, d, i_sel = candidates[0]
                            dob = d
                            dob_idx = i_sel

        if not dob:
            def _repair_year_digits(year_digits: str) -> Optional[str]:
                try:
                    year_val = int(year_digits)
                except Exception:
                    return None
                current_year = time.localtime().tm_year
                if 1900 <= year_val <= current_year:
                    return f"{year_val:04d}"
                best: Optional[tuple[int, str]] = None
                for candidate in range(1930, current_year + 1):
                    cand_str = f"{candidate:04d}"
                    diff = sum(1 for a, b in zip(year_digits, cand_str) if a != b)
                    if diff > 2:
                        continue
                    score_tuple = (diff, cand_str)
                    if best is None or score_tuple < best:
                        best = score_tuple
                return best[1] if best else None

            def _build_date_from_digits(digits: str) -> Optional[str]:
                if len(digits) != 8 or not digits.isdigit():
                    return None
                day = int(digits[:2])
                month = int(digits[2:4])
                if not (1 <= day <= 31 and 1 <= month <= 12):
                    return None
                repaired_year = _repair_year_digits(digits[4:])
                if not repaired_year:
                    return None
                return f"{day:02d}/{month:02d}/{repaired_year}"

            text_sources = [src for src in (original_texts, raw_texts) if src]
            blob_pairs = [(" ".join(src), src) for src in text_sources]
            used = False
            for blob, src in blob_pairs:
                for match in re.finditer(r"(?<!\d)(\d{8})(?!\d)", blob):
                    candidate_digits = match.group(1)
                    proposed = _build_date_from_digits(candidate_digits)
                    if not proposed:
                        continue
                    idx_hint = _find_line_index_for_fragment(candidate_digits, haystack=src)
                    if idx_hint is not None:
                        line_lower = (src[idx_hint] or "").lower()
                        if any(w in line_lower for w in issue_context_words):
                            continue
                    dob = proposed
                    dob_idx = idx_hint
                    used = True
                    break
                if used:
                    break

        # 6) Gender
        gender: Optional[str] = None
        gender_idx: Optional[int] = None
        for i, t in enumerate(original_texts):
            tl = t.lower()
            if re.search(r"\bmale\b", tl):
                gender = "Male"; gender_idx = i; break
            if re.search(r"\bfemale\b", tl):
                gender = "Female"; gender_idx = i; break
        if not gender:
            for i, t in enumerate(original_texts):
                tl = t.lower()
                if re.search(r"\bm\b", tl):
                    gender = "Male"; gender_idx = i; break
                if re.search(r"\bf\b", tl):
                    gender = "Female"; gender_idx = i; break

        # 7) Name (GOV→DOB window + validators)
        relationship_keywords = [
            "husband", "wife", "father", "mother", "son", "daughter",
            "s/o", "d/o", "w/o", "c/o", "mr.", "mrs.", "ms."
        ]
        dob_markers = ["date of birth", "dob", "birth/dob", "year of birth", "date of"]
        exclude_keywords = [
            "government", "india", "address", "signature", "guardian",
            "vid", "valid", "till", "authority", "unique", "identification", "card",
            # Extra guard words to avoid disclaimers and boilerplate
            "aadhaar", "aadhar", "proof", "identity", "citizenship"
        ] + relationship_keywords

        def is_probable_english_name(line: str) -> bool:
            if not line or len(line) < 3:
                return False
            # Avoid policy/online/verification boilerplate
            if re.search(r"(?i)\b(issued|issue|valid|validity|verification|online|download|qr|xml|vid)\b", line):
                return False
            if sum(c.isdigit() for c in line) > 2:
                return False
            if not re.search(r"[A-Za-z]", line):
                return False
            if re.search(r"[^A-Za-z .\-]", line):
                return False
            if len(line.split()) > 7:
                return False
            if any(mk in line.lower() for mk in dob_markers):
                return False
            if aadhaar and aadhaar.replace(" ", "") in line.replace(" ", ""):
                return False
            if any(kw in line.lower() for kw in exclude_keywords):
                return False
            if re.search(r"[@#%&*]", line):
                return False
            # Alpha ratio guard (avoid noisy fragments)
            alpha_chars = sum(1 for c in line if c.isalpha())
            if alpha_chars / max(1, len(line)) < 0.45:
                return False
            return True

        def is_valid_full_name(name: str) -> bool:
            if not name or len(name) < 5:
                return False
            words = name.split()
            if len(words) < 2:
                return False
            if name.isupper() and len(words) >= 2:
                return True
            if name.isupper():
                return False
            if not any((w and (w[0].isupper() or w.isupper()) and w.isalpha()) for w in words if len(w) > 1):
                return False
            return True

        def is_valid_single_name(name: str) -> bool:
            if not name or len(name) < 3:
                return False
            words = name.split()
            if len(words) != 1:
                return False
            w = words[0]
            return (len(w) > 2 and w[0].isupper() and w[1:].islower()) or (len(w) >= 3 and w.isupper())

        gov_idx = next((i for i, t in enumerate(original_texts) if "government of india" in t.lower()), None)
        dob_idx: Optional[int] = None
        if gov_idx is not None:
            for i in range(gov_idx + 1, len(original_texts)):
                if any(mk in original_texts[i].lower() for mk in dob_markers):
                    dob_idx = i
                    break

        name_lines: List[str] = []
        # Main extraction: between GOV and DOB
        name_idx_parts: list[int] = []
        if gov_idx is not None and dob_idx is not None and dob_idx > gov_idx:
            for i in range(gov_idx + 1, dob_idx):
                line = original_texts[i].strip()
                if is_probable_english_name(line):
                    name_lines.append(line)
                    name_idx_parts.append(i)
        # Fallback: between GOV and Aadhaar (if we have an Aadhaar anchor)
        if not name_lines and gov_idx is not None:
            upper = aadhaar_idx if aadhaar_idx is not None else len(original_texts)
            for i in range(gov_idx + 1, upper):
                line = original_texts[i].strip()
                if is_probable_english_name(line):
                    name_lines.append(line)
                    name_idx_parts.append(i)
        # Fallback: entire document, skip pre-GOV lines
        if not name_lines:
            for i, line in enumerate(original_texts):
                if gov_idx is not None and i <= gov_idx:
                    continue
                if is_probable_english_name(line.strip()):
                    name_lines.append(line.strip())
        # Final fallback: first English line after GOV (guard gender/relationship and disclaimers)
        if not name_lines and gov_idx is not None and gov_idx + 1 < len(original_texts):
            for i in range(gov_idx + 1, len(original_texts)):
                candidate = original_texts[i].strip()
                low = candidate.lower()
                # Skip policy/disclaimer or DOB headers
                if re.search(r"(?i)\b(issued|issue|valid|validity|verification|online|download|qr|xml|vid|date of|dob|birth|aadhaar|aadhar)\b", candidate):
                    continue
                if re.search(r"[A-Za-z]", candidate) and not any(kw in low for kw in relationship_keywords):
                    name_lines.append(candidate)
                    break

        # --- Extra filtering: remove header/boilerplate and handle relationship prefixes ---
        relationship_prefix_re = re.compile(r"^\s*(husband|wife|father|mother|son|daughter|s/o|d/o|w/o|c/o)\b[:\s\-]*", re.IGNORECASE)
        def _strip_relationship_prefix(s: str) -> str:
            return relationship_prefix_re.sub("", s).strip()

        filtered_name_lines: List[str] = []
        for ln in name_lines:
            if not ln:
                continue
            low = ln.lower()
            # Remove obvious header/boilerplate candidates
            if any(h in low for h in ("government of india", "republic of india", "unique identification", "uidai", "ministry")):
                continue
            # If the line begins with a relationship prefix, try to use the suffix if it looks like a name
            m_pref = relationship_prefix_re.match(ln)
            if m_pref:
                # Skip relationship-prefixed lines (avoid extracting spouse/guardian names)
                continue
            filtered_name_lines.append(ln)

        # If all candidates were filtered out, fall back to original name_lines (avoid losing all options)
        if filtered_name_lines:
            name_lines = filtered_name_lines

        name: Optional[str] = None
        if name_lines:
            # Rank candidates with proximity to GOV and penalty after Aadhaar
            def rank_name_candidates(cands: List[str]) -> List[str]:
                def score(s: str) -> float:
                    s = s.strip()
                    words = s.split()
                    uppercase_bonus = 3 if s.isupper() else 0
                    word_bonus = 2 if 2 <= len(words) <= 4 else 0
                    length_bonus = min(len(s), 40) / 40.0
                    # Proximity to GOV
                    prox_bonus = 0.0
                    if gov_idx is not None:
                        try:
                            pos = next(i for i, t in enumerate(original_texts) if t.strip() == s)
                            prox_bonus = max(0.0, 2 - max(0, pos - gov_idx - 1) * 0.5)
                            # Strong penalty if appears after Aadhaar
                            if aadhaar_idx is not None and pos > aadhaar_idx:
                                return -2.0
                        except StopIteration:
                            pass
                    return uppercase_bonus + word_bonus + length_bonus + prox_bonus
                return sorted(cands, key=score, reverse=True)

            ranked = rank_name_candidates(name_lines)
            seed = ranked[0]
            try:
                start = next(i for i, t in enumerate(original_texts) if t.strip() == seed)
            except StopIteration:
                start = next((i for i, t in enumerate(original_texts) if t.strip() in name_lines), None)
            full_name_parts: List[str] = []
            if start is not None:
                for i in range(start, len(original_texts)):
                    line = original_texts[i].strip()
                    # Stop at or after Aadhaar line
                    if aadhaar_idx is not None and i > aadhaar_idx:
                        break
                    if is_probable_english_name(line):
                        full_name_parts.append(line)
                        name_idx_parts.append(i)
                    else:
                        break
            if full_name_parts:
                full_name_candidate = " ".join(full_name_parts)
                if is_valid_full_name(full_name_candidate):
                    name = full_name_candidate
        # Post-correction: prefer nearest valid line after GOV if current name is pre-GOV/invalid
        if (name is None or (gov_idx is not None and next((i for i, t in enumerate(original_texts) if t.strip() == name), -1) <= gov_idx)) and gov_idx is not None:
            post_candidates: List[str] = []
            upper_bound = (dob_idx if dob_idx is not None else (aadhaar_idx if aadhaar_idx is not None else len(original_texts)))
            for i in range(gov_idx + 1, upper_bound):
                cand = original_texts[i].strip()
                if is_probable_english_name(cand):
                    post_candidates.append(cand)
            if post_candidates:
                for n in rank_name_candidates(post_candidates):  # type: ignore
                    if is_valid_full_name(n) or is_valid_single_name(n):
                        name = n
                        break

        if not name and name_lines:
            for n in name_lines:
                if is_valid_full_name(n):
                    name = n
                    break
            if not name:
                for n in name_lines:
                    if is_valid_single_name(n):
                        name = n
                        break

        # Cleanup and guards
        if name:
            for marker in dob_markers:
                if name.lower().endswith(marker):
                    name = name[:-(len(marker))].strip()
            name = re.sub(r"(date of|dob|birth/dob|year of birth)\s*$", "", name, flags=re.IGNORECASE).strip()

        # If the final name is relationship-prefixed (e.g. 'Husband: Vinod...'), prefer a nearby
        # full-name candidate that is not relationship-prefixed. If none found, strip the prefix.
        try:
            if name and relationship_prefix_re.match(name):
                upper = (dob_idx if dob_idx is not None else (aadhaar_idx if aadhaar_idx is not None else len(original_texts)))
                alt_candidate = None
                start_search = (gov_idx + 1) if gov_idx is not None else 0
                for i in range(start_search, upper):
                    cand = original_texts[i].strip()
                    if not cand:
                        continue
                    if relationship_prefix_re.match(cand):
                        continue
                    if is_probable_english_name(cand) and is_valid_full_name(cand):
                        alt_candidate = cand
                        break
                if alt_candidate:
                    name = alt_candidate
                else:
                    name = relationship_prefix_re.sub("", name).strip()
        except Exception:
            # Never allow this post-step to crash the pipeline
            name = relationship_prefix_re.sub("", name).strip() if name else name

        # Fallback: if name contains policy/issue/validity phrasing, choose a safer candidate between GOV and DOB/Aadhaar
        policy_kw_re = re.compile(r"(?i)\b(issued|issue|valid|validity|verification|online|download|qr|xml|vid)\b")
        if name and (policy_kw_re.search(name) or re.search(r"(?i)\b(date of|dob|birth)\b", name)):
            upper_bound = (dob_idx if 'dob_idx' in locals() and dob_idx is not None else (aadhaar_idx if aadhaar_idx is not None else len(original_texts)))
            safe_alt: Optional[str] = None
            def _two_word_alpha(c: str) -> bool:
                c2 = (c or "").strip()
                if not c2:
                    return False
                if any(ch.isdigit() for ch in c2):
                    return False
                words = c2.split()
                if len(words) < 2:
                    return False
                alpha_ratio = sum(1 for ch in c2 if ch.isalpha()) / max(1, len(c2))
                return alpha_ratio >= 0.7
            for i in range((gov_idx + 1) if gov_idx is not None else 0, upper_bound):
                cand = (original_texts[i] or "").strip()
                if not cand:
                    continue
                if policy_kw_re.search(cand) or re.search(r"(?i)\b(date of|dob|birth)\b", cand):
                    continue
                # Require a two-word alphabetic candidate to avoid policy/heading text
                if _two_word_alpha(cand) and (is_probable_english_name(cand) or is_valid_full_name(cand)):
                    safe_alt = cand
                    break
            # If nothing found inside the window, try a couple of lines after the window as a small extension
            if safe_alt is None:
                end_probe = min(len(original_texts), upper_bound + 5)
                for i in range(upper_bound, end_probe):
                    cand = (original_texts[i] or "").strip()
                    if not cand:
                        continue
                    if policy_kw_re.search(cand) or re.search(r"(?i)\b(date of|dob|birth)\b", cand):
                        continue
                    if _two_word_alpha(cand) and (is_probable_english_name(cand) or is_valid_full_name(cand)):
                        safe_alt = cand
                        break
            if safe_alt:
                name = safe_alt
            else:
                # No safe alternative; null the policy-like name to avoid incorrect extraction
                name = None

        # QUICK FIX: if chosen name looks like junk, fallback to longest alpha multi-word below GOV
        def looks_like_noise(s: Optional[str]) -> bool:
            if not s:
                return True
            s2 = s.strip()
            if len(s2) < 4:
                return True
            if any(ch.isdigit() for ch in s2):
                return True
            if re.search(r"\b(lite|pro|art|poll|test|demo)\b", s2.lower()):
                return True
            alpha_ratio = sum(1 for c in s2 if c.isalpha()) / max(1, len(s2))
            if alpha_ratio < 0.6:
                return True
            if len(s2.split()) <= 1:
                return True
            return False

        if looks_like_noise(name):
            try:
                gov_index_tmp = next(i for i, t in enumerate(original_texts) if "government of india" in t.lower())
            except StopIteration:
                gov_index_tmp = -1
            name_candidates: List[tuple[int, str]] = []
            for t in original_texts[gov_index_tmp + 1:]:
                # Skip policy/disclaimer lines and DOB headers in quick fallback
                if re.search(r"(?i)\b(issued|issue|valid|validity|verification|online|download|qr|xml|vid|date of|dob|birth|aadhaar|aadhar)\b", t):
                    continue
                if re.search(r"[A-Za-z]", t) and not re.search(r"\d", t) and len(t.split()) >= 2:
                    alpha_ratio = sum(1 for c in t if c.isalpha()) / max(1, len(t))
                    if alpha_ratio > 0.6:
                        name_candidates.append((len(t), t.strip()))
            if name_candidates:
                name = max(name_candidates)[1]

        # Small normalization + merged-candidates fallback
        def _clean_line_for_name(s: str) -> str:
            if not s:
                return ""
            s2 = s.strip()
            s2 = re.sub(r"(?i)(year\s*of\s*birth)\s*[:\-]?\s*([0-9]{4})", r"\1 \2", s2)
            s2 = re.sub(r"([a-zA-Z])([0-9]{4})", r"\1 \2", s2)
            s2 = s2.strip("/\\ ").strip()
            s2 = re.sub(r"[\s/\\]+", " ", s2)
            s2 = re.sub(r"\s+", " ", s2)
            return s2.strip()

        def _is_noisy_name_candidate(s: Optional[str]) -> bool:
            if not s:
                return True
            s2 = s.strip()
            if len(s2) < 3 or sum(c.isdigit() for c in s2) > 0:
                return True
            if re.search(r"(?i)\b(year|birth|dob|date of birth)\b", s2):
                return True
            alpha = sum(1 for c in s2 if c.isalpha())
            if alpha / max(1, len(s2)) < 0.6:
                return True
            if s2.lower() in {"male", "female", "m", "f", "/ male", "/ male"}:
                return True
            return False

        cleaned_lines = [_clean_line_for_name(t) for t in original_texts]
        try:
            gov_index2 = next(i for i, t in enumerate(cleaned_lines) if "government of india" in t.lower())
        except StopIteration:
            gov_index2 = -1
        end_idx2 = len(cleaned_lines)
        for i in range(gov_index2 + 1, len(cleaned_lines)):
            if re.search(r"\b(dob|date of birth|year of birth)\b", cleaned_lines[i].lower()) or re.search(r"\b[0-9]{4}\b", cleaned_lines[i]):
                end_idx2 = i
                break
        fragments: List[str] = []
        for t in cleaned_lines[gov_index2 + 1:end_idx2]:
            if not t:
                continue
            if _is_noisy_name_candidate(t):
                continue
            if re.search(r"[A-Za-z]", t):
                fragments.append(t)
        merged_candidates: List[str] = []
        i = 0
        while i < len(fragments):
            merged = fragments[i]
            j = i + 1
            while j < len(fragments) and j - i < 3:
                a_ratio = sum(1 for c in fragments[j] if c.isalpha()) / max(1, len(fragments[j]))
                if a_ratio >= 0.6:
                    merged = (merged + " " + fragments[j]).strip()
                    j += 1
                else:
                    break
            merged_candidates.append(merged)
            i = max(j, i + 1)
        best_candidate: Optional[str] = None
        best_score = -1.0
        for cnd in merged_candidates:
            if not cnd or _is_noisy_name_candidate(cnd):
                continue
            words = cnd.split()
            score = len(words) * 2 + (sum(1 for ch in cnd if ch.isalpha()) / max(1, len(cnd)))
            if cnd.isupper():
                score += 0.5
            if score > best_score:
                best_score = score
                best_candidate = cnd
        if _is_noisy_name_candidate(name) and best_candidate:
            try:
                if is_probable_english_name(best_candidate) or is_valid_full_name(best_candidate):
                    name = best_candidate
            except Exception:
                name = best_candidate

        # Merge consecutive alphabetic fragments after GOV (tightened)
        def _looks_noisy_name_simple(s: Optional[str]) -> bool:
            if not s:
                return True
            s2 = s.strip()
            if len(s2) < 4:
                return True
            if any(ch.isdigit() for ch in s2):
                return True
            if (sum(1 for c in s2 if c.isalpha()) / max(1, len(s2))) < 0.6:
                return True
            if re.search(r"\b(date|dob|birth|year|mobile|vid)\b", s2.lower()):
                return True
            return False

        if _looks_noisy_name_simple(name):
            source_lines = original_texts
            try:
                gov_idx3 = next(i for i, t in enumerate(source_lines) if "government of india" in t.lower())
            except StopIteration:
                gov_idx3 = -1
            merged_frags: List[str] = []
            i = gov_idx3 + 1
            header_word_re = re.compile(r"\b(date|dob|birth|year|mobile|vid|aadhar|aadhaar|male|female|name)\b", re.I)
            while i < len(source_lines):
                line = (source_lines[i] or "").strip()
                if not line:
                    i += 1
                    continue
                low = line.lower()
                if header_word_re.search(low) or re.search(r"\d{3,}", line):
                    break
                alpha_chars = sum(1 for c in line if c.isalpha())
                alpha_ratio = alpha_chars / max(1, len(line))
                tokens = [tok for tok in re.sub(r"[^A-Za-z ]", " ", line).split() if tok]
                if alpha_chars > 0 and any(len(t) > 2 for t in tokens) and alpha_ratio >= 0.6:
                    merged_frags.append(line)
                    i += 1
                    if len(merged_frags) >= 4:
                        break
                    continue
                break
            if merged_frags:
                candidate_name = " ".join(merged_frags).strip()
                if len(candidate_name.split()) >= 2:
                    try:
                        if is_probable_english_name(candidate_name) or is_valid_full_name(candidate_name):
                            name = candidate_name
                    except Exception:
                        if (sum(1 for c in candidate_name if c.isalpha()) / max(1, len(candidate_name))) >= 0.7:
                            name = candidate_name

        # ------------------------------------------------------------------
        # ADDITIVE POST-PROCESS NORMALIZATION (do not alter upstream logic):
        # Handle artifacts like 'GOVERNMENT OF' being selected as name or
        # gender bleed such as 'ye MALE'. Only refine; never remove a valid
        # multi-word personal name unless a better alternative is found.
        # ------------------------------------------------------------------
        original_extracted_name = name  # keep for reference
        if name:
            cleaned_name = name.strip()
            # Strip trailing standalone gender tokens
            cleaned_name = re.sub(r"\b(male|female|gender)\b", "", cleaned_name, flags=re.IGNORECASE).strip()
            # Remove gender token anywhere inside if preceding token very short (<=3 chars)
            tokens_tmp = cleaned_name.split()
            if any(t.lower() in {"male","female","gender"} for t in tokens_tmp):
                cleaned_name = " ".join([t for i,t in enumerate(tokens_tmp) if t.lower() not in {"male","female","gender"} or (i>0 and len(tokens_tmp[i-1])>3)]).strip()
            # Remove leading 'government of (india)?'
            if re.match(r"(?i)^government\s+of(\s+india)?$", cleaned_name):
                cleaned_name = ""
            # Remove orphan tokens that are known boilerplate
            boilerplate_tokens = {"government", "india", "uidai", "unique", "identification", "authority"}
            artifact_tokens = {"ye","the"}
            if cleaned_name.lower() in boilerplate_tokens:
                cleaned_name = ""
            # If name becomes single artifact token like 'ye' or 'male', clear it
            if cleaned_name.lower() in artifact_tokens:
                cleaned_name = ""
            # If name reduces to empty or single boilerplate token, attempt salvage
            def _is_valid_personal_name(n: str) -> bool:
                if not n:
                    return False
                parts = n.split()
                if len(parts) < 2:
                    return False
                if any(p.lower() in boilerplate_tokens for p in parts):
                    return False
                if sum(ch.isalpha() for ch in n) / max(1, len(n)) < 0.6:
                    return False
                if any(p.lower() in {"male","female","gender"} for p in parts):
                    return False
                if parts[0].lower() in artifact_tokens:
                    return False
                return True
            if not _is_valid_personal_name(cleaned_name):
                # Salvage strategy: search window after GOV for first strong candidate
                try:
                    gov_anchor = next(i for i, t in enumerate(original_texts) if "government of india" in t.lower())
                except StopIteration:
                    gov_anchor = -1
                upper_bound = aadhaar_idx if aadhaar_idx is not None else len(original_texts)
                salvage_candidate: Optional[str] = None
                best_score = -1.0
                for i in range(gov_anchor + 1, upper_bound):
                    line = original_texts[i].strip()
                    if not line:
                        continue
                    low = line.lower()
                    if any(tok in low for tok in ["government","india","unique","identification","authority","male","female","gender","dob","date of","birth","issued","valid","verification","online","download","qr","xml","vid"]):
                        continue
                    words_alpha = [w for w in re.split(r"[^A-Za-z]", line) if w and len(w) > 1]
                    if len(words_alpha) < 2:
                        continue
                    if words_alpha[0].lower() in artifact_tokens:
                        continue
                    alpha_ratio = sum(c.isalpha() for c in line) / max(1, len(line))
                    if alpha_ratio < 0.65:
                        continue
                    score = len(words_alpha) * 2 + (1.0 if line.isupper() else 0.0) + alpha_ratio
                    if score > best_score:
                        best_score = score
                        salvage_candidate = line
                if salvage_candidate:
                    cleaned_name = salvage_candidate
            # Final minimal cleanup: collapse excessive spaces
            cleaned_name = re.sub(r"\s+", " ", cleaned_name).strip()
            # If salvage produced a better candidate, adopt it
            if cleaned_name and cleaned_name != original_extracted_name and _is_valid_personal_name(cleaned_name):
                name = cleaned_name
            elif not cleaned_name and original_extracted_name and _is_valid_personal_name(original_extracted_name):
                # Retain original if cleaned became empty but original looked plausible
                # But reject pattern token + gender (e.g. 'ye MALE')
                parts_orig = original_extracted_name.split()
                if len(parts_orig) == 2 and parts_orig[1].lower() in {"male","female"} and len(parts_orig[0]) <= 3:
                    name = None
                else:
                    name = original_extracted_name
            elif not cleaned_name:
                # Leave name as None to let reliability gate handle
                name = None

        # 8) Reliability
        unreliable = False
        if (not dob and not gender) or not aadhaar:
            unreliable = True
        if name and (len(name) < 4 or any(c.isdigit() for c in name)):
            unreliable = True
        if not name or len(name.split()) < 1:
            unreliable = True
        if unreliable:
            if CONFIG.get("errors", {}).get("debug_mode", False):
                return {
                    "status": "failed",
                    "error": "Unreliable extraction",
                    "blur_metric": blur_metric,
                    "aadhaar": aadhaar,
                    "name": name,
                    "dob": dob,
                    "gender": gender,
                }
            raise AadhaarNotFound("Unreliable extraction")

        # Success
        processing_time = (time.time() - start_time) * 1000
        return {
            "status": "success",
            "aadhaar": aadhaar,
            "aadhaar_masked": mask_aadhaar(aadhaar),
            "name": name,
            "dob": dob,
            "gender": gender,
            "processing_time_ms": processing_time,
            "blur_metric": blur_metric,
            "error": None,
        }

    async def process(
        self,
        image_path: str,
        extract_entities: Optional[List[str]] = None,
        confidence_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """Compatibility wrapper used by FastAPI: returns entities/confidences/ocr_text."""
        res = await self.process_image(image_path)
        # Build API-compatible payload
        entities: Dict[str, Any] = {}
        if res.get("status") == "success":
            entities_map = {
                "NAME": res.get("name"),
                "DOB": res.get("dob"),
                "GENDER": res.get("gender"),
                "AADHAAR_NUMBER": res.get("aadhaar"),
            }
            # Filter by requested extract_entities if provided
            if extract_entities:
                entities = {k: v for k, v in entities_map.items() if k in extract_entities and v}
            else:
                entities = {k: v for k, v in entities_map.items() if v}
            # per-entity confidences removed; do not expose confidences from pipeline
            ocr_text = None  # Not tracked in this minimal wrapper
        else:
            ocr_text = None
        return {
            "success": res.get("status") == "success",
            "entities": entities,
            "ocr_text": ocr_text,
            "processing_time_ms": res.get("processing_time_ms"),
            "ocr_details": res,
        }

    async def cleanup(self) -> None:
        """Release resources and reset initialization state.

        This method is invoked by the FastAPI app on shutdown/reload. It must
        exist to avoid attribute errors and should attempt to free any heavy
        OCR resources gracefully.
        """
        try:
            self.logger.info("Cleaning up OCR pipeline resources…")
            if self.ocr_engine is not None:
                try:
                    # LeanPaddleOCR exposes an async cleanup
                    if hasattr(self.ocr_engine, "cleanup"):
                        await self.ocr_engine.cleanup()
                except Exception as e:
                    self.logger.warning(f"OCR engine cleanup had a non-fatal error: {e}")
            self.is_initialized = False
            self.logger.info("OCR pipeline cleanup completed")
        except Exception as e:
            self.logger.error(f"Error during pipeline cleanup: {e}")


# Utility: manual test
if __name__ == "__main__":
    import asyncio
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_aadhaar.jpg"
    async def _run():
        p = AadhaarOCRPipeline()
        await p.initialize()
        res = await p.process_image(path)
        print(json.dumps(res, indent=2))
    asyncio.run(_run())