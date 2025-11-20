# scripts/extract_front_cli.py
"""
Notebook-parity single-image front extractor (single function)
This is the same extract_front_optimized function used for parity testing and /ocr/front-optimized endpoint.
It uses notebook-like heuristics and minimal external dependencies.
"""
import cv2
import numpy as np
import re
from typing import Dict, Optional
from pathlib import Path

# reuse masking helper if present
try:
    from src.utils.masking import mask_aadhaar
except Exception:
    def mask_aadhaar(x, keep_last=4):
        return x

AADHAAR_REGEX = re.compile(r'(?:^|[^0-9])(\d{4})\s?(\d{4})\s?(\d{4})(?:[^0-9]|$)')

# minimal config fallback
try:
    from config.config import CONFIG
except Exception:
    CONFIG = {"ocr": {"min_text_confidence": 0.6}}

def assess_blur(img):
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except Exception:
        return 0.0

def adaptive_preprocess(img):
    try:
        denoised = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        lab2 = cv2.merge((l2, a, b))
        enhanced = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
        return enhanced, {}
    except Exception:
        return img, {}

# NOTE: this function expects an OCR engine; to keep parity we will use a very simple Tesseract fallback if available.
# But to keep it self-contained and make the parity endpoint deterministic, we will attempt to use pytesseract if present,
# otherwise just run a rough OpenCV-based morphological text extraction (low recall) — this function's goal is parity testing only.
def get_ocr():
    try:
        import pytesseract
        class _Tess:
            def predict(self, img):
                txt = pytesseract.image_to_string(img, lang='eng')
                lines = [l.strip() for l in txt.splitlines() if l.strip()]
                return [{'rec_texts': lines, 'rec_scores': [0.8]*len(lines)}]
        return _Tess()
    except Exception:
        # fallback: very naive connected-components -> text via OCR not available
        class _Naive:
            def predict(self, img):
                # convert to grayscale and run OCR-like fallback using contours -> put raw text lines empty
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                return [{'rec_texts': [], 'rec_scores': []}]
        return _Naive()

def normalize_aadhaar(raw: str) -> str:
    s = re.sub(r'\D', '', raw)
    if len(s) == 12:
        return f"{s[0:4]} {s[4:8]} {s[8:12]}"
    return raw

def mask_aadhaar_local(aad: Optional[str]):
    if not aad:
        return None
    try:
        return mask_aadhaar(aad, keep_last=4)
    except Exception:
        return aad

def extract_front_optimized(image_bytes: bytes) -> Dict[str, Optional[str]]:
    """
    Single-image front extractor. Test one image at a time.
    Returns: {aadhaar, name, dob, gender, error, blur_metric}
    """
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {'error': 'Failed to decode image', 'aadhaar': None, 'name': None, 'dob': None, 'gender': None}

    blur_metric = assess_blur(img)
    STRICT_BLUR_THRESHOLD = float(CONFIG.get('quality', {}).get('strict_blur_threshold', 100.0)) if isinstance(CONFIG, dict) else 100.0
    if blur_metric < STRICT_BLUR_THRESHOLD:
        return {'error': f'Image too blurry (blur={blur_metric:.1f})', 'blur_metric': blur_metric, 'aadhaar': None, 'name': None, 'dob': None, 'gender': None}

    # Enhanced preprocessing
    enhanced, _ = adaptive_preprocess(img)
    ocr = get_ocr()
    result = ocr.predict(enhanced)

    # Extract texts
    texts = []
    if isinstance(result, list):
        for page_result in result:
            if page_result is None:
                continue
            try:
                rec_texts = page_result['rec_texts']
                rec_scores = page_result['rec_scores']
                if rec_texts and len(rec_texts) > 0:
                    for txt, conf in zip(rec_texts, rec_scores):
                        if conf >= CONFIG.get('ocr', {}).get('min_text_confidence', 0.6):
                            texts.append(str(txt).strip())
            except Exception:
                if hasattr(page_result, 'rec_texts'):
                    rec_texts = page_result.rec_texts
                    rec_scores = page_result.rec_scores
                    if rec_texts:
                        for txt, conf in zip(rec_texts, rec_scores):
                            if conf >= CONFIG.get('ocr', {}).get('min_text_confidence', 0.6):
                                texts.append(str(txt).strip())

    if not texts:
        return {'error': 'No text found in image', 'aadhaar': None, 'name': None, 'dob': None, 'gender': None}

    # DEBUG: Extracted texts (commented out to avoid noise)
    # for i, t in enumerate(texts): print(f"[{i}] {t}")

    # Extract Aadhaar
    aadhaar = None
    aadhaar_idx = None
    joined = ' '.join(texts)
    m = AADHAAR_REGEX.search(joined)
    if m:
        aadhaar = normalize_aadhaar(m.group(0))
        for i, t in enumerate(texts):
            if aadhaar and aadhaar.replace(' ', '') in t.replace(' ', ''):
                aadhaar_idx = i
                break

    # Extract DOB
    dob = None
    dob_patterns = [
        r'D[0O]B\s*[:=]?\s*(\d{2}[/-]\d{2}[/-]\d{4})',
        r'DOB\s*[:=]?\s*(\d{2}[/-]\d{2}[/-]\d{4})',
        r'\b(\d{2}[/-]\d{2}[/-]\d{4})\b',
        r'\b(\d{4}[/-]\d{2}[/-]\d{2})\b',
        r'\b([O0-9]{2}[/-][O0-9]{2}[/-][O0-9]{4})\b',
        r'\b(\d{2} [A-Za-z]{3} \d{4})\b',
        r'(?:Year\s+of\s+Birth)[:=]?\s*(\d{4})',
    ]
    for pattern in dob_patterns:
        m = re.search(pattern, joined, re.IGNORECASE)
        if m:
            candidate_dob = m.group(1).replace('O', '0').replace('-', '/').strip()
            if 'download' not in joined[max(0, joined.find(candidate_dob)-20):joined.find(candidate_dob)+20].lower():
                dob = candidate_dob
                break

    if not dob:
        dob_markers = ['date of birth', 'dob', 'birth/dob', 'year of birth']
        for t in texts:
            if any(marker in t.lower() for marker in dob_markers):
                m = re.search(r'(\d{2}[/-]\d{2}[/-]\d{4})', t)
                if m:
                    dob = m.group(1).replace('-', '/').strip()
                    break

    # Extract Gender
    gender = None
    for t in texts:
        t_lower = t.lower()
        if re.search(r'\bmale\b', t_lower):
            gender = 'Male'
            break
        elif re.search(r'\bfemale\b', t_lower):
            gender = 'Female'
            break
    if not gender:
        for t in texts:
            t_lower = t.lower()
            if re.search(r'\bm\b', t_lower):
                gender = 'Male'
                break
            elif re.search(r'\bf\b', t_lower):
                gender = 'Female'
                break

    # Name extraction basic fallback (not as rich as pipeline but used for parity endpoint)
    name = None
    relationship_keywords = ['husband', 'wife', 'father', 'mother', 'son', 'daughter', 's/o', 'd/o', 'w/o', 'c/o', 'mr.', 'mrs.', 'ms.']
    dob_markers = ['date of birth', 'dob', 'birth/dob', 'year of birth', 'date of']
    exclude_keywords = ['government', 'india', 'address', 'signature', 'guardian', 'vid', 'valid', 'till', 'authority', 'unique', 'identification', 'card'] + relationship_keywords

    def is_probable_english_name(line):
        if not line or len(line) < 3:
            return False
        if sum(c.isdigit() for c in line) > 2:
            return False
        if not re.search(r'[A-Za-z]', line):
            return False
        if re.search(r'[^A-Za-z .\-]', line):
            return False
        if len(line.split()) > 7:
            return False
        if any(marker in line.lower() for marker in dob_markers):
            return False
        if aadhaar and aadhaar.replace(' ', '') in line.replace(' ', ''):
            return False
        if any(kw in line.lower() for kw in exclude_keywords):
            return False
        if re.search(r'[@#%&*]', line):
            return False
        return True

    name_lines = [t for t in texts if is_probable_english_name(t)]
    if name_lines:
        # join the earliest reasonable candidate
        name = name_lines[0]
        # cleanup
        name = re.sub(r'(date of|dob|birth/dob|year of birth)\s*$', '', name, flags=re.IGNORECASE).strip()
    # mask aadhaar for output
    aadhaar_masked = mask_aadhaar_local(aadhaar)

    unreliable = False
    if (not dob and not gender) or not aadhaar:
        unreliable = True
    if name and (len(name) < 4 or any(c.isdigit() for c in name)):
        unreliable = True
    if not name or len(name.split()) < 1:
        unreliable = True

    if unreliable:
        return {'error': f'Unreliable extraction', 'blur_metric': blur_metric, 'aadhaar': None, 'name': None, 'dob': None, 'gender': None}

    return {
        'aadhaar': aadhaar,
        'aadhaar_masked': aadhaar_masked,
        'name': name,
        'dob': dob,
        'gender': gender,
        'blur_metric': blur_metric,
        'error': None
    }