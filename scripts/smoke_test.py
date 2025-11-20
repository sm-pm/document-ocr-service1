import os
import sys
import time
import json
import argparse
import asyncio
from pathlib import Path
from typing import Optional

import requests
import httpx


BASE_URL = os.environ.get("AOS_BASE_URL", "http://127.0.0.1:8000")
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
LOGS_DIR = BASE_DIR / "logs"

# Ensure project root is on sys.path for `import api.main`
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def pick_one_image() -> Path:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")
    candidates = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff", "*.tif"):
        candidates.extend(DATA_DIR.glob(ext))
    if not candidates:
        raise FileNotFoundError(f"No images found in {DATA_DIR}")
    return sorted(candidates)[0]


def _content_type_for(path: Path) -> str:
    suf = path.suffix.lower()
    if suf in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suf in (".png",):
        return "image/png"
    if suf in (".bmp",):
        return "image/bmp"
    if suf in (".tiff", ".tif"):
        return "image/tiff"
    return "application/octet-stream"


def wait_for_server(timeout_s: float = 8.0) -> bool:
    url = f"{BASE_URL}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def run_http(img_path: Path) -> int:
    print(f"[HTTP] Using server at {BASE_URL}")
    files = {"aadhaar_front": (img_path.name, open(img_path, "rb"), _content_type_for(img_path))}
    try:
        t0 = time.time()
        resp = requests.post(f"{BASE_URL}/api/customer/verify-aadhaar", files=files, timeout=120)
    finally:
        try:
            files["aadhaar_front"][1].close()
        except Exception:
            pass

    dt_ms = (time.time() - t0) * 1000
    print(f"[HTTP] {resp.status_code} in {dt_ms:.2f}ms")
    try:
        data = resp.json()
    except Exception:
        print(resp.text)
        return 3
    print("[RESULT]", json.dumps(data, indent=2, ensure_ascii=False))
    return 0


async def run_inproc_async(img_path: Path) -> int:
    print("[INPROC] Importing FastAPI app and using httpx AsyncClient + ASGITransport…")
    from api.main import app
    # Import pipeline globals/functions for fallback initialization
    try:
        from api.main import ocr_pipeline, initialize_pipeline  # type: ignore
    except Exception:
        ocr_pipeline = None
        async def initialize_pipeline():
            return None

    # Ensure startup runs so dependencies/pipeline init
    await app.router.startup()
    if ocr_pipeline is None:
        try:
            await initialize_pipeline()
        except Exception:
            pass

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=120) as client:
            # Wait until /status returns 200 (up to ~15s)
            ready = False
            for _ in range(30):
                try:
                    st = await client.get("/status")
                    if st.status_code == 200:
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.5)
            if not ready:
                print("[INPROC] pipeline never became ready")
                return 4

            # Verify endpoint
            with open(img_path, "rb") as f:
                files = {"aadhaar_front": (img_path.name, f.read(), _content_type_for(img_path))}
            r = await client.post("/api/customer/verify-aadhaar", files=files)
            print(f"[INPROC] /api/customer/verify-aadhaar -> {r.status_code}")
            try:
                data = r.json()
            except Exception:
                print(r.text)
                return 3
            print("[RESULT]", json.dumps(data, indent=2, ensure_ascii=False))
            return 0
    finally:
        try:
            await app.router.shutdown()
        except Exception:
            pass


def main(image_path: Optional[str] = None, to_file: Optional[str] = None):
    """Run a simple smoke test.

    If to_file is provided, enable JSON file logging for this run. Otherwise,
    keep console-only logging. In HTTP mode, these settings affect only this
    client process; server logging is controlled by the server process.
    """
    # Initialize logging (optional, non-fatal)
    try:
        from config.config import CONFIG, setup_logging  # type: ignore
        if to_file:
            log_path = Path(to_file)
            if not log_path.is_absolute():
                LOGS_DIR.mkdir(parents=True, exist_ok=True)
                log_path = LOGS_DIR / log_path
            log_path.parent.mkdir(parents=True, exist_ok=True)
            CONFIG.setdefault("logging", {})
            CONFIG["logging"]["enable_json_file"] = True
            CONFIG["logging"]["json_file_path"] = str(log_path)
            CONFIG["logging"].setdefault("enable_request_id", True)
        setup_logging()
    except Exception:
        pass

    img_path = Path(image_path) if image_path else pick_one_image()
    if not img_path.exists():
        print(f"[ERROR] Image not found: {img_path}")
        return 2
    print(f"[INFO] Using image: {img_path}")

    if wait_for_server():
        return run_http(img_path)
    else:
        print("[INFO] Server not detected on /health; using in-process client fallback.")
        return asyncio.run(run_inproc_async(img_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aadhaar OCR smoke test")
    parser.add_argument("image", nargs="?", default=None, help="Path to test image (optional)")
    parser.add_argument("--to-file", dest="to_file", default=None, help="Write JSON logs to this file (relative paths use ./logs)")
    args = parser.parse_args()

    code = main(args.image, args.to_file)
    sys.exit(code)
