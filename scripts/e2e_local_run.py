"""
Local E2E runner: posts images in data/raw to the running FastAPI server.

Usage:
  python scripts/e2e_local_run.py --base-url http://127.0.0.1:8002 \
    --out-dir e2e_outputs

Notes:
  - Expects the server to be already running.
  - Saves verify and alias outputs for each image and reports parity status.
"""

import argparse
import json
import os
import pathlib
import time
from typing import List, Dict, Any

import requests


def find_images(root: str) -> List[pathlib.Path]:
    exts = {".jpg", ".jpeg", ".png", ".pdf"}
    root_path = pathlib.Path(root)
    if not root_path.exists():
        return []
    files: List[pathlib.Path] = []
    for p in root_path.glob("**/*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return sorted(files)


def post_verify(base_url: str, image_path: pathlib.Path) -> requests.Response:
    url = f"{base_url.rstrip('/')}/api/customer/verify-aadhaar"
    with image_path.open("rb") as f:
        files = {"aadhaar_front": (image_path.name, f, "image/jpeg")}
        return requests.post(url, files=files, timeout=60)


def post_alias(base_url: str, image_path: pathlib.Path) -> requests.Response:
    url = f"{base_url.rstrip('/')}/api/customer/extract-aadhaar"
    with image_path.open("rb") as f:
        files = {"aadhaar_front": (image_path.name, f, "image/jpeg")}
        return requests.post(url, files=files, timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8002")
    ap.add_argument("--raw-dir", default=str(pathlib.Path("data") / "raw"))
    ap.add_argument("--out-dir", default="e2e_outputs")
    args = ap.parse_args()

    raw_dir = pathlib.Path(args.raw_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = find_images(str(raw_dir))
    if not images:
        print(f"No images found under {raw_dir}")
        return 1

    print(f"Found {len(images)} images under {raw_dir}")
    results: List[Dict[str, Any]] = []
    for img in images:
        print(f"Processing: {img}")
        t0 = time.time()
        vr = post_verify(args.base_url, img)
        t1 = time.time()
        ar = post_alias(args.base_url, img)
        t2 = time.time()
        vj = None
        aj = None
        try:
            vj = vr.json()
        except Exception:
            vj = {"_error": vr.text}
        try:
            aj = ar.json()
        except Exception:
            aj = {"_error": ar.text}

        # Save outputs
        stem = img.stem.replace(" ", "_")
        (out_dir / f"{stem}.verify.json").write_text(json.dumps(vj, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / f"{stem}.alias.json").write_text(json.dumps(aj, indent=2, ensure_ascii=False), encoding="utf-8")

        # Parity check on key fields
        keys = [
            "status",
            "name",
            "dob",
            "gender",
            "aadhaar_number",
            "aadhaar_masked",
            "code",
            "error_code",
        ]
        diffs = {}
        if isinstance(vj, dict) and isinstance(aj, dict):
            for k in keys:
                if vj.get(k) != aj.get(k):
                    diffs[k] = [vj.get(k), aj.get(k)]

        results.append(
            {
                "image": str(img),
                "verify_status": vr.status_code,
                "alias_status": ar.status_code,
                "verify_ms": round((t1 - t0) * 1000, 2),
                "alias_ms": round((t2 - t1) * 1000, 2),
                "parity_ok": len(diffs) == 0,
                "parity_diffs": diffs,
            }
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote summary to {summary_path}")
    # Print a concise table-like summary
    ok = 0
    for r in results:
        ok += 1 if r["parity_ok"] and r["verify_status"] == 200 and r["alias_status"] == 200 else 0
        print(
            f"- {pathlib.Path(r['image']).name}: HTTP({r['verify_status']},{r['alias_status']}), "
            f"ms(v={r['verify_ms']}, a={r['alias_ms']}), parity={'OK' if r['parity_ok'] else 'DIFF'}"
        )
    print(f"PASS {ok}/{len(results)} images with HTTP=200 and parity OK (time fields ignored)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
