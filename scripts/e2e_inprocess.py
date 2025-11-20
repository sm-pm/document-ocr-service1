"""
In-process E2E runner using httpx.ASGITransport against FastAPI app without uvicorn.

This will initialize the OCR pipeline once (heavy) and then iterate images
under data/raw, hitting both verify and alias endpoints with multipart uploads.

Usage:
  python scripts/e2e_inprocess.py --out-dir e2e_outputs_inproc
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
from typing import List, Dict, Any

import httpx

# Ensure project root is importable
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from api.main import app


def find_images(root: str) -> List[pathlib.Path]:
    exts = {".jpg", ".jpeg", ".png", ".pdf"}
    root_path = pathlib.Path(root)
    files: List[pathlib.Path] = []
    for p in root_path.glob("**/*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return sorted(files)


async def post_file(client: httpx.AsyncClient, url: str, image_path: pathlib.Path) -> httpx.Response:
    # httpx requires file content as bytes for async context
    data = None
    with image_path.open("rb") as f:
        content = f.read()
    files = {"aadhaar_front": (image_path.name, content, "image/jpeg")}
    return await client.post(url, files=files, timeout=60.0)


async def main_async(out_dir: pathlib.Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    images = find_images(str(pathlib.Path("data") / "raw"))
    if not images:
        print("No images found under data/raw")
        return 1

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        results: List[Dict[str, Any]] = []
        for img in images:
            print(f"Processing: {img}")
            vr = await post_file(client, "/api/customer/verify-aadhaar", img)
            ar = await post_file(client, "/api/customer/extract-aadhaar", img)
            try:
                vj = vr.json()
            except Exception:
                vj = {"_error": vr.text}
            try:
                aj = ar.json()
            except Exception:
                aj = {"_error": ar.text}

            stem = img.stem.replace(" ", "_")
            (out_dir / f"{stem}.verify.json").write_text(json.dumps(vj, indent=2, ensure_ascii=False), encoding="utf-8")
            (out_dir / f"{stem}.alias.json").write_text(json.dumps(aj, indent=2, ensure_ascii=False), encoding="utf-8")

            keys = ["status", "name", "dob", "gender", "aadhaar_number", "aadhaar_masked", "code", "error_code"]
            diffs = {}
            if isinstance(vj, dict) and isinstance(aj, dict):
                for k in keys:
                    if vj.get(k) != aj.get(k):
                        diffs[k] = [vj.get(k), aj.get(k)]

            results.append(
                {
                    "image": str(img),
                    "verify_http": vr.status_code,
                    "alias_http": ar.status_code,
                    "parity_ok": len(diffs) == 0,
                    "parity_diffs": diffs,
                }
            )

        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        for r in results:
            print(
                f"- {pathlib.Path(r['image']).name}: HTTP({r['verify_http']},{r['alias_http']}), parity={'OK' if r['parity_ok'] else 'DIFF'}"
            )
        print(f"Wrote summary to {summary_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="e2e_outputs_inproc")
    args = ap.parse_args()
    return asyncio.run(main_async(pathlib.Path(args.out_dir)))


if __name__ == "__main__":
    raise SystemExit(main())
