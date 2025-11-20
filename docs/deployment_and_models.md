# Deployment & Model Handling Guide

_Updated: 2025-11-20_

This document replaces the previous `DEPLOY.md` and `runbook.md`. It explains how to run the Aadhaar OCR service, how to provide OCR/NER models, and what DevOps needs before shipping the container to the ML servers.

## 1. Prerequisites
- Python 3.10 (for local smoke tests) with the repo `venv/` activated.
- Docker Engine or Docker Compose (v2) with access to the repo root.
- Access to the PaddleOCR weights (either via the provided download script or a pre-populated cache/artifact share).

## 2. Obtaining Models
### 2.1 Download via script (default)
Run this inside the repo to populate `data/models/paddleocr/{det,rec,cls}`:
```powershell
& ".\venv\Scripts\python.exe" scripts\download_paddle_models.py --dest data\models\paddleocr
```
This script fetches the PP-OCRv4 lightweight models and stores both `inference.pdiparams` and `inference.pdmodel` files. Add the `--force` flag if you need a clean download.

### 2.2 Collect from local cache
If Paddle weights already exist under `%USERPROFILE%\.paddleocr` (Windows) or `~/.paddleocr` (Linux), use:
```powershell
& ".\venv\Scripts\python.exe" deploy\collect_paddle_models_from_cache.py --cache-root %USERPROFILE%\.paddleocr --dest data\models\paddleocr
```
Point `--cache-root` to any shared volume or artifact directory where the cache resides.

### 2.3 Mounting models in Docker/Compose
Instead of baking models into the image, mount them at runtime:
```powershell
docker run -d --rm --name aadhaar-ocr-svc ^
  -p 8000:8000 ^
  -v "C:\path\to\models":/app/data/models ^
  aadhaar-ocr:local
```
The container expects `/app/data/models/paddleocr/{det,rec,cls}` (plus optional `onnx/`, `ner/`). Ensure the volume has read permission for the container user (`appuser`).

For Docker Compose:
```yaml
services:
  aadhaar-ocr:
    image: aadhaar-ocr:local
    ports:
      - "8000:8000"
    volumes:
      - /opt/aadhaar-models:/app/data/models:ro
    env_file:
      - .env
```

## 3. Building and Running
### 3.1 Build
```powershell
docker build -t aadhaar-ocr:local --build-arg PRELOAD_MODELS=0 .
```
Use `PRELOAD_MODELS=1` if you want the image to download models during build (requires internet access and will increase image size).

### 3.2 Run locally
```powershell
docker rm -f aadhaar-ocr-svc 2>$null
docker run -d --rm --name aadhaar-ocr-svc -p 8000:8000 aadhaar-ocr:local
```
To mount models, add the `-v` flag described above.

### 3.3 Health & Smoke
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json -Depth 4
& ".\venv\Scripts\python.exe" scripts\smoke_test.py
```
The smoke script auto-detects the running container; if it cannot reach `http://127.0.0.1:8000`, it will run an in-process ASGI session against `api.main` using `data/raw/Anna.jpg` by default.

## 4. Environment Variables
Copy `.env.example` to `.env` and tailor the values. Key settings:
- `AOS_JSON_CONSOLE`, `AOS_JSON_LOG`, `AOS_LOG_TO_FILE`, `AOS_REQUEST_ID` – logging/tracing knobs.
- `OCR_MAX_WIDTH`, `OMP_THREAD_CAP` – performance tuning.
- `ENFORCE_VERHOEFF`, `MIN_AGG_CONF`, `MAX_OCR_SEGMENTS`, `MASK_AADHAAR`, `MAX_IMAGE_SIZE_MB` – safety & reliability guards.
- `CORS_ORIGINS` – comma-separated list of allowed origins (set a restricted list in production).
- `IMAGE` – tag that Compose or CI should run (e.g., `docker.io/org/aadhaar-ocr:1.0.0`).

## 5. DevOps Handoff Checklist
Before pushing to registry/staging:
1. Run `pytest` (`& "./venv/Scripts/python.exe" -m pytest`) – expect 134 passing tests.
2. Rebuild the image (`docker build -t aadhaar-ocr:local ...`).
3. Launch the container with mounted models, confirm `/health` is healthy.
4. Run `scripts/smoke_test.py` and capture the JSON output.
5. Document the target tag/registry; DevOps will run `docker tag`/`docker push` within their pipeline.


## 6. Troubleshooting Notes
- **Missing models**: container logs will show `Missing PaddleOCR model files`. Run the download script or mount the correct directory.
- **Slow first request**: normal when models are lazily loaded; either wait or build with `PRELOAD_MODELS=1`.
- **Port conflicts**: ensure previous containers are removed (`docker rm -f aadhaar-ocr-svc`).
- **Structured logs**: set `AOS_JSON_CONSOLE=1` to integrate with log aggregation.


