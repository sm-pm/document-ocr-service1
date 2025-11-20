Overview

This service is containerized for local and production use. After building the image, you can run it via Docker directly or using Docker Compose, push to a registry, and integrate with your orchestrator.

Quick Start (local)

1) Build the image

```powershell
docker build -t aadhaar-ocr:local --build-arg PRELOAD_MODELS=0 .
```

2) Run the container

```powershell
docker rm -f aadhaar-ocr-svc 2>$null
docker run -d --rm --name aadhaar-ocr-svc -p 8000:8000 aadhaar-ocr:local
```

3) Health check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json -Depth 4
```

Docker Compose

1) Copy `.env.example` to `.env` and adjust values if needed.

```powershell
Copy-Item .env.example .env -Force
```

2) Start with Compose

```powershell
docker compose up -d
docker compose ps
```

Common .env knobs (non-breaking):

- `AOS_REQUEST_ID=1` – include request_id in logs and error responses
- `AOS_JSON_CONSOLE=1` – structured JSON logs to stdout
- `ENFORCE_VERHOEFF=1` – Aadhaar checksum enforcement
- `OCR_MAX_WIDTH=1400` – cap OCR input width for latency
- `MAX_IMAGE_SIZE_MB=10` – request image size limit in MB
- `CORS_ORIGINS=*` – cross-origin allowlist (comma-separated)

3) Smoke test

```powershell
& ".\venv\Scripts\python.exe" scripts\smoke_test.py
```
The script auto-detects a running container on `http://127.0.0.1:8000`; if the service is down it falls back to in-process ASGI.

Endpoints

- `GET /health` – container health
- `GET /status` – service info and counters
- `POST /verify-aadhaar` – primary verification (multipart image)
- `POST /verify-aadhaar-full` – full extraction (multipart image)
- `POST /extract-base64` – base64 image path

**API Change (breaking)**

- **Removed field**: The response field `confidence_scores` has been removed from extraction and verification responses. Clients expecting `confidence_scores` should be updated; the same reliability gating remains available via the `meta` object (e.g. `meta.avg_conf`, `meta.segments`).


Example verify call (multipart)

```powershell
$file = Get-Item .\sample\aadhaar_front.jpg
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/verify-aadhaar `
  -Form @{ file = Get-Item $file }
```

Pushing to a Registry

- Decide the registry/tag format (example: `docker.io/org/aadhaar-ocr:1.0.0`).
- Share the exact `docker login`, `docker tag`, and `docker push` commands with DevOps; the actual tagging/pushing is performed in their pipeline.
- When using Compose/Kubernetes, set the resulting image reference via `IMAGE` or deployment manifests.

Production Notes

- HEALTHCHECK is baked in and also set in Compose; monitor container health.
- Use `PRELOAD_MODELS=1` at build time to pre-warm OCR models and reduce cold start:

```powershell
docker build -t aadhaar-ocr:1.0.0 --build-arg PRELOAD_MODELS=1 .
```

- Set resource limits in Compose/Kubernetes based on CPU-only inference needs.
- Persist `/home/appuser/.paddleocr` to avoid re-downloading OCR weights.
- Toggle safety flags: `ENFORCE_VERHOEFF=1`, `MAX_IMAGE_SIZE_MB`.
- Allow cross-origin if a browser client is used: `CORS_ORIGINS`.

Additional References

- `docs/deployment_readiness_checklist.md` – gate criteria before handoff.
- `docs/devops_handoff_report.md` – latest pytest/build/health/smoke evidence.
- Runbook excerpts:
  - Startup failures: `docker logs aadhaar-ocr-svc` – look for OCR model downloads or missing env.
  - Healthcheck failing: ensure `/health` responds locally; curl from inside the container.
  - Slow first request: occurs on first OCR run if models aren’t preloaded; either wait or build with PRELOAD.
