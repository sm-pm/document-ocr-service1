# DevOps Handoff Report

_Date:_ 2025-11-20
_Path:_ `c:/Users/suraj.mishra1/Desktop/Ongoing Projects/aadhaar_ocr_service`

This document captures the evidence for every checkpoint in `docs/deployment_readiness_checklist.md`. 

## 1. Test Suite

```powershell
& ".\venv\Scripts\python.exe" -m pytest
```

Output summary:

```
...................................................................................... [ 64%]
................................................                                       [100%]
134 passed in 1.96s
```

## 2. Docker Build

```powershell
docker build -t aadhaar-ocr:local --build-arg PRELOAD_MODELS=0 .
```

Key log tail:

```
 => [7/8] COPY . .                                                                       0.2s
 => [8/8] RUN useradd -m appuser && chown -R appuser /app                                0.8s
 => exporting to image                                                                   1.3s
 => => naming to docker.io/library/aadhaar-ocr:local                                     0.0s
 => => unpacking to docker.io/library/aadhaar-ocr:local                                  0.5s
```

## 3. Runtime Validation

Container run:

```powershell
docker rm -f aadhaar-ocr-svc 2>$null
docker rm -f aadhaar-ocr-v3 2>$null
docker run -d --rm --name aadhaar-ocr-svc -p 8000:8000 aadhaar-ocr:local
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health | ConvertTo-Json -Depth 4
```

```
{
  "status": "healthy",
  "timestamp": "2025-11-20T06:01:44.678361",
  "service": "Aadhaar OCR Service",
  "version": "1.0.0",
  "uptime_seconds": 60.73644018173218,
  "active_requests": 0,
  "total_requests": 0
}
```

Smoke test:

```powershell
& ".\venv\Scripts\python.exe" scripts\smoke_test.py
```

```
[RESULT] {
  "status": "success",
  "aadhaar_number": "**** **** 9883",
  "name": "Alok Mishra",
  "dob": "15/12/2001",
  "checksum_enforced": true,
  "warning": "processing_time_exceeded_5s"
}
```

## 4. Notes for DevOps

- Image tag currently `aadhaar-ocr:local`. Tag/push to the corporate registry per deployment standards.
- Environment variables available in `.env.example`
- Paddle models already bundled under `data/models/paddleocr/`. If DevOps rebuilds elsewhere, run `scripts/download_paddle_models.py` or mount cached weights.
- Health endpoint: `GET /health` → 200 JSON. Primary API: `POST /api/customer/verify-aadhaar` multipart with field `aadhaar_front`.
- See `docs/deployment_readiness_checklist.md` and `DEPLOY.md` for full instructions on smoke tests, feature flags, and troubleshooting.
