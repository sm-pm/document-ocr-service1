FROM python:3.10-slim AS base

# ---- Environment ----
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=off \
    PIP_DISABLE_PIP_VERSION_CHECK=on

# ---- System dependencies (OpenCV / PaddleOCR / Torch CPU) ----
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    swig \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---- Python deps layer ----
COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---- (Optional) Preload & vendor OCR models (PP-OCR cache -> data/models/paddleocr) ----
# Set PRELOAD_MODELS=0 at build time to skip embedding weights (smaller image, slower cold start).
ARG PRELOAD_MODELS=1
RUN if [ "$PRELOAD_MODELS" = "1" ]; then \
    python -c 'from paddleocr import PaddleOCR; import shutil, pathlib; print("[PRELOAD] Initializing PaddleOCR..."); o=PaddleOCR(use_angle_cls=True, lang="en"); cache=pathlib.Path.home()/".paddleocr"/"whl"; target=pathlib.Path("data/models/paddleocr"); target.mkdir(parents=True, exist_ok=True);\
for comp in ["det","rec","cls"]:\
    src=cache/comp;\
    (src.exists()) and shutil.copytree(src, target/comp, dirs_exist_ok=True) and print(f"[PRELOAD] Copied {comp}");\
print("[PRELOAD] Model vendoring complete.")'; \
    fi

# ---- App code ----
COPY . .

# ---- Non-root user ----
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# ---- Default env flags (can override at runtime) ----
ENV AOS_JSON_CONSOLE=1 \
    OCR_MAX_WIDTH=1400 \
    OMP_THREAD_CAP=4 \
    PADDLEOCR_MODEL_DIR=/app/data/models/paddleocr

EXPOSE 8000

# ---- Healthcheck (simple GET /health) ----
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS ${HEALTH_URL:-http://127.0.0.1:8000/health} >/dev/null || exit 1

# ---- Entrypoint ----
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
