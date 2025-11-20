# GPU Install & Prepare Guide

This document explains how to prepare a Linux GPU server (Ubuntu 22.04+) for running this Aadhaar OCR service with GPU-accelerated PaddlePaddle and optional ONNX GPU runtime.

IMPORTANT: Paddle GPU wheels are provided for Linux (many distros). Installing `paddlepaddle-gpu` on Windows is not supported in the same way — prefer a Linux host or WSL2 with GPU support.

1) Verify GPU and drivers

```bash
# confirm GPUs and driver
nvidia-smi

# check CUDA toolkit if present
nvcc --version || cat /usr/local/cuda/version.txt 2>/dev/null || echo "nvcc not found"
```

2) Install system packages

```bash
sudo apt update
sudo apt install -y build-essential git python3-dev python3-venv libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 ffmpeg pkg-config
```

3) Create venv and install base Python deps

```bash
python3 -m venv venv
. venv/bin/activate
pip install -U pip setuptools wheel
pip install -r requirements.txt
pip install pymupdf opencv-python-headless
```

4) Install GPU runtimes

PaddlePaddle: pick the correct wheel for your CUDA runtime. Visit the official page and copy the pip command that matches your CUDA: https://www.paddlepaddle.org.cn/en/install/quick

Common examples (replace with the exact official command for your CUDA):

```bash
# Example for CUDA 11.8 (confirm on Paddle website)
pip install paddlepaddle -f https://www.paddlepaddle.org.cn/whl/cu118.html

# Install ONNX GPU runtime (optional; needed if you plan to use ONNX models)
pip install onnxruntime-gpu
```

If your machine has no nvidia-drivers / CUDA installed (e.g. `nvidia-smi` not found), install drivers first or use a cloud/remote GPU server.

5) Prefetch/warm models

PaddleOCR will auto-download model files on first instantiation. To avoid one-time delays in production, warm the engine:

```bash
python - <<'PY'
from src.ocr.lean_paddle_wrapper import create_ocr_engine
engine = create_ocr_engine(use_onnx=False)
print('engine created; models cached')
PY
```

6) Verification snippets

Paddle + CUDA check:

```bash
python - <<'PY'
import paddle
print('paddle version:', paddle.__version__)
try:
    print('compiled with cuda:', paddle.is_compiled_with_cuda())
except Exception as e:
    print('could not query paddle CUDA flag:', e)
PY
```

ONNX GPU check:

```bash
python - <<'PY'
import onnxruntime as ort
print('onnx providers:', ort.get_available_providers())
PY
```

7) Notes for Windows developers

- Installing `paddlepaddle-gpu` on Windows is not commonly supported; prefer using a Linux GPU server or WSL2 with GPU passthrough.
- You can still develop on Windows (CPU-only) and test on remote GPU servers.

8) Troubleshooting

- If `paddle.is_compiled_with_cuda()` returns `False`, you installed a CPU-only wheel. Uninstall (`pip uninstall paddlepaddle`) and install the correct GPU wheel.
- If `onnxruntime` does not show `CUDAExecutionProvider`, install `onnxruntime-gpu` and ensure CUDA/cuDNN are present.

---
If you'd like, run `deploy/install_gpu_wheels.sh --yes` on a Linux server to automatically pick and install wheels (script prints recommended commands first).
