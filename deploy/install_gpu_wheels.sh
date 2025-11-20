#!/usr/bin/env bash
set -euo pipefail

echo "Install helper for GPU runtimes (paddlepaddle and onnxruntime)."

usage() {
  cat <<EOF
Usage: $0 [--yes]
  --yes   actually run pip installs. Without --yes the script only prints recommended commands.

This script is intended to be run on a Linux GPU host (Ubuntu). It detects CUDA/driver info
and prints the recommended 'pip install' command for PaddlePaddle. It will also install
onnxruntime-gpu when run with --yes.
EOF
}

DO_INSTALL=0
if [[ ${1:-} == "--yes" ]]; then
  DO_INSTALL=1
fi

echo "Checking for nvidia-smi..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "nvidia-smi not found. Please install NVIDIA driver and CUDA runtime first."
  exit 1
fi

CUDA_STR="unknown"
if command -v nvcc >/dev/null 2>&1; then
  CUDA_STR=$(nvcc --version | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p')
  echo "nvcc reports CUDA $CUDA_STR"
else
  # Try to parse from nvidia-smi
  NS_OUT=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || true)
  echo "nvcc not found; detected driver version: ${NS_OUT:-unknown}"
fi

echo
echo "Recommended paddle install commands (verify at https://www.paddlepaddle.org.cn/en/install/quick):"
echo
echo "# Example: CUDA 11.8 (replace with the exact command from paddle site for your CUDA)"
echo "pip install paddlepaddle -f https://www.paddlepaddle.org.cn/whl/cu118.html"
echo
echo "# Install ONNX GPU runtime"
echo "pip install onnxruntime-gpu"

if [[ $DO_INSTALL -eq 0 ]]; then
  echo
  echo "Dry run mode. Re-run with --yes to perform installs."
  exit 0
fi

echo "Running installs..."
echo "Installing onnxruntime-gpu"
pip install --upgrade onnxruntime-gpu

echo "NOTE: Installing paddlepaddle GPU wheel is environment-specific."
echo "The script will not automatically choose a paddle wheel to install because the exact wheel depends on your CUDA and system configuration." 
echo "Please run the exact paddle pip command from https://www.paddlepaddle.org.cn/en/install/quick manually."

echo "Install helper finished. Verify installation with the snippets in deploy/INSTALL_GPU.md"
