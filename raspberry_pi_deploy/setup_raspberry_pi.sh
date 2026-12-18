#!/usr/bin/env bash
# GREENATHON 1.0 - ECOVision 4.0
# Ultra-Fast NCNN ARMv8 NEON FP16 Setup for Raspberry Pi 4 / Pi 5 (P5 - 30 pts)
set -e

echo "=== [ECOVision 4.0] Activation Mode Performance CPU & NCNN ARM64 ==="
# Lock Raspberry Pi CPU cores to max turbo frequency (prevents governor lag between frames)
if ls /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1; then
  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1 || true
fi

if [ ! -d ".venv_rpi" ]; then
  python3 -m venv .venv_rpi
fi
source .venv_rpi/bin/activate
pip install --upgrade pip
# Install lightweight C++ NCNN Python bindings (~5 MB wheel, NO PyTorch needed!)
pip install numpy opencv-python-headless ncnn psutil

echo ""
echo "=== PRÊT ! LANCEZ CE BENCHMARK ULTRA-RAPIDE NCNN FP16 (640x640) ==="
echo "  source .venv_rpi/bin/activate"
echo "  python3 rpi_jury_benchmark.py --model models/ecovision_ncnn_model --backend ncnn --images test_samples_640 --frames 120 --threads 4 --interactive"
