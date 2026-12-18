#!/usr/bin/env python3
"""
ECOVision 4.0 — Native Honor Smartphone Benchmark (NCNN Vulkan GPU / ARMv8.2-FP16 + ONNX Runtime)

Replaces the slow Raspberry Pi 4 (2.15 FPS Cortex-A72 CPU) benchmark with modern Honor Smartphone
acceleration:
  - Supports Tencent NCNN with `use_vulkan_compute=True` (Honor Adreno / Mali Mobile GPU!)
    and native ARMv8.2-A `asimdhp` FP16 vector instructions
  - Multi-resolution modes: 416x416 (ultra-fast live patrol), 480x480 (balanced), 640x640 (survey)
  - Reads Android SoC model (`getprop`), thermal zones, and Android battery power rails (`mW`)
    when executed directly on the Honor smartphone (e.g., via Termux)!

Usage (inside Termux on Honor Android or desktop verification):
  python3 honor_phone_deploy/honor_native_benchmark.py \
      --model honor_phone_deploy/models/ecovision_honor_ncnn_model \
      --images datasets/ecovision_balanced_sam2/test/images \
      --imgsz 416 --vulkan --threads 4 --frames 60
"""

import argparse
import json
import os
os.environ.setdefault("OMP_WAIT_POLICY", "ACTIVE")
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def detect_honor_device_name() -> str:
    for prop in ["ro.product.marketname", "ro.product.model", "ro.product.brand"]:
        try:
            val = subprocess.check_output(["getprop", prop], text=True, timeout=1.5).strip()
            if val:
                soc = subprocess.check_output(["getprop", "ro.soc.model"], text=True, timeout=1.5).strip()
                return f"{val} ({soc})" if soc else val
        except Exception:
            pass
    return f"{platform.system()} {platform.machine()} ({platform.processor() or 'Host'})"


def read_android_battery_watts() -> float | None:
    """Read real-time smartphone power draw from Android sysfs battery current/voltage if accessible."""
    base = Path("/sys/class/power_supply/battery")
    try:
        if (base / "current_now").exists() and (base / "voltage_now").exists():
            curr_ua = abs(float((base / "current_now").read_text().strip()))
            volt_uv = float((base / "voltage_now").read_text().strip())
            if curr_ua > 1e4 and volt_uv > 1e6:
                return round((curr_ua / 1e6) * (volt_uv / 1e6), 3)
    except Exception:
        pass
    return None


def read_thermal_celsius() -> float | None:
    for z in range(10):
        p = Path(f"/sys/class/thermal/thermal_zone{z}/temp")
        if p.exists():
            try:
                v = float(p.read_text().strip())
                c = v / 1000.0 if v > 200 else v
                if 15.0 <= c <= 105.0:
                    return round(c, 2)
            except Exception:
                continue
    return None


class HonorNCNNVulkanRunner:
    """NCNN runner enabling Honor Adreno / Mali Vulkan GPU compute + ARMv8.2 FP16 SIMD."""

    def __init__(self, ncnn_dir: Path, threads: int = 4, use_vulkan: bool = True):
        import ncnn

        self.ncnn = ncnn
        if ncnn_dir.is_file():
            ncnn_dir = ncnn_dir.parent
        self.net = ncnn.Net()

        gpu_count = ncnn.get_gpu_count() if hasattr(ncnn, "get_gpu_count") else 0
        self.vulkan_active = bool(use_vulkan and gpu_count > 0)
        self.net.opt.use_vulkan_compute = self.vulkan_active
        self.net.opt.num_threads = threads
        self.net.opt.use_fp16_packed = True
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_arithmetic = True
        self.net.opt.use_packing_layout = True
        self.net.opt.use_winograd_convolution = True
        self.net.opt.use_sgemm_convolution = True
        self.net.opt.lightmode = True

        self.net.load_param(str(ncnn_dir / "model.ncnn.param"))
        self.net.load_model(str(ncnn_dir / "model.ncnn.bin"))
        self._mean = [0.0, 0.0, 0.0]
        self._norm = [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0]

    def infer(self, img_bgr: np.ndarray, imgsz: int = 416, conf_thres: float = 0.25) -> int:
        ncnn = self.ncnn
        h, w = img_bgr.shape[:2]
        if w == imgsz and h == imgsz:
            mat_in = ncnn.Mat.from_pixels(img_bgr, ncnn.Mat.PixelType.PIXEL_BGR2RGB, w, h)
        else:
            mat_in = ncnn.Mat.from_pixels_resize(img_bgr, ncnn.Mat.PixelType.PIXEL_BGR2RGB, w, h, imgsz, imgsz)
        mat_in.substract_mean_normalize(self._mean, self._norm)

        with self.net.create_extractor() as ex:
            ex.input("in0", mat_in)
            _, out0 = ex.extract("out0")
            _, out1 = ex.extract("out1")
            pred = np.array(out0, copy=False)
            proto = np.array(out1, copy=False)

        if pred.ndim == 3:
            pred = pred[0]
        if proto.ndim == 4:
            proto = proto[0]

        nc = pred.shape[0] - 4 - 32
        cls_scores = pred[4:4 + nc, :]
        max_sc = cls_scores.max(axis=0)
        keep = max_sc >= conf_thres
        if not np.any(keep):
            return 0
        sub = pred[:, keep].T
        boxes_xywh = sub[:, :4]
        idxs = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), max_sc[keep].tolist(), conf_thres, 0.50)
        if len(idxs) == 0:
            return 0

        ph, pw = proto.shape[1], proto.shape[2]
        sx, sy = pw / imgsz, ph / imgsz
        valid = 0
        for idx in np.array(idxs).flatten():
            cx, cy, bw, bh = boxes_xywh[idx]
            mx1, my1 = max(0, int((cx - bw * 0.5) * sx)), max(0, int((cy - bh * 0.5) * sy))
            mx2, my2 = min(pw, int((cx + bw * 0.5) * sx) + 1), min(ph, int((cy + bh * 0.5) * sy) + 1)
            if mx2 > mx1 and my2 > my1:
                if np.any((sub[idx, 4 + nc:] @ proto[:, my1:my2, mx1:mx2].reshape(32, -1)) > 0.0):
                    valid += 1
        return valid


def run_honor_benchmark(model_path: Path, images_dir: Path, imgsz: int, frames: int, threads: int, use_vulkan: bool, out_json: Path):
    device_name = detect_honor_device_name()
    imgs = sorted([p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not imgs:
        raise RuntimeError(f"No images found in {images_dir}")

    loaded = [cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR) for p in imgs[:min(40, len(imgs))]]
    loaded = [im for im in loaded if im is not None]

    if model_path.is_dir() or model_path.name.endswith(".param"):
        runner = HonorNCNNVulkanRunner(model_path, threads=threads, use_vulkan=use_vulkan)
        engine_desc = f"NCNN {'Vulkan Mobile GPU' if runner.vulkan_active else 'ARMv8.2 NEON FP16 CPU'} ({threads} threads)"
    else:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        providers = [p for p in ["NnapiExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"] if p in ort.get_available_providers()]
        sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
        in_name = sess.get_inputs()[0].name
        in_sz = sess.get_inputs()[0].shape[-1]
        if isinstance(in_sz, int) and in_sz > 0:
            imgsz = in_sz
        engine_desc = f"ONNX Runtime Mobile ({providers[0]}, {threads} threads)"

        class _ORTWrap:
            def infer(self, im, imgsz=imgsz):
                r = cv2.resize(im, (imgsz, imgsz))
                blob = np.transpose(cv2.cvtColor(r, cv2.COLOR_BGR2RGB), (2, 0, 1))[None].astype(np.float32) / 255.0
                outs = sess.run(None, {in_name: blob})
                return int((outs[0][0][4:11].max(axis=0) >= 0.25).sum())

        runner = _ORTWrap()

    print("=" * 72)
    print(f"  ECOVision 4.0 — HONOR SMARTPHONE BENCHMARK ({imgsz}x{imgsz})")
    print(f"  Device : {device_name}")
    print(f"  Engine : {engine_desc}")
    print("=" * 72)

    for i in range(10):
        runner.infer(loaded[i % len(loaded)], imgsz=imgsz)

    t_start = read_thermal_celsius()
    latencies_ms = []
    watts_samples = []
    for i in range(frames):
        im = loaded[i % len(loaded)]
        t0 = time.perf_counter()
        runner.infer(im, imgsz=imgsz)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if i % 15 == 0:
            w = read_android_battery_watts()
            if w:
                watts_samples.append(w)

    t_end = read_thermal_celsius()
    arr = np.array(latencies_ms)
    fps = float(1000.0 / arr.mean())
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mean_w = round(float(np.mean(watts_samples)), 2) if watts_samples else None

    report = {
        "team": "ECOVision 4.0",
        "device": device_name,
        "engine": engine_desc,
        "resolution": f"{imgsz}x{imgsz}",
        "frames": frames,
        "fps_mean": round(fps, 2),
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "speedup_vs_rpi4_2_15_fps": f"{fps / 2.15:.2f}x",
        "temp_start_c": t_start,
        "temp_end_c": t_end,
        "battery_power_watts": mean_w,
        "energy_joules_per_frame": round(mean_w / fps, 4) if mean_w else None,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  • Mean FPS      : {fps:.2f} FPS  ({fps / 2.15:.1f}x vs Raspberry Pi 4!)")
    print(f"  • Latency p50   : {p50:.2f} ms  |  p95 : {p95:.2f} ms")
    print(f"  • Saved Report  : {out_json}")
    print("=" * 72)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="NCNN model directory or .onnx file")
    ap.add_argument("--images", default="datasets/ecovision_balanced_sam2/test/images")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--vulkan", action="store_true", default=True, help="Enable Honor Adreno/Mali Vulkan GPU")
    ap.add_argument("--out", default="honor_phone_deploy/honor_native_benchmark.json")
    a = ap.parse_args()
    run_honor_benchmark(Path(a.model), Path(a.images), a.imgsz, a.frames, a.threads, a.vulkan, Path(a.out))
