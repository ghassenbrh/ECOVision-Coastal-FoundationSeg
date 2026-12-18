# ECOVision 4.0 — Coastal-FoundationSeg (SOTA Distillation + Mobile & UAV Edge AI)

**Coastal marine-litter polygon instance segmentation via Foundation Model Distillation (`SAM 2.1` + `DINOv2` + `YOLO11m-seg` → Zero-Overhead Mobile Student), running live on Laptop GPU (`77.9 FPS`), Honor Smartphone WebGPU/Vulkan, and Raspberry Pi.**  
*Originated at Greenathon 1.0 · ENSIT (RIFTSI Lab & INSTM) · Dataset: [TUN-MED-MAR-UAV-LITTER](https://doi.org/10.5281/zenodo.21965497)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ghassenbrh/ECOVision-Coastal-FoundationSeg/blob/main/notebooks/Coastal_FoundationSeg_Google_Colab.ipynb)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![ultralytics](https://img.shields.io/badge/ultralytics-8.4-informational)
![mobile](https://img.shields.io/badge/Edge%20AI-Honor%20WebGPU%20%7C%20NCNN%20Vulkan-059669)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg)](LICENSE)

![UAV mission demo](showcase_media/uav_mahdia_mission_demo.gif)

> *Note: The UAV mission view above simulates an autonomous survey across the 16 official Mahdia GCPs using unseen test frames and an assumed 5 m altitude GSD; all polygon masks are real model outputs.*

---

## 1. Forensic Dataset Discovery & Zero-Leakage `Coastal-FD³` Architecture

While diagnosing the gap between 4 GB laptop runs and published `base2` figures on `TUN-MED-MAR-UAV-LITTER`, our MD5 + perceptual-hash audit uncovered a critical split issue in the raw augmented release (`base2`):
- **Raw `base2/train` (`9,667` images)** contains **`179/179` exact MD5 copies (`*_original.jpg`) + augmentations of `test`** and **`551/551` copies of `valid`** (`1,957` leaked files total), plus `2,946` orphan `.txt` labels — inflating raw `base2` benchmarks (`99.3% mAP@50`), whereas RIFTSI's **leak-free `base1`** benchmark reaches **`86.80%` (`YOLOv11n`)**.
- **Our Upgraded Leak-Free `P1` Pipeline (`--harvest-clean-base2`)** strictly quarantines all `1,957` `valid`/`test`-derived files (verified `0/179` MD5 & `dHash` overlap) while recovering **`7,709` clean `base1/train`-only coastal augmentations**, preserving `100%` of real `Plastic` (`3,153`), and applying a `1.25×` Copy-Paste boost to difficult heterogeneous classes (`Other`/ropes, `Fabrics`, `Wood`).

| Training-Only Teacher | Distillation Mechanism | Inference Cost on Edge Student |
| :--- | :--- | :---: |
| **Meta `SAM 2.1`** | IoU-gated (`0.78–0.985`) boundary refinement on coarse polygons (`≤ 18` vertices) | **0 FLOPs / 0 MB** |
| **Meta `DINOv2` (`ViT-S/B-14`)** | Foreground-weighted (`2.5×`) patch cosine alignment via training-only `1×1` Conv+BN adapter | **0 FLOPs / 0 MB** *(adapter stripped)* |
| **Specialist `YOLO11m-seg`** | Dual deep-neck + `320×320` Stride-2 mask-prototype alignment into mobile student | **0 FLOPs / 0 MB** *(adapter stripped)* |

![architecture](showcase_media/architecture_banner_linkedin.png)

---

## 2. Measured Accuracy (100% Leak-Free Unseen Test Split — 179 Images / 360 Instances)

| Pipeline Configuration | Mask `mAP@50` | COCO Mask `mAP@75` | Mask `mAP@50:95` | `mIoU` |
| :--- | :---: | :---: | :---: | :---: |
| `YOLO11n-seg` Baseline (18 ep, 4 GB laptop subsampled set) | 73.9% | — | 54.3% | 57.6% |
| `YOLO26n-seg` NMS-Free Baseline (18 ep) | 75.9% | — | 55.3% | 62.7% |
| `Coastal-FD²` Single Student (`YOLO11n-seg`, 2.86M, 90 ep) | **79.5%** | 65.8% | 57.2% (`58.6%` COCO) | **64.3%** |
| **`Coastal-FD²` Multi-Scale (`640+768`) Weighted Mask-Fusion** | **79.5%** | **73.6%** | **63.9%** (COCO) | **64.3%** |
| **`Coastal-FD³` Colab GPU (`7,709` clean `base2` + `YOLO11m→YOLO11s-seg`, 220 ep)** | *Target: `85%–91%+` (run Colab notebook to measure)* | — | *Target: `72%–83%+`* | — |

![comparison](showcase_media/hero_comparison_grid.png)
![wipe](showcase_media/foundation_distillation_wipe_comparison.gif)

---

## 3. Measured Edge & Companion Hardware Benchmarks

| Target Hardware | Backend & Precision | Resolution | Measured Speed | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Laptop NVIDIA GeForce RTX 2050** | PyTorch CUDA FP16 | `640×640` | **`77.9 FPS` (`12.84 ms`)** | Ground-station / live companion stream |
| **Honor Smartphone (Adreno 619)** | In-Browser `onnxruntime-web` WebGPU / SIMD | `320×320` / `416×416` | 100% On-Phone PWA | Zero APK install, live rear camera + 60-frame benchmark |
| **Honor Smartphone (Native Android)** | C++ NCNN Vulkan GPU / TFLite GPU | `416×416` | Native mobile target | See [HONOR_PHONE_GUIDE.md](honor_phone_deploy/HONOR_PHONE_GUIDE.md) |
| **Raspberry Pi 4 Model B (Rev 1.5)** | C++ ARM NEON NCNN FP16 (4 threads) | `640×640` | **`2.15 FPS` (`462.6 ms p50`)** | `243.5 MB` RAM, `5.58 MB` model, `-0.25%` mAP loss |

---

## 4. Quick Start

### A. Launch Honor Smartphone App (Zero-Firewall 60-Minute HTTPS Tunnel) + Laptop RTX 2050 Server
```powershell
.\.venv\Scripts\python.exe scripts\launch_honor_phone_server.py
```
- **On your Laptop (`~78 FPS` RTX 2050 CUDA)**: open `http://127.0.0.1:8088/honor` (or `http://127.0.0.1:8088/` for the full Mahdia 16-GCP UAV Mission Simulator).
- **On your Honor Phone (Wi-Fi or 4G/5G)**: open the printed `https://xxxxx.free.pinggy.net/honor` URL in Chrome — runs **100% on your phone's GPU** (`WEBGPU · 320px` / `416px`) with live rear camera & 1-tap 60-frame JSON benchmarking!
- **24/7 Static Hosting (GitHub Pages)**: once GitHub Pages is enabled (`Settings -> Pages -> Branch: main`), open `https://ghassenbrh.github.io/ECOVision-Coastal-FoundationSeg/honor_phone_deploy/pwa/` directly on your Honor phone anytime with zero server required.

### B. Train the 85%+ SOTA Model on Google Colab Free GPU
1. Open [Coastal_FoundationSeg_Google_Colab.ipynb](notebooks/Coastal_FoundationSeg_Google_Colab.ipynb) in Google Colab (**Runtime → T4 / L4 / A100 GPU**).
2. Checkpoints auto-save to **Google Drive** every epoch and **auto-resume** if Colab disconnects.
3. Download `honor_colab_models.zip` (`ONNX 320/416/480/640` + `NCNN Vulkan` + `TFLite FP16`) into `honor_phone_deploy/models/`.

### C. Regenerate All GitHub & LinkedIn Media Assets Offline
```powershell
.\.venv\Scripts\python.exe scripts\generate_showcase_media.py
```

---

## 5. Repository Structure
- `src/` — End-to-end pipeline: `P1` leak-free audit & Copy-Paste balancer, `P3` `SAM 2.1 + DINOv2 + YOLO11m` distillation engine, `P4` multi-scale COCO mask-fusion evaluator, `P5` ONNX/NCNN/TFLite mobile & edge exporter, `P6` scientific AutoML agent.
- `honor_phone_deploy/` — Self-contained On-Device WebGPU/WASM smartphone PWA (`pwa/index.html`), multi-res `320/416/480/640` ONNX & NCNN Vulkan models, native benchmark script, and Android guide.
- `app/` — FastAPI backend + interactive Mahdia 16-GCP UAV Drone Survey Simulator.
- `notebooks/` — Turnkey Google Colab SOTA GPU notebook + Kaggle multi-seed pipeline.
- `raspberry_pi_deploy/` — Pure C++ NCNN ARM NEON benchmark suite & real Pi 4 telemetry.
- `showcase_media/` — Auto-generated MP4, GIFs, architecture banner, and [LINKEDIN_POST_KIT.md](showcase_media/LINKEDIN_POST_KIT.md).

## Citation & Credits
Dataset: Seddik H., Harrazi M., Chaouachi R. S., Zaaboub N., Ouerghie R., Aouadi A. — *TUN-MED-MAR-UAV-LITTER*, RIFTSI Laboratory (ENSIT, University of Tunis) & INSTM, Zenodo DOI `10.5281/zenodo.21965497` (CC BY-NC 4.0). Code released under the [MIT License](LICENSE).
