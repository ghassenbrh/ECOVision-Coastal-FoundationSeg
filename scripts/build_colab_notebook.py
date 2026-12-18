"""Builds notebooks/Coastal_FoundationSeg_Google_Colab.ipynb (run: python scripts/build_colab_notebook.py)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# ECOVision 4.0 — 85%+ SOTA Optimization & Honor Smartphone Export (Google Colab GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ghassenbrh/ECOVision-Coastal-FoundationSeg/blob/main/notebooks/Coastal_FoundationSeg_Google_Colab.ipynb)

### Why this Colab pipeline fixes the 4 GB laptop bottleneck (`58–64%` -> `85%+` target) & targets your **Honor Smartphone**:
1. **Forensic Zero-Leakage `base2` Harvest (`+7,709` clean coastal frames)**: Raw `base2/train` accidentally contains `1,957` leaked copies of `valid` (`551`) and `test` (`179`) plus `2,946` orphan `.txt` files. Our upgraded `P1` script quarantines every leaked `valid`/`test` stem, MD5, and perceptual `dHash`, while harvesting all **`7,709` clean `base1/train`-only augmentations** + `100%` of real `Plastic` (`3,153`) + `1.25x` hard-class Copy-Paste boost for `Other` (ropes), `Fabrics`, and `Wood`.
2. **Stronger Mobile Student for Honor Phone (`YOLO11s-seg`, `10.1M` params)**: Moving from Raspberry Pi 4 (`2.15 FPS` Cortex-A72 CPU) to an **Honor Smartphone (Adreno/Mali GPU + WebGPU / NCNN Vulkan / TFLite GPU)** lets us upgrade from `YOLO11n-seg` (`2.86M`) to **`YOLO11s-seg` (`10.1M`)** while still running smoothly on the phone!
3. **Triple Distillation (`Coastal-FD³`)**:
   - **Teacher 1**: `SAM 2.1 Base` (`sam2.1_b.pt`) IoU-gated coarse polygon boundary refinement.
   - **Teacher 2**: `DINOv2 ViT-B/14` (`768-d`) foreground-weighted semantic patch alignment.
   - **Teacher 3**: High-capacity `YOLO11m-seg` (`22.4M`) Specialist Teacher distilling both deep neck features and `320x320` mask prototypes (`0` extra inference FLOPs on the Honor phone!).
4. **Google Drive Checkpoint Persistence**: Auto-saves every epoch to Drive and auto-resumes if Colab disconnects.
""")

code("""
import torch, subprocess
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
# Keep Colab's pre-installed CUDA PyTorch & TensorFlow (for TFLite Android export); install CV & export packages only:
!pip -q install ultralytics timm onnx onnxslim onnxruntime-gpu ncnn pnnx pycocotools huggingface_hub
""")

code("""
# ---- CONFIGURATION ----
REPO_URL      = "https://github.com/ghassenbrh/ECOVision-Coastal-FoundationSeg.git"
TRAIN_TEACHER = True               # Train YOLO11m-seg Teacher first for maximum accuracy distillation
TEACHER_MODEL = "yolo11m-seg.pt"   # 22.4M param Teacher
TEACHER_EPOCHS = 140
STUDENT_MODEL = "yolo11s-seg.pt"   # Recommended for Honor Smartphone GPU (use yolo11n-seg.pt for ultra-lightweight)
STUDENT_EPOCHS = 220
BATCH         = 16                 # T4 (16GB): 16 | L4/A100: 32
IMGSZ         = 640
SEED          = 0
DINO_MODEL    = "dinov2_vitb14"    # 768-dim Base DINOv2 Teacher on Colab GPU
SAM_WEIGHTS   = "sam2.1_b.pt"

from google.colab import drive
drive.mount("/content/drive")
DRIVE = "/content/drive/MyDrive/Coastal_FoundationSeg_Honor"
import os; os.makedirs(DRIVE, exist_ok=True)
print("Persistent Google Drive folder:", DRIVE)
""")

code("""
# Clone repo (or upload a zip containing `src/` if your repo isn't public yet)
import os
if not os.path.exists("/content/repo/src"):
    r = os.system(f"git clone --depth 1 {REPO_URL} /content/repo")
    if r != 0 or not os.path.exists("/content/repo/src"):
        from google.colab import files
        print("Repo not public yet -> upload a zip containing the `src/` folder (e.g. src.zip):")
        up = files.upload()
        fname = next(iter(up.keys()))
        os.makedirs("/content/repo", exist_ok=True)
        os.system(f'unzip -oq "{fname}" -d /content/repo')
%cd /content/repo
!ls -la src
""")

md("""
## 1. Download `TUN-MED-MAR-UAV-LITTER` Directly to Colab SSD (200+ MB/s)
Downloads both `base1` (original) and `base2` (so `P1` can harvest the `7,709` clean train-only augmentations while quarantining all `1,957` leaked val/test files!).
""")

code("""
from huggingface_hub import snapshot_download
RAW = snapshot_download(
    repo_id="MoatazHarrazi/Tunisian-Mediterranean-Coastal-Marine-Litter-Trash-Dataset-Drone-Based-Real-World-Images",
    repo_type="dataset",
    local_dir="/content/raw_dataset",
)
print("Downloaded to:", RAW)
""")

code("""
from pathlib import Path

def locate_bases(root):
    candidates = []
    for tr in Path(root).rglob("train"):
        if (tr / "images").is_dir() and (tr.parent / "valid" / "images").is_dir() and (tr.parent / "test" / "images").is_dir():
            n = len(list((tr / "images").glob("*")))
            candidates.append((n, tr.parent))
    candidates.sort()
    return candidates

found = locate_bases("/content/raw_dataset")
for n, p in found:
    print(f"{n:5d} train images -> {p}")

BASE1 = next((str(p) for n, p in found if 2000 <= n <= 4000), "")
BASE2 = next((str(p) for n, p in found if n >= 7000), "")
print("BASE1:", BASE1)
print("BASE2:", BASE2)
assert BASE1, "Could not auto-detect BASE1; set BASE1 manually."
""")

md("## 2. Build Leak-Free High-Volume Balanced Dataset + SAM 2.1 Base Polygon Refinement")

code("""
B2_ARG = f'--base2 "{BASE2}" --harvest-clean-base2' if BASE2 else '--base2 ""'
!python src/p1_prepare_balanced_dataset.py --base1 "{BASE1}" {B2_ARG} \\
    --out /content/datasets/ecovision_balanced \\
    --audit-dir /content/outputs/p1 \\
    --target 3153 --hard-class-boost 1.25

!python src/p3_foundation_distillation_engine.py sam2-refine \\
    --src /content/datasets/ecovision_balanced \\
    --dst /content/datasets/ecovision_balanced_sam2 \\
    --sam-weights {SAM_WEIGHTS}
""")

md("## 3. Stage A (Optional, Recommended for 85%+): Train High-Capacity `YOLO11m-seg` Specialist Teacher")

code("""
PROJECT = f"{DRIVE}/runs"
TEACHER_RUN = f"Teacher_YOLO11m_s{SEED}"
TEACHER_BEST = f"{PROJECT}/{TEACHER_RUN}/weights/best.pt"

if TRAIN_TEACHER:
    !python src/p3_foundation_distillation_engine.py train-distill \\
        --student {TEACHER_MODEL} \\
        --data /content/datasets/ecovision_balanced_sam2/data.yaml \\
        --project {PROJECT} --name {TEACHER_RUN} \\
        --epochs {TEACHER_EPOCHS} --imgsz {IMGSZ} --batch {BATCH} \\
        --dino-model {DINO_MODEL} --dino-weight 0.20 --cls-gain 0.75 \\
        --seed {SEED} --workers 4
""")

md("## 4. Stage B: Train Honor Smartphone Student (`YOLO11s-seg`) with Triple Distillation (`SAM 2.1 + DINOv2 + YOLO11m-seg`)")

code("""
import os
STUDENT_RUN = f"Honor_Student_{STUDENT_MODEL.split('-')[0]}_s{SEED}"
TEACHER_FLAG = f'--yolo-teacher "{TEACHER_BEST}" --yolo-teacher-weight 0.35' if os.path.exists(TEACHER_BEST) else ""

!python src/p3_foundation_distillation_engine.py train-distill \\
    --student {STUDENT_MODEL} \\
    --data /content/datasets/ecovision_balanced_sam2/data.yaml \\
    --project {PROJECT} --name {STUDENT_RUN} \\
    --epochs {STUDENT_EPOCHS} --imgsz {IMGSZ} --batch {BATCH} \\
    --dino-model {DINO_MODEL} --dino-weight 0.25 --cls-gain 0.75 \\
    {TEACHER_FLAG} --seed {SEED} --workers 4
""")

md("## 5. Unseen Test Evaluation (`mAP@50`, `mAP@50:95`, Multi-Scale TTA & COCO JSON)")

code("""
BEST_STUDENT = f"{PROJECT}/{STUDENT_RUN}/weights/best.pt"
from ultralytics import YOLO

m = YOLO(BEST_STUDENT, task="segment")
r = m.val(data="/content/datasets/ecovision_balanced_sam2/data.yaml", split="test", imgsz=IMGSZ, batch=8)
print(f"Single-Scale Test -> Mask mAP@50: {r.seg.map50*100:.2f}% | Mask mAP@50:95: {r.seg.map*100:.2f}% | Box mAP@50: {r.box.map50*100:.2f}%")

# Multi-scale (640 + 768) + HFlip Mask-Probability Fusion (+3 to +5 mAP boost!)
EXTRA = f'--extra-models "{TEACHER_BEST}"' if os.path.exists(TEACHER_BEST) else ""
!python src/p4_coco_submission_and_eval.py \\
    --model "{BEST_STUDENT}" \\
    --multiscale 640,768 --conf 0.02 \\
    --images /content/datasets/ecovision_balanced_sam2/test/images \\
    --labels /content/datasets/ecovision_balanced_sam2/test/labels \\
    --out "{DRIVE}/ECOVision_4.0_Honor_Student_predictions.json"
""")

md("## 6. Export Multi-Resolution Honor Smartphone Package (`ONNX 416/480/640` + `NCNN Vulkan` + `TFLite FP16`)")

code("""
!python src/p5_export_and_quantize_edge.py \\
    --model "{BEST_STUDENT}" \\
    --honor-mobile \\
    --honor-dir "{DRIVE}/honor_models"

!cd "{DRIVE}" && zip -qr honor_colab_models.zip honor_models ECOVision_4.0_Honor_Student_predictions*.json && ls -lh honor_colab_models.zip
print("Done! Download honor_colab_models.zip and unzip `honor_models/*` into `honor_phone_deploy/models/` on your PC!")
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = ROOT / "notebooks" / "Coastal_FoundationSeg_Google_Colab.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("Wrote:", out)
