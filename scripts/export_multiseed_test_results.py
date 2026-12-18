"""
GREENATHON 1.0 - Challenge 3: Coastal-FoundationSeg
Team: ECOVision 4.0
Exports standalone multi-seed (Seeds 0, 1, 2) test set evaluation tables (JSON + CSV)
matching the mandatory deliverable: "résultats des 3 à 5 entraînements (seeds) sur le jeu de test".
"""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "outputs" / "ultralytics_cfg"))
sys.path.insert(0, str(ROOT / "src"))

from ultralytics import YOLO
from p4_coco_submission_and_eval import CLASS_NAMES, generate_coco_predictions_and_eval


def main():
    out_dir = ROOT / "results_multiseeds_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = ROOT / "datasets" / "ecovision_balanced_sam2" / "data.yaml"
    test_imgs = ROOT / "datasets" / "ecovision_balanced" / "test" / "images"
    test_lbls = ROOT / "datasets" / "ecovision_balanced" / "test" / "labels"

    seed_records = []
    for sd in [0, 1, 2]:
        pt = ROOT / "runs" / "p3_coastal_fd2" / f"Coastal_FD2_seed{sd}" / "weights" / "best.pt"
        m = YOLO(str(pt), task="segment")
        v = m.val(data=str(data_yaml), split="test", imgsz=640, batch=4, workers=0, verbose=False)

        tmp_j = ROOT / "outputs" / f"_tmp_seed{sd}.json"
        p4 = generate_coco_predictions_and_eval(
            pt, test_imgs, tmp_j, labels_dir=test_lbls, mask_format="polygon", tta=False
        )
        tmp_j.unlink(missing_ok=True)
        (ROOT / "outputs" / f"_tmp_seed{sd}_metrics.json").unlink(missing_ok=True)

        rec = {
            "seed": sd,
            "checkpoint": str(pt.relative_to(ROOT)),
            "mask_mAP50_95": round(float(v.seg.map) * 100, 2),
            "mask_mAP50": round(float(v.seg.map50) * 100, 2),
            "box_mAP50_95": round(float(v.box.map) * 100, 2),
            "box_mAP50": round(float(v.box.map50) * 100, 2),
            "mIoU": p4["mIoU_percent"],
            "coco_pycocotools_polygon_mAP50_95": p4.get("coco_mask_mAP_50_95"),
            "per_class_mask_mAP50_95": {
                CLASS_NAMES[i]: round(float(v.seg.maps[i]) * 100, 2) for i in range(len(CLASS_NAMES))
            },
            "per_class_IoU": p4["per_class_IoU_percent"],
        }
        seed_records.append(rec)
        print(
            f"[3-Seeds] Seed {sd}: Mask mAP50-95={rec['mask_mAP50_95']}% | "
            f"mAP50={rec['mask_mAP50']}% | mIoU={rec['mIoU']}% | "
            f"COCO_polygon_mAP={rec['coco_pycocotools_polygon_mAP50_95']}%"
        )

    metrics_keys = ["mask_mAP50_95", "mask_mAP50", "box_mAP50_95", "box_mAP50", "mIoU"]
    summary_stats = {}
    for k in metrics_keys:
        arr = np.array([r[k] for r in seed_records], dtype=np.float64)
        summary_stats[k] = {
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std(ddof=1)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
        }

    per_cls_summary = {}
    for cname in CLASS_NAMES:
        arr_m = np.array([r["per_class_mask_mAP50_95"][cname] for r in seed_records])
        arr_i = np.array([r["per_class_IoU"][cname] for r in seed_records])
        per_cls_summary[cname] = {
            "mask_mAP50_95_mean": round(float(arr_m.mean()), 2),
            "mask_mAP50_95_std": round(float(arr_m.std(ddof=1)), 2),
            "IoU_mean": round(float(arr_i.mean()), 2),
            "IoU_std": round(float(arr_i.std(ddof=1)), 2),
        }

    full_json = {
        "team": "ECOVision 4.0",
        "challenge": "Coastal-FoundationSeg (Greenathon 1.0)",
        "method": "Coastal-FD² (SAM 2.1 + Stride-2 + DINOv2 ViT-S/14 Distillation -> YOLO11n-seg Student)",
        "num_seeds": 3,
        "seeds": [0, 1, 2],
        "test_split_images": 179,
        "test_split_instances": 360,
        "aggregate_statistics": summary_stats,
        "per_class_statistics": per_cls_summary,
        "individual_seed_runs": seed_records,
    }
    (out_dir / "ECOVision_4.0_3Seeds_Test_Results.json").write_text(
        json.dumps(full_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (out_dir / "ECOVision_4.0_3Seeds_Test_Results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = [
            "Run / Seed",
            "Mask_mAP50_95 (%)",
            "Mask_mAP50 (%)",
            "Box_mAP50_95 (%)",
            "mIoU (%)",
        ] + [f"{c}_Mask_mAP50_95" for c in CLASS_NAMES]
        w.writerow(header)
        for r in seed_records:
            w.writerow(
                [f"Seed_{r['seed']}", r["mask_mAP50_95"], r["mask_mAP50"], r["box_mAP50_95"], r["mIoU"]]
                + [r["per_class_mask_mAP50_95"][c] for c in CLASS_NAMES]
            )
        w.writerow(
            [
                "MEAN",
                summary_stats["mask_mAP50_95"]["mean"],
                summary_stats["mask_mAP50"]["mean"],
                summary_stats["box_mAP50_95"]["mean"],
                summary_stats["mIoU"]["mean"],
            ]
            + [per_cls_summary[c]["mask_mAP50_95_mean"] for c in CLASS_NAMES]
        )
        w.writerow(
            [
                "STD",
                summary_stats["mask_mAP50_95"]["std"],
                summary_stats["mask_mAP50"]["std"],
                summary_stats["box_mAP50_95"]["std"],
                summary_stats["mIoU"]["std"],
            ]
            + [per_cls_summary[c]["mask_mAP50_95_std"] for c in CLASS_NAMES]
        )

    print(f"[3-Seeds] Saved standalone CSV & JSON in {out_dir}")


if __name__ == "__main__":
    main()
