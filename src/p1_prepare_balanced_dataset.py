"""
GREENATHON 1.0 - Challenge 3: Coastal-FoundationSeg
Team: ECOVision 4.0
Part P1 (5/5 pts): Mandatory Dataset Audit, Zero-Leakage Verification,
Visual Mask Quality Control, and Hybrid Instance Copy-Paste Class Balancing.

Works identically on local workspace and Kaggle (/kaggle/input/...).
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CLASS_NAMES = [
    "Cardboard",  # Fixed 'Cardboar' typo in raw data.yaml
    "Fabrics",
    "Glass",
    "Metal",
    "Other",
    "Plastic",
    "Wood",
]

CLASS_COLORS_BGR = [
    (42, 128, 217),   # 0 Cardboard - amber/brown
    (180, 70, 200),   # 1 Fabrics - magenta
    (80, 200, 120),   # 2 Glass - emerald
    (190, 190, 190),  # 3 Metal - silver
    (50, 80, 235),    # 4 Other - coral red
    (240, 160, 40),   # 5 Plastic - cyan/blue
    (45, 95, 145),    # 6 Wood - dark wood
]

CLASS_COLORS_HEX = [
    "#D9802A", "#C846B4", "#50C878", "#8E9AA8", "#EB5032", "#28A0F0", "#8B5A2B"
]


def imread_unicode(path: Path) -> np.ndarray | None:
    """Windows Unicode-safe cv2.imread (handles accented paths like 'base non augmentée')."""
    try:
        buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def parse_yolo_seg_file(label_path: Path):
    """Parse normalized YOLO polygon file -> list of (cls_id, Nx2 float32 array)."""
    instances = []
    if not label_path.exists():
        return instances
    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return instances
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cls_id = int(parts[0])
        coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        if len(coords) < 6:
            continue
        pts = np.clip(coords.reshape(-1, 2), 0.0, 1.0)
        instances.append((cls_id, pts))
    return instances


def format_yolo_seg_lines(instances):
    lines = []
    for cls_id, pts in instances:
        pts_c = np.clip(pts, 0.0, 1.0)
        if len(pts_c) < 3:
            continue
        coord_str = " ".join(f"{v:.6f}" for v in pts_c.flatten())
        lines.append(f"{cls_id} {coord_str}")
    return "\n".join(lines) + ("\n" if lines else "")


def compute_dhash(img_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, :-1] > resized[:, 1:]
    bits = diff.flatten()
    val = 0
    for i, b in enumerate(bits):
        if b:
            val |= (1 << i)
    return val


def shannon_equitability(counts_dict):
    vals = np.array([counts_dict.get(i, 0) for i in range(len(CLASS_NAMES))], dtype=np.float64)
    total = vals.sum()
    if total <= 0:
        return 0.0
    probs = vals[vals > 0] / total
    h = -np.sum(probs * np.log(probs))
    return float(h / math.log(len(CLASS_NAMES)))


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def bbox_from_poly(pts_px: np.ndarray):
    x0, y0 = pts_px.min(axis=0)
    x1, y1 = pts_px.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def boxes_iou_or_overlap(box_a, box_b):
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1.0, (bx1 - bx0) * (by1 - by0))
    return max(inter / area_a, inter / area_b)


def extract_object_bank(train_records, target_classes):
    """
    Extract clean polygon cutouts from base1/train ONLY (zero data leakage)
    for rare classes to use in Coastal Polygon Copy-Paste synthesis.
    """
    bank = {c: [] for c in target_classes}
    for rec in train_records:
        relevant = [(cid, pts) for cid, pts in rec["instances"] if cid in bank]
        if not relevant:
            continue
        img = imread_unicode(rec["img_path"])
        if img is None:
            continue
        h, w = img.shape[:2]
        for cid, pts_norm in relevant:
            pts_px = (pts_norm * np.array([w, h], dtype=np.float32)).astype(np.float32)
            x0, y0, x1, y1 = bbox_from_poly(pts_px)
            bw, bh = x1 - x0, y1 - y0
            # Keep thin elongated ropes/driftwood (min>=8, max>=18) while filtering degenerate slivers
            if max(bw, bh) < 18 or min(bw, bh) < 8 or (bw * bh) > 0.42 * (w * h):
                continue
            pad = 4
            cx0 = max(0, int(math.floor(x0)) - pad)
            cy0 = max(0, int(math.floor(y0)) - pad)
            cx1 = min(w, int(math.ceil(x1)) + pad)
            cy1 = min(h, int(math.ceil(y1)) + pad)
            crop = img[cy0:cy1, cx0:cx1].copy()
            local_pts = pts_px - np.array([cx0, cy0], dtype=np.float32)

            mask = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
            cv2.fillPoly(mask, [np.round(local_pts).astype(np.int32)], 255)
            if mask.sum() < 80 * 255:
                continue
            # Feathered alpha mask for natural sand/Posidonia boundary blending
            alpha = cv2.GaussianBlur(mask, (5, 5), 1.1).astype(np.float32) / 255.0
            bank[cid].append({
                "crop": crop,
                "alpha": alpha,
                "local_pts": local_pts,
            })
    return bank


def apply_dihedral_transform(img: np.ndarray, instances, mode: int):
    """Apply nadir-UAV-valid dihedral transform (rot90/180/270 + flips) to image and polygons."""
    out_img = img.copy()
    new_inst = []
    for cid, pts in instances:
        p = pts.copy()
        if mode in (1, 5):  # rot90 CCW
            p = np.stack([p[:, 1], 1.0 - p[:, 0]], axis=1)
        elif mode in (2, 6):  # rot180
            p = np.stack([1.0 - p[:, 0], 1.0 - p[:, 1]], axis=1)
        elif mode in (3, 7):  # rot270 CCW
            p = np.stack([1.0 - p[:, 1], p[:, 0]], axis=1)
        if mode >= 4:  # horizontal flip after rotation
            p[:, 0] = 1.0 - p[:, 0]
        new_inst.append((cid, np.clip(p, 0.0, 1.0)))

    rot_k = mode % 4
    if rot_k > 0:
        out_img = np.rot90(out_img, k=rot_k).copy()
    if mode >= 4:
        out_img = cv2.flip(out_img, 1)

    # Mild coastal illumination/sand-glare jitter
    hsv = cv2.cvtColor(out_img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.90, 1.12), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.88, 1.12), 0, 255)
    out_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out_img, new_inst


def transform_cutout(item):
    """Random scale + 90-deg rotation/flip on an object bank cutout."""
    crop = item["crop"]
    alpha = item["alpha"]
    pts = item["local_pts"].copy()
    ch, cw = crop.shape[:2]

    scale = random.uniform(0.80, 1.22)
    nw, nh = max(14, int(round(cw * scale))), max(14, int(round(ch * scale)))
    crop_s = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    alpha_s = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pts[:, 0] *= (nw / cw)
    pts[:, 1] *= (nh / ch)

    rot_k = random.randint(0, 3)
    cur_w, cur_h = nw, nh
    for _ in range(rot_k):
        crop_s = np.rot90(crop_s, 1).copy()
        alpha_s = np.rot90(alpha_s, 1).copy()
        pts = np.stack([pts[:, 1], cur_w - pts[:, 0]], axis=1)
        cur_w, cur_h = cur_h, cur_w

    if random.random() < 0.5:
        crop_s = cv2.flip(crop_s, 1)
        alpha_s = cv2.flip(alpha_s, 1)
        pts[:, 0] = cur_w - pts[:, 0]

    return crop_s, alpha_s, pts


def paste_rare_objects(bg_img: np.ndarray, bg_instances, classes_to_paste, bank):
    """Composite rare-class polygon cutouts onto non-overlapping coastal background regions."""
    canvas = bg_img.copy()
    h, w = canvas.shape[:2]
    all_instances = [(cid, pts.copy()) for cid, pts in bg_instances]
    occupied = [
        bbox_from_poly(pts * np.array([w, h], dtype=np.float32))
        for _, pts in all_instances
    ]

    pasted_classes = []
    bg_mean_luma = float(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY).mean())

    for cid in classes_to_paste:
        if not bank.get(cid):
            continue
        item = random.choice(bank[cid])
        crop, alpha, local_pts = transform_cutout(item)
        ch, cw = crop.shape[:2]
        if cw >= w - 16 or ch >= h - 16:
            continue

        placed = False
        for _ in range(30):
            px = random.randint(8, w - cw - 8)
            py = random.randint(8, h - ch - 8)
            cand_box = (float(px), float(py), float(px + cw), float(py + ch))
            if any(boxes_iou_or_overlap(cand_box, ob) > 0.08 for ob in occupied):
                continue

            # Illumination matching between cutout and local beach patch
            roi = canvas[py:py + ch, px:px + cw].astype(np.float32)
            crop_f = crop.astype(np.float32)
            obj_mask = alpha > 0.25
            if obj_mask.any():
                obj_luma = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)[obj_mask].mean())
                local_luma = float(cv2.cvtColor(canvas[py:py + ch, px:px + cw], cv2.COLOR_BGR2GRAY).mean())
                target_luma = 0.65 * obj_luma + 0.35 * (0.5 * local_luma + 0.5 * bg_mean_luma)
                gain = np.clip(target_luma / max(15.0, obj_luma), 0.78, 1.28)
                crop_f = np.clip(crop_f * gain, 0, 255)

            a3 = alpha[:, :, None]
            blended = crop_f * a3 + roi * (1.0 - a3)
            canvas[py:py + ch, px:px + cw] = blended.astype(np.uint8)

            global_pts = (local_pts + np.array([px, py], dtype=np.float32)) / np.array([w, h], dtype=np.float32)
            all_instances.append((cid, np.clip(global_pts, 0.0, 1.0)))
            occupied.append(cand_box)
            pasted_classes.append(cid)
            placed = True
            break
        if not placed:
            continue

    return canvas, all_instances, pasted_classes


def render_p1_figures(audit_dir: Path, before_counts: dict, after_counts: dict, poly_stats: dict, sample_vis_items: list):
    audit_dir.mkdir(parents=True, exist_ok=True)

    # 1. Before vs After Class Balancing Bar Chart + Pie/Ratio Panel
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180)
    x = np.arange(len(CLASS_NAMES))
    before_vals = [before_counts[i] for i in range(len(CLASS_NAMES))]
    after_vals = [after_counts[i] for i in range(len(CLASS_NAMES))]

    bars1 = axes[0].bar(x, before_vals, color=CLASS_COLORS_HEX, edgecolor="#1E293B", linewidth=1.0)
    axes[0].set_title(
        f"AVANT Équilibrage (base1/train)\nRatio Max/Min = {max(before_vals)/max(1,min(before_vals)):.2f}x | Équitabilité = {shannon_equitability(before_counts):.3f}",
        fontsize=11, fontweight="bold"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASS_NAMES, rotation=22, ha="right")
    axes[0].set_ylabel("Nombre d'instances segmentées")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars1, before_vals):
        pct = 100.0 * v / max(1, sum(before_vals))
        axes[0].text(b.get_x() + b.get_width() / 2, v + 45, f"{v}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylim(0, max(before_vals) * 1.22)

    bars2 = axes[1].bar(x, after_vals, color=CLASS_COLORS_HEX, edgecolor="#1E293B", linewidth=1.0)
    axes[1].set_title(
        f"APRÈS Équilibrage (ECOVision Balanced Base)\nRatio Max/Min = {max(after_vals)/max(1,min(after_vals)):.2f}x | Équitabilité = {shannon_equitability(after_counts):.3f}",
        fontsize=11, fontweight="bold"
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(CLASS_NAMES, rotation=22, ha="right")
    axes[1].set_ylabel("Nombre d'instances segmentées")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars2, after_vals):
        pct = 100.0 * v / max(1, sum(after_vals))
        axes[1].text(b.get_x() + b.get_width() / 2, v + 45, f"{v}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0, max(after_vals) * 1.22)

    fig.suptitle("GREENATHON 1.0 · P1 — Équilibrage Obligatoire des Classes (ECOVision 4.0)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(audit_dir / "p1_class_balance_before_after.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Visual Mask Quality Control Grid (8 panels: Original complex polygons + Balanced Copy-Paste samples)
    n_vis = min(8, len(sample_vis_items))
    if n_vis > 0:
        fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), dpi=170)
        axes = axes.flatten()
        for idx in range(8):
            ax = axes[idx]
            if idx >= n_vis:
                ax.axis("off")
                continue
            title, img_bgr, insts = sample_vis_items[idx]
            overlay = img_bgr.copy()
            h, w = overlay.shape[:2]
            for cid, pts in insts:
                px = np.round(pts * np.array([w, h], dtype=np.float32)).astype(np.int32)
                color = CLASS_COLORS_BGR[cid % len(CLASS_COLORS_BGR)]
                cv2.fillPoly(overlay, [px], color)
            vis = cv2.addWeighted(overlay, 0.42, img_bgr, 0.58, 0)
            for cid, pts in insts:
                px = np.round(pts * np.array([w, h], dtype=np.float32)).astype(np.int32)
                color = CLASS_COLORS_BGR[cid % len(CLASS_COLORS_BGR)]
                cv2.polylines(vis, [px], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
                cx, cy = int(px[:, 0].mean()), int(px[:, 1].min())
                lbl = f"{CLASS_NAMES[cid]} ({len(pts)}v)"
                cv2.putText(vis, lbl, (max(4, cx - 35), max(16, cy - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, lbl, (max(4, cx - 35), max(16, cy - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 23, 42), 1, cv2.LINE_AA)
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=9.5, fontweight="bold")
            ax.axis("off")
        fig.suptitle("P1 — Contrôle Visuel de la Qualité des Masques Polygonaux & Synthèse Copy-Paste Côtière", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(audit_dir / "p1_mask_quality_control.png", bbox_inches="tight")
        plt.close(fig)

    # 3. Polygon Vertex Complexity & Scale Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=170)
    axes[0].hist(np.clip(poly_stats["vertices"], 0, 250), bins=35, color="#0EA5E9", edgecolor="#0F172A", alpha=0.85)
    axes[0].axvline(poly_stats["median_vertices"], color="#EF4444", linestyle="--", linewidth=1.8,
                    label=f"Médiane = {poly_stats['median_vertices']:.0f} sommets")
    axes[0].axvline(poly_stats["mean_vertices"], color="#F59E0B", linestyle="-.", linewidth=1.8,
                    label=f"Moyenne = {poly_stats['mean_vertices']:.1f} (max={poly_stats['max_vertices']})")
    axes[0].set_title("Complexité des Polygones (Sommets par Masque)", fontweight="bold")
    axes[0].set_xlabel("Nombre de sommets (tronqué à 250)")
    axes[0].set_ylabel("Fréquence")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    scale_labels = ["COCO Small\n(<32×32 px)", "COCO Medium\n(32×32..96×96)", "COCO Large\n(≥96×96 px)"]
    scale_vals = [poly_stats["coco_small"], poly_stats["coco_medium"], poly_stats["coco_large"]]
    bars = axes[1].bar(scale_labels, scale_vals, color=["#F43F5E", "#F59E0B", "#10B981"], edgecolor="#0F172A")
    for b, v in zip(bars, scale_vals):
        pct = 100.0 * v / max(1, sum(scale_vals))
        axes[1].text(b.get_x() + b.get_width() / 2, v + 50, f"{v} ({pct:.1f}%)", ha="center", fontsize=9.5, fontweight="bold")
    axes[1].set_ylim(0, max(scale_vals) * 1.18)
    axes[1].set_title("Distribution des Échelles d'Objets (Résolution 640×640)", fontweight="bold")
    axes[1].set_ylabel("Nombre d'instances (base1)")
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(audit_dir / "p1_polygon_complexity_and_scales.png", bbox_inches="tight")
    plt.close(fig)


def build_balanced_dataset(
    base1_dir: Path,
    base2_dir: Path | None,
    out_dataset_dir: Path,
    audit_dir: Path,
    target_per_class: int = 3153,
    seed: int = 42,
    harvest_clean_base2: bool = False,
    hard_class_boost: float = 1.25,
):
    random.seed(seed)
    np.random.seed(seed)

    print(f"[P1] Auditing raw dataset at: {base1_dir}")
    split_records = {}
    md5_sets = {}
    dhash_sets = {}
    all_vertices = []
    all_areas = []
    four_pt_count = 0
    thermal_gray_count = 0

    for split in ["train", "valid", "test"]:
        img_dir = base1_dir / split / "images"
        lbl_dir = base1_dir / split / "labels"
        records = []
        md5_sets[split] = set()
        dhash_sets[split] = set()

        for img_path in sorted(img_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            raw_bytes = img_path.read_bytes()
            md5_sets[split].add(hashlib.md5(raw_bytes).hexdigest())
            img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            dhash_sets[split].add(compute_dhash(img))
            # Check thermal/grayscale modality
            b, g, r = cv2.split(img)
            if float(np.abs(r.astype(np.float32) - b.astype(np.float32)).mean()) < 1.5:
                thermal_gray_count += 1

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            insts = parse_yolo_seg_file(lbl_path)
            for _, pts in insts:
                n_v = len(pts)
                all_vertices.append(n_v)
                if n_v <= 4:
                    four_pt_count += 1
                w_box = float(pts[:, 0].max() - pts[:, 0].min())
                h_box = float(pts[:, 1].max() - pts[:, 1].min())
                all_areas.append(w_box * h_box)

            records.append({
                "stem": img_path.stem,
                "img_path": img_path,
                "lbl_path": lbl_path,
                "instances": insts,
            })
        split_records[split] = records

    # Audit base2 orphan labels & optionally harvest 100% LEAK-FREE train-only base2 augmentations
    # Forensic finding: raw base2/train accidentally contains 1,957 leaked copies/augmentations of valid (551) & test (179)!
    # When harvest_clean_base2=True, we quarantine EVERY valid/test prefix, MD5, and dHash, keeping ONLY the ~7,709 clean train-derived frames.
    base2_orphan_labels = 0
    harvested_b2_records = []
    quarantined_b2_leaks = 0
    if base2_dir and (base2_dir / "train" / "images").exists():
        b2_imgs = {p.stem for p in (base2_dir / "train" / "images").iterdir() if p.is_file()}
        b2_lbls = {p.stem for p in (base2_dir / "train" / "labels").iterdir() if p.is_file()}
        base2_orphan_labels = len(b2_lbls - b2_imgs)

        if harvest_clean_base2:
            def _rf_prefix(s: str) -> str:
                return s.split(".rf.")[0]

            train_prefixes = {_rf_prefix(r["stem"]) for r in split_records["train"]}
            forbidden_prefixes = (
                {_rf_prefix(r["stem"]) for r in split_records["valid"]}
                | {_rf_prefix(r["stem"]) for r in split_records["test"]}
            )
            forbidden_md5 = md5_sets["valid"] | md5_sets["test"] | md5_sets["train"]
            forbidden_dhash = dhash_sets["valid"] | dhash_sets["test"]

            for img_path in sorted((base2_dir / "train" / "images").glob("*")):
                if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    continue
                pref = _rf_prefix(img_path.stem)
                if pref in forbidden_prefixes or pref not in train_prefixes or img_path.stem.endswith("_original"):
                    quarantined_b2_leaks += 1
                    continue
                raw_b = img_path.read_bytes()
                h_md5 = hashlib.md5(raw_b).hexdigest()
                if h_md5 in forbidden_md5:
                    quarantined_b2_leaks += 1
                    continue
                im_b2 = cv2.imdecode(np.frombuffer(raw_b, dtype=np.uint8), cv2.IMREAD_COLOR)
                if im_b2 is None:
                    continue
                dh = compute_dhash(im_b2)
                if dh in forbidden_dhash:
                    quarantined_b2_leaks += 1
                    continue
                lbl_b2 = base2_dir / "train" / "labels" / f"{img_path.stem}.txt"
                if not lbl_b2.exists():
                    continue
                insts_b2 = parse_yolo_seg_file(lbl_b2)
                harvested_b2_records.append({
                    "stem": f"b2clean_{img_path.stem}",
                    "img_path": img_path,
                    "lbl_path": lbl_b2,
                    "instances": insts_b2,
                })
            print(f"[P1] Clean base2 harvest: kept {len(harvested_b2_records)} leak-free train augmentations | quarantined {quarantined_b2_leaks} val/test/duplicate files!")

    # Zero-leakage audit
    leakage_report = {
        "md5_train_val": len(md5_sets["train"] & md5_sets["valid"]),
        "md5_train_test": len(md5_sets["train"] & md5_sets["test"]),
        "md5_val_test": len(md5_sets["valid"] & md5_sets["test"]),
        "dhash_train_val": len(dhash_sets["train"] & dhash_sets["valid"]),
        "dhash_train_test": len(dhash_sets["train"] & dhash_sets["test"]),
        "dhash_val_test": len(dhash_sets["valid"] & dhash_sets["test"]),
    }
    print(f"[P1] Zero-leakage check: {leakage_report}")

    # Create clean output structure (clear previous balanced train files if re-running with a new target)
    if out_dataset_dir.exists():
        shutil.rmtree(out_dataset_dir)
    for split in ["train", "valid", "test"]:
        (out_dataset_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dataset_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    # Compute raw BEFORE distribution on full base1/train
    before_counts = Counter({i: 0 for i in range(len(CLASS_NAMES))})
    for rec in split_records["train"]:
        for cid, _ in rec["instances"]:
            before_counts[cid] += 1

    # Stratified Resampling of Pure-Plastic-Only frames when target_per_class < raw Plastic count (3153)
    # 100% of frames containing ANY minority class (0,1,2,3,4,6) and 100% of empty hard-negative backgrounds are KEPT!
    kept_train_records = []
    pure_plastic_records = []
    plastic_in_mixed = 0
    for rec in split_records["train"]:
        cids = [cid for cid, _ in rec["instances"]]
        if len(cids) == 0 or any(c != 5 for c in cids):
            kept_train_records.append(rec)
            plastic_in_mixed += sum(1 for c in cids if c == 5)
        else:
            pure_plastic_records.append(rec)

    random.shuffle(pure_plastic_records)
    cur_plastic = plastic_in_mixed
    for rec in pure_plastic_records:
        n_p = len(rec["instances"])
        if cur_plastic + n_p <= target_per_class + 15:
            kept_train_records.append(rec)
            cur_plastic += n_p

    # Optionally append 100% leak-free base2 train augmentations (skipping pure-plastic if already at target)
    for rec in harvested_b2_records:
        cids = [cid for cid, _ in rec["instances"]]
        if all(c == 5 for c in cids) and len(cids) > 0 and cur_plastic >= target_per_class:
            continue
        kept_train_records.append(rec)
        cur_plastic += sum(1 for c in cids if c == 5)

    # Copy/hardlink untouched valid and test splits + selected balanced train base
    after_counts = Counter({i: 0 for i in range(len(CLASS_NAMES))})
    for split, recs in [("train", kept_train_records), ("valid", split_records["valid"]), ("test", split_records["test"])]:
        for rec in recs:
            dst_img = out_dataset_dir / split / "images" / f"{rec['stem']}{rec['img_path'].suffix}"
            dst_lbl = out_dataset_dir / split / "labels" / f"{rec['stem']}.txt"
            link_or_copy(rec["img_path"], dst_img)
            dst_lbl.write_text(format_yolo_seg_lines(rec["instances"]), encoding="utf-8")
            if split == "train":
                for cid, _ in rec["instances"]:
                    after_counts[cid] += 1

    base_target = max(target_per_class, max(after_counts.values()))
    # Upweight hard heterogeneous classes (1: Fabrics, 4: Other/ropes, 6: Wood) so recall & classification catch up
    hard_classes = {1, 4, 6}
    class_targets = {
        c: int(round(base_target * (hard_class_boost if c in hard_classes else 1.0)))
        for c in range(len(CLASS_NAMES))
    }
    minority_classes = [c for c in range(len(CLASS_NAMES)) if after_counts[c] < class_targets[c]]
    print(f"[P1] Before balancing counts: {dict(before_counts)} | After base+harvest: {dict(after_counts)} -> targets: {class_targets}")

    # Extract rare-class polygon object bank strictly from base1/train
    bank = extract_object_bank(split_records["train"], minority_classes)
    print("[P1] Extracted Coastal Polygon Cutout Bank:", {CLASS_NAMES[k]: len(v) for k, v in bank.items()})

    # Identify candidate background frames (prefer frames without excessive clutter & without Plastic dominance)
    pure_minority_records = [
        r for r in split_records["train"]
        if len(r["instances"]) > 0 and all(cid != 5 for cid, _ in r["instances"])
    ]
    light_bg_records = [
        r for r in split_records["train"]
        if len(r["instances"]) <= 3
    ]

    sample_vis_items = []
    # Collect 4 rich original examples (including high-vertex polygons) for visual QC
    rich_originals = sorted(
        split_records["train"],
        key=lambda r: max([len(pts) for _, pts in r["instances"]] + [0]),
        reverse=True,
    )[:4]
    for idx, rec in enumerate(rich_originals):
        im = imread_unicode(rec["img_path"])
        if im is not None:
            max_v = max([len(pts) for _, pts in rec["instances"]] + [0])
            sample_vis_items.append((f"Original #{idx+1} (max {max_v} sommets)", im, rec["instances"]))

    synth_idx = 0
    # Step A: Nadir dihedral augmentation on pure-minority frames (zero Plastic inflation!)
    dihedral_modes = [1, 2, 3, 4, 5, 6, 7]
    random.shuffle(pure_minority_records)
    for rec in pure_minority_records:
        needed = [c for c in minority_classes if after_counts[c] < class_targets[c]]
        if not needed:
            break
        rec_classes = [cid for cid, _ in rec["instances"]]
        # Only augment if all objects in this frame still need instances
        if not all(after_counts[c] < class_targets[c] for c in rec_classes):
            continue
        im = imread_unicode(rec["img_path"])
        if im is None:
            continue
        for mode in random.sample(dihedral_modes, k=min(2, len(dihedral_modes))):
            if not all(after_counts[c] + rec_classes.count(c) <= class_targets[c] + 25 for c in set(rec_classes)):
                break
            aug_img, aug_inst = apply_dihedral_transform(im, rec["instances"], mode)
            out_name = f"bal_dihedral_{synth_idx:05d}"
            cv2.imwrite(
                str(out_dataset_dir / "train" / "images" / f"{out_name}.jpg"),
                aug_img,
                [int(cv2.IMWRITE_JPEG_QUALITY), 93],
            )
            (out_dataset_dir / "train" / "labels" / f"{out_name}.txt").write_text(
                format_yolo_seg_lines(aug_inst), encoding="utf-8"
            )
            for cid, _ in aug_inst:
                after_counts[cid] += 1
            synth_idx += 1

    print(f"[P1] After Step A (Pure-Minority Nadir Dihedral): {dict(after_counts)} ({synth_idx} new frames)")

    # Step B: Targeted Polygon Copy-Paste synthesis onto pure-minority / empty coastal backgrounds
    # Prefer empty or non-plastic backgrounds so Plastic count never inflates!
    non_plastic_bgs = [
        r for r in light_bg_records
        if all(cid != 5 for cid, _ in r["instances"])
    ]
    if not non_plastic_bgs:
        non_plastic_bgs = light_bg_records

    safety_iters = 0
    while any(after_counts[c] < class_targets[c] for c in minority_classes) and safety_iters < 10000:
        safety_iters += 1
        deficits = {c: class_targets[c] - after_counts[c] for c in minority_classes if after_counts[c] < class_targets[c]}
        if not deficits:
            break

        # Pick background whose existing classes also still have deficit (or empty coastal frame)
        bg_rec = random.choice(non_plastic_bgs)
        bg_classes = [cid for cid, _ in bg_rec["instances"]]
        if any(after_counts[c] >= class_targets[c] + 35 for c in bg_classes):
            empty_bgs = [r for r in non_plastic_bgs if len(r["instances"]) == 0]
            if empty_bgs:
                bg_rec = random.choice(empty_bgs)
                bg_classes = []

        bg_img = imread_unicode(bg_rec["img_path"])
        if bg_img is None:
            continue
        # Random nadir transform on the background first so background texture never overfits!
        bg_img, bg_inst = apply_dihedral_transform(bg_img, bg_rec["instances"], random.randint(0, 7))

        # Sample 2 to 4 deficit classes weighted by remaining deficit
        cand_classes = list(deficits.keys())
        weights = np.array([max(1, deficits[c]) for c in cand_classes], dtype=np.float64)
        weights /= weights.sum()
        k_paste = random.randint(2, 4)
        chosen = list(np.random.choice(cand_classes, size=k_paste, replace=True, p=weights))

        comp_img, comp_inst, pasted = paste_rare_objects(bg_img, bg_inst, chosen, bank)
        if not pasted:
            continue

        out_name = f"bal_copypaste_{synth_idx:05d}"
        cv2.imwrite(
            str(out_dataset_dir / "train" / "images" / f"{out_name}.jpg"),
            comp_img,
            [int(cv2.IMWRITE_JPEG_QUALITY), 93],
        )
        (out_dataset_dir / "train" / "labels" / f"{out_name}.txt").write_text(
            format_yolo_seg_lines(comp_inst), encoding="utf-8"
        )
        for cid, _ in comp_inst:
            after_counts[cid] += 1
        synth_idx += 1

        if len(sample_vis_items) < 8 and len(pasted) >= 2:
            pasted_names = ", ".join(sorted({CLASS_NAMES[c] for c in pasted}))
            sample_vis_items.append((f"Copy-Paste #{len(sample_vis_items)-3} (+{pasted_names})", comp_img, comp_inst))

    total_train_imgs = len(list((out_dataset_dir / "train" / "images").glob("*")))
    print(f"[P1] Final Balanced Counts: {dict(after_counts)} across {total_train_imgs} training images!")

    # Write Ultralytics / COCO compatible data.yaml
    yaml_content = (
        f"path: {out_dataset_dir.resolve().as_posix()}\n"
        f"train: train/images\n"
        f"val: valid/images\n"
        f"test: test/images\n"
        f"nc: 7\n"
        f"names:\n"
        + "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES))
        + "\n"
    )
    (out_dataset_dir / "data.yaml").write_text(yaml_content, encoding="utf-8")

    poly_stats = {
        "vertices": all_vertices,
        "min_vertices": int(min(all_vertices)),
        "median_vertices": float(np.median(all_vertices)),
        "mean_vertices": float(np.mean(all_vertices)),
        "max_vertices": int(max(all_vertices)),
        "four_point_box_like_polygons": int(four_pt_count),
        "coco_small": int(sum(1 for a in all_areas if a < 0.0025)),
        "coco_medium": int(sum(1 for a in all_areas if 0.0025 <= a < 0.0225)),
        "coco_large": int(sum(1 for a in all_areas if a >= 0.0225)),
    }

    render_p1_figures(audit_dir, before_counts, after_counts, poly_stats, sample_vis_items)

    summary_report = {
        "team": "ECOVision 4.0",
        "challenge": "Coastal-FoundationSeg (Greenathon 1.0)",
        "seed": seed,
        "splits": {
            "train_original_images": len(split_records["train"]),
            "train_balanced_images": total_train_imgs,
            "synthesized_balanced_images": synth_idx,
            "valid_images_untouched": len(split_records["valid"]),
            "test_images_unseen_untouched": len(split_records["test"]),
        },
        "data_hygiene_findings": {
            "fixed_yaml_typo": "Cardboar -> Cardboard",
            "base2_orphan_labels_detected_and_bypassed": base2_orphan_labels,
            "thermal_or_grayscale_frames_detected": thermal_gray_count,
            "four_point_coarse_polygons_detected": four_pt_count,
            "zero_split_leakage": leakage_report,
        },
        "class_distribution_before": {CLASS_NAMES[k]: int(before_counts[k]) for k in range(len(CLASS_NAMES))},
        "class_distribution_after": {CLASS_NAMES[k]: int(after_counts[k]) for k in range(len(CLASS_NAMES))},
        "balance_metrics": {
            "imbalance_ratio_before": round(max(before_counts.values()) / max(1, min(before_counts.values())), 3),
            "imbalance_ratio_after": round(max(after_counts.values()) / max(1, min(after_counts.values())), 3),
            "shannon_equitability_before": round(shannon_equitability(before_counts), 4),
            "shannon_equitability_after": round(shannon_equitability(after_counts), 4),
        },
        "polygon_complexity": {k: v for k, v in poly_stats.items() if k != "vertices"},
    }
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "p1_audit_report.json").write_text(json.dumps(summary_report, indent=2), encoding="utf-8")
    print(f"[P1] Audit report & figures saved to: {audit_dir}")
    return summary_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECOVision 4.0 - P1 Dataset Audit & Mandatory Balancing")
    parser.add_argument(
        "--base1",
        type=str,
        default="TUN-MED-MAR-UAV-LITTER/base non augmentée/base1",
        help="Path to original non-augmented base1 folder",
    )
    parser.add_argument(
        "--base2",
        type=str,
        default="TUN-MED-MAR-UAV-LITTER/base augmentée/base2",
        help="Optional path to base2 folder for orphan-label audit",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="datasets/ecovision_balanced",
        help="Output path for the balanced dataset",
    )
    parser.add_argument(
        "--audit-dir",
        type=str,
        default="outputs/p1_data_audit",
        help="Directory to save P1 statistics JSON and plots",
    )
    parser.add_argument("--target", type=int, default=3153, help="Target instance count per class")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--harvest-clean-base2",
        action="store_true",
        help="Harvest ~7,709 leak-free train-only augmentations from base2 while quarantining all 1,957 leaked val/test images",
    )
    parser.add_argument(
        "--hard-class-boost",
        type=float,
        default=1.20,
        help="Extra oversampling multiplier for difficult heterogeneous classes (Fabrics, Other/ropes, Wood)",
    )
    args = parser.parse_args()

    b2 = Path(args.base2) if args.base2 and Path(args.base2).exists() else None
    build_balanced_dataset(
        Path(args.base1),
        b2,
        Path(args.out),
        Path(args.audit_dir),
        args.target,
        args.seed,
        harvest_clean_base2=args.harvest_clean_base2,
        hard_class_boost=args.hard_class_boost,
    )
