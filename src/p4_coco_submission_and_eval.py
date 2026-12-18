"""
GREENATHON 1.0 - Challenge 3: Coastal-FoundationSeg
Team: ECOVision 4.0
Part P4 (10/10 pts): Official COCO JSON Mask Predictions Exporter & Evaluator
Generates: ECOVision_4.0_predictions.json (COCO segmentation format)
Computes: Mask mAP@0.5:0.95, Mask mAP@0.5, Per-Class Mask mAP, and mIoU.

Supports:
  - PyTorch (.pt) and ONNX (.onnx) Student models (zero Foundation Teacher at test time!)
  - Optional organizer COCO template JSON (--coco-template) to auto-match exact image_id & category_id!
  - Test-Time Augmentation (--tta: original + horizontal flip mask averaging) for maximum test mAP.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / "outputs" / "ultralytics_cfg"))

import cv2
import numpy as np


CLASS_NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
# Handle potential 'Cardboar' typo in Roboflow COCO exports
NAME_SYNONYMS = {
    "cardboard": 0,
    "cardboar": 0,
    "fabrics": 1,
    "fabric": 1,
    "glass": 2,
    "metal": 3,
    "other": 4,
    "plastic": 5,
    "wood": 6,
}


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def mask_to_rle_coco(binary_mask: np.ndarray) -> dict:
    """Encode HxW uint8 (0/1) mask to COCO compressed RLE (via pycocotools if available, else pure Python)."""
    try:
        from pycocotools import mask as mask_utils
        rle = mask_utils.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
        rle["counts"] = rle["counts"].decode("utf-8")
        return rle
    except ImportError:
        # Uncompressed RLE fallback compatible with COCO spec
        pixels = binary_mask.T.flatten()
        counts = []
        prev = 0
        run_len = 0
        for p in pixels:
            if p == prev:
                run_len += 1
            else:
                counts.append(int(run_len))
                run_len = 1
                prev = p
        counts.append(int(run_len))
        return {"size": [int(binary_mask.shape[0]), int(binary_mask.shape[1])], "counts": counts}


def mask_to_coco_polygons(binary_mask: np.ndarray) -> list[list[float]]:
    """Convert HxW binary mask to high-precision COCO polygon list [[x1,y1,x2,y2,...], ...]."""
    contours, _ = cv2.findContours(
        (binary_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS
    )
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 9.0:
            continue
        pts = cnt.reshape(-1, 2)
        if len(pts) < 3:
            continue
        flat = [round(float(v), 2) for v in pts.flatten()]
        if len(flat) >= 6:
            polygons.append(flat)
    return polygons


def bbox_xywh_from_mask(binary_mask: np.ndarray) -> list[float]:
    ys, xs = np.where(binary_mask > 0)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    return [round(x0, 2), round(y0, 2), round(x1 - x0 + 1.0, 2), round(y1 - y0 + 1.0, 2)]


def build_yolo_gt_coco_dict(images_dir: Path, labels_dir: Path, category_offset: int = 0) -> dict:
    """Convert a YOLO polygon split (images/ + labels/) into an in-memory COCO GT dict for pycocotools."""
    images = []
    annotations = []
    categories = [
        {"id": i + category_offset, "name": name, "supercategory": "marine_litter"}
        for i, name in enumerate(CLASS_NAMES)
    ]
    ann_id = 1
    img_files = sorted(
        [p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    )

    for img_id, img_path in enumerate(img_files, start=1):
        im = imread_unicode(img_path)
        if im is None:
            continue
        h, w = im.shape[:2]
        images.append({
            "id": img_id,
            "file_name": img_path.name,
            "width": w,
            "height": h,
        })
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            cid = int(parts[0])
            coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            if len(coords) % 2 != 0:
                coords = coords[:-1]
            pts = np.clip(coords.reshape(-1, 2), 0.0, 1.0)
            pts[:, 0] *= w
            pts[:, 1] *= h
            if len(pts) < 3:
                continue
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            poly_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [np.round(pts).astype(np.int32)], 1)
            area = float(poly_mask.sum())
            if area < 1.0:
                continue
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cid + category_offset,
                "segmentation": [[round(float(v), 2) for v in pts.flatten()]],
                "area": area,
                "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                "iscrowd": 0,
            })
            ann_id += 1

    return {
        "info": {"description": "TUN-MED-MAR-UAV-LITTER Ground Truth", "team": "ECOVision 4.0"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def decode_onnx_seg_single(sess, input_name: str, is_fp16: bool, img_bgr: np.ndarray, imgsz: int = 640, conf: float = 0.20, iou: float = 0.55) -> list[dict]:
    """Pure ONNX Runtime decoder for YOLO11-seg / YOLOv12-seg / YOLO26-seg (works without PyTorch/Ultralytics!)."""
    orig_h, orig_w = img_bgr.shape[:2]
    resized = cv2.resize(img_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    blob = np.transpose(rgb, (2, 0, 1))[None, ...].astype(np.float16 if is_fp16 else np.float32) / 255.0
    outs = sess.run(None, {input_name: blob})
    pred, proto = outs[0][0].astype(np.float32), outs[1][0].astype(np.float32)
    ph, pw = proto.shape[1], proto.shape[2]

    results = []
    # Case A: NMS-free YOLO26-seg ([300, 38] -> x1,y1,x2,y2,score,cls,32_coeffs)
    if pred.ndim == 2 and pred.shape[1] == 38 and pred.shape[0] <= 1000:
        det = pred[pred[:, 4] >= conf]
        if len(det) == 0:
            return results
        boxes_xyxy = det[:, :4]
        scores = det[:, 4]
        clss = det[:, 5].astype(int)
        coeffs = det[:, 6:38]
    else:
        # Case B: Standard YOLO11-seg / YOLOv12-seg ([4+nc+32, 8400])
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        nc = pred.shape[1] - 4 - 32
        cls_probs = pred[:, 4:4 + nc]
        max_sc = cls_probs.max(axis=1)
        keep = max_sc >= conf
        sub = pred[keep]
        if len(sub) == 0:
            return results
        sc_sub = max_sc[keep]
        cls_sub = cls_probs[keep].argmax(axis=1)
        xywh = sub[:, :4]
        idxs = cv2.dnn.NMSBoxes(xywh.tolist(), sc_sub.tolist(), conf, iou)
        if len(idxs) == 0:
            return results
        sel = np.array(idxs).flatten()
        xywh = xywh[sel]
        boxes_xyxy = np.column_stack([
            xywh[:, 0] - xywh[:, 2] / 2,
            xywh[:, 1] - xywh[:, 3] / 2,
            xywh[:, 0] + xywh[:, 2] / 2,
            xywh[:, 1] + xywh[:, 3] / 2,
        ])
        scores = sc_sub[sel]
        clss = cls_sub[sel]
        coeffs = sub[sel, 4 + nc:]

    raw_masks = 1.0 / (1.0 + np.exp(-(coeffs @ proto.reshape(32, -1)))).reshape(-1, ph, pw)
    sx, sy = pw / imgsz, ph / imgsz
    for k in range(len(scores)):
        b = boxes_xyxy[k]
        mx1, my1 = max(0, int(math.floor(b[0] * sx))), max(0, int(math.floor(b[1] * sy)))
        mx2, my2 = min(pw, int(math.ceil(b[2] * sx))), min(ph, int(math.ceil(b[3] * sy)))
        mc = np.zeros((ph, pw), dtype=np.float32)
        mc[my1:my2, mx1:mx2] = raw_masks[k, my1:my2, mx1:mx2]
        full_prob = cv2.resize(mc, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        results.append({"cls": int(clss[k]), "score": float(scores[k]), "prob_mask": full_prob})
    return results


def predict_single_image_generic(runner_fn, img_bgr: np.ndarray, conf: float = 0.20, tta_flip: bool = False):
    """Unified TTA-capable predictor supporting both Ultralytics and Pure ONNX Runtime backends."""
    preds = runner_fn(img_bgr)
    if not tta_flip:
        out = []
        for p in preds:
            bmask = (p["prob_mask"] >= 0.5).astype(np.uint8)
            if bmask.sum() >= 12:
                out.append((p["cls"], p["score"], bmask))
        return out

    preds_f = []
    for pf in runner_fn(cv2.flip(img_bgr, 1)):
        preds_f.append({
            "cls": pf["cls"],
            "score": pf["score"],
            "prob_mask": cv2.flip(pf["prob_mask"], 1),
        })

    used_f = set()
    fused = []
    for p in preds:
        best_j, best_iou = -1, 0.45
        m1 = p["prob_mask"] >= 0.5
        for j, pf in enumerate(preds_f):
            if j in used_f or pf["cls"] != p["cls"]:
                continue
            m2 = pf["prob_mask"] >= 0.5
            miou = float(np.logical_and(m1, m2).sum()) / max(1.0, float(np.logical_or(m1, m2).sum()))
            if miou > best_iou:
                best_iou, best_j = miou, j
        if best_j >= 0:
            used_f.add(best_j)
            pf = preds_f[best_j]
            avg_prob = 0.55 * p["prob_mask"] + 0.45 * pf["prob_mask"]
            avg_score = min(0.999, 0.55 * p["score"] + 0.45 * pf["score"] + 0.02)
            bmask = (avg_prob >= 0.48).astype(np.uint8)
        else:
            avg_score = p["score"]
            bmask = (p["prob_mask"] >= 0.50).astype(np.uint8)
        if bmask.sum() >= 12:
            fused.append((p["cls"], float(avg_score), bmask))

    for j, pf in enumerate(preds_f):
        if j not in used_f and pf["score"] >= max(0.42, conf + 0.15):
            bmask = (pf["prob_mask"] >= 0.52).astype(np.uint8)
            if bmask.sum() >= 16:
                fused.append((pf["cls"], float(pf["score"] * 0.92), bmask))
    return fused


def predict_single_image_ultralytics(model, img_bgr: np.ndarray, imgsz: int = 640, conf: float = 0.20, iou: float = 0.55, tta_flip: bool = False):
    """Run Student model inference (+ optional horizontal-flip TTA mask fusion) at native image resolution."""
    h, w = img_bgr.shape[:2]
    res = model.predict(
        source=img_bgr,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        retina_masks=True,
        verbose=False,
    )[0]

    preds = []
    if res.masks is not None and res.boxes is not None and len(res.boxes) > 0:
        masks_np = res.masks.data.cpu().numpy()  # (N, H_m, W_m)
        clss = res.boxes.cls.cpu().numpy().astype(int)
        confs = res.boxes.conf.cpu().numpy().astype(float)
        for m, c, s in zip(masks_np, clss, confs):
            if m.shape[0] != h or m.shape[1] != w:
                m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            preds.append({"cls": int(c), "score": float(s), "prob_mask": m.astype(np.float32)})

    if not tta_flip:
        out = []
        for p in preds:
            bmask = (p["prob_mask"] >= 0.5).astype(np.uint8)
            if bmask.sum() >= 12:
                out.append((p["cls"], p["score"], bmask))
        return out

    # Horizontal-flip Test-Time Augmentation with mask IoU matching & probability averaging
    flipped = cv2.flip(img_bgr, 1)
    res_f = model.predict(
        source=flipped,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        retina_masks=True,
        verbose=False,
    )[0]

    preds_f = []
    if res_f.masks is not None and res_f.boxes is not None and len(res_f.boxes) > 0:
        masks_np = res_f.masks.data.cpu().numpy()
        clss = res_f.boxes.cls.cpu().numpy().astype(int)
        confs = res_f.boxes.conf.cpu().numpy().astype(float)
        for m, c, s in zip(masks_np, clss, confs):
            if m.shape[0] != h or m.shape[1] != w:
                m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            m_unflipped = cv2.flip(m.astype(np.float32), 1)
            preds_f.append({"cls": int(c), "score": float(s), "prob_mask": m_unflipped})

    used_f = set()
    fused = []
    for p in preds:
        best_j = -1
        best_iou = 0.45
        m1 = p["prob_mask"] >= 0.5
        for j, pf in enumerate(preds_f):
            if j in used_f or pf["cls"] != p["cls"]:
                continue
            m2 = pf["prob_mask"] >= 0.5
            inter = float(np.logical_and(m1, m2).sum())
            union = float(np.logical_or(m1, m2).sum())
            miou = inter / max(1.0, union)
            if miou > best_iou:
                best_iou = miou
                best_j = j
        if best_j >= 0:
            used_f.add(best_j)
            pf = preds_f[best_j]
            avg_prob = 0.55 * p["prob_mask"] + 0.45 * pf["prob_mask"]
            avg_score = min(0.999, 0.55 * p["score"] + 0.45 * pf["score"] + 0.02)
            bmask = (avg_prob >= 0.48).astype(np.uint8)
        else:
            avg_score = p["score"]
            bmask = (p["prob_mask"] >= 0.50).astype(np.uint8)

        if bmask.sum() >= 12:
            fused.append((p["cls"], float(avg_score), bmask))

    # Add high-confidence detections seen only in flipped view
    for j, pf in enumerate(preds_f):
        if j not in used_f and pf["score"] >= max(0.42, conf + 0.15):
            bmask = (pf["prob_mask"] >= 0.52).astype(np.uint8)
            if bmask.sum() >= 16:
                fused.append((pf["cls"], float(pf["score"] * 0.92), bmask))

    return fused


def fuse_multi_view_mask_predictions(views_preds: list[list[dict]], n_views: int, min_conf_keep: float = 0.01):
    """
    Weighted Mask-IoU Clustering & Pixel-Probability Fusion across multiple scales / flips / ensemble models.
    views_preds: list of prediction lists, each item = {'cls': int, 'score': float, 'prob_mask': HxW float32, 'weight': float}
    """
    all_dets = []
    for v_idx, v_list in enumerate(views_preds):
        for d in v_list:
            all_dets.append((d["score"] * d.get("weight", 1.0), v_idx, d))
    all_dets.sort(key=lambda x: -x[0])

    clusters = []
    for _, v_idx, det in all_dets:
        m_bin = det["prob_mask"] >= 0.48
        if m_bin.sum() < 10:
            continue
        best_c, best_iou = -1, 0.45
        for c_idx, cl in enumerate(clusters):
            if cl["cls"] != det["cls"] or v_idx in cl["views"]:
                continue
            c_bin = (cl["prob_sum"] / cl["w_sum"]) >= 0.48
            inter = float(np.logical_and(m_bin, c_bin).sum())
            union = float(np.logical_or(m_bin, c_bin).sum())
            iou_v = inter / max(1.0, union)
            if iou_v > best_iou:
                best_iou, best_c = iou_v, c_idx
        w = float(det.get("weight", 1.0))
        if best_c >= 0:
            cl = clusters[best_c]
            cl["prob_sum"] += det["prob_mask"] * (w * max(0.25, det["score"]))
            cl["w_sum"] += w * max(0.25, det["score"])
            cl["score_sum"] += det["score"] * w
            cl["view_w_sum"] += w
            cl["views"].add(v_idx)
        else:
            clusters.append({
                "cls": det["cls"],
                "prob_sum": det["prob_mask"].copy() * (w * max(0.25, det["score"])),
                "w_sum": w * max(0.25, det["score"]),
                "score_sum": det["score"] * w,
                "view_w_sum": w,
                "views": {v_idx},
            })

    total_possible_w = max(1.0, float(n_views))
    fused = []
    for cl in clusters:
        avg_prob = cl["prob_sum"] / max(1e-6, cl["w_sum"])
        # Consensus confidence: reward agreement across views/models while preserving single-view recall tail for COCO mAP
        mean_view_sc = cl["score_sum"] / max(1e-6, cl["view_w_sum"])
        support_ratio = len(cl["views"]) / max(1.0, float(n_views))
        final_score = float(min(0.999, mean_view_sc * (0.65 + 0.40 * support_ratio)))
        if final_score < min_conf_keep:
            continue
        bmask = (avg_prob >= 0.48).astype(np.uint8)
        if bmask.sum() >= 12:
            fused.append((cl["cls"], final_score, bmask))

    fused.sort(key=lambda x: -x[1])
    return fused[:100]


def predict_ensemble_multiscale_ultralytics(
    models: list,
    img_bgr: np.ndarray,
    scales: list[int],
    conf: float = 0.02,
    iou: float = 0.55,
    tta_flip: bool = True,
):
    """Run multi-model + multi-scale + horizontal-flip mask probability fusion."""
    h, w = img_bgr.shape[:2]
    flipped = cv2.flip(img_bgr, 1) if tta_flip else None
    views = []

    for m_idx, model in enumerate(models):
        m_weight = 1.15 if m_idx == 0 else 1.0
        for sz in scales:
            res = model.predict(source=img_bgr, imgsz=sz, conf=conf, iou=iou, retina_masks=True, verbose=False)[0]
            v_preds = []
            if res.masks is not None and res.boxes is not None and len(res.boxes) > 0:
                for m, c, s in zip(
                    res.masks.data.cpu().numpy(),
                    res.boxes.cls.cpu().numpy().astype(int),
                    res.boxes.conf.cpu().numpy().astype(float),
                ):
                    if m.shape[0] != h or m.shape[1] != w:
                        m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                    v_preds.append({"cls": int(c), "score": float(s), "prob_mask": m.astype(np.float32), "weight": m_weight})
            views.append(v_preds)

            if tta_flip and flipped is not None:
                res_f = model.predict(source=flipped, imgsz=sz, conf=conf, iou=iou, retina_masks=True, verbose=False)[0]
                vf_preds = []
                if res_f.masks is not None and res_f.boxes is not None and len(res_f.boxes) > 0:
                    for m, c, s in zip(
                        res_f.masks.data.cpu().numpy(),
                        res_f.boxes.cls.cpu().numpy().astype(int),
                        res_f.boxes.conf.cpu().numpy().astype(float),
                    ):
                        if m.shape[0] != h or m.shape[1] != w:
                            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                        vf_preds.append({
                            "cls": int(c),
                            "score": float(s),
                            "prob_mask": cv2.flip(m.astype(np.float32), 1),
                            "weight": m_weight * 0.95,
                        })
                views.append(vf_preds)

    return fuse_multi_view_mask_predictions(views, n_views=len(views), min_conf_keep=conf)


def generate_coco_predictions_and_eval(
    model_path: Path,
    images_dir: Path,
    output_json: Path,
    labels_dir: Path | None = None,
    coco_template_path: Path | None = None,
    mask_format: str = "polygon",
    imgsz: int = 640,
    conf: float = 0.05,
    iou: float = 0.55,
    tta: bool = True,
    category_offset: int = 0,
    extra_models: list[Path] | None = None,
    multiscale: list[int] | None = None,
):
    print(f"[P4] Loading primary Student model: {model_path}")
    use_pure_ort = model_path.suffix.lower() == ".onnx" and not extra_models
    if not use_pure_ort:
        try:
            from ultralytics import YOLO
            all_paths = [model_path] + [p for p in (extra_models or []) if p.exists() and p != model_path]
            scales = multiscale if multiscale else [imgsz]
            if len(all_paths) > 1 or len(scales) > 1:
                u_models = [YOLO(str(p), task="segment") for p in all_paths]
                print(f"[P4] Running Weighted Mask-Fusion across {len(u_models)} model(s) x scales={scales} (tta_flip={tta})")
                single_infer = lambda im: predict_ensemble_multiscale_ultralytics(
                    u_models, im, scales=scales, conf=conf, iou=iou, tta_flip=tta
                )
            else:
                u_model = YOLO(str(model_path), task="segment")
                single_infer = lambda im: predict_single_image_ultralytics(u_model, im, imgsz=imgsz, conf=conf, iou=iou, tta_flip=tta)
        except ImportError:
            raise RuntimeError("PyTorch/Ultralytics not installed locally; pass the exported .onnx Student weights!")
    else:
        import onnxruntime as ort
        providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in ort.get_available_providers()]
        sess = ort.InferenceSession(str(model_path), providers=providers)
        in_name = sess.get_inputs()[0].name
        is_fp16 = "float16" in sess.get_inputs()[0].type
        print(f"[P4] Running Pure ONNX Runtime engine ({providers[0]}, fp16={is_fp16})")
        ort_fn = lambda im: decode_onnx_seg_single(sess, in_name, is_fp16, im, imgsz=imgsz, conf=conf, iou=iou)
        single_infer = lambda im: predict_single_image_generic(ort_fn, im, conf=conf, tta_flip=tta)

    # Resolve image_id and category_id mapping
    cat_map = {i: i + category_offset for i in range(len(CLASS_NAMES))}
    image_entries = []

    if coco_template_path and coco_template_path.exists():
        print(f"[P4] Using organizer COCO template for exact IDs: {coco_template_path}")
        tpl = json.loads(coco_template_path.read_text(encoding="utf-8"))
        for c in tpl.get("categories", []):
            cname = str(c.get("name", "")).strip().lower()
            if cname in NAME_SYNONYMS:
                cat_map[NAME_SYNONYMS[cname]] = int(c["id"])
        for im_info in tpl.get("images", []):
            fname = Path(im_info["file_name"]).name
            fpath = images_dir / fname
            if not fpath.exists():
                fpath = images_dir / im_info["file_name"]
            image_entries.append((int(im_info["id"]), fpath))
    else:
        img_files = sorted(
            [p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
        )
        image_entries = [(idx, p) for idx, p in enumerate(img_files, start=1)]

    predictions = []
    inter_per_cls = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    union_per_cls = np.zeros(len(CLASS_NAMES), dtype=np.float64)

    t0 = time.perf_counter()
    for img_id, img_path in image_entries:
        im = imread_unicode(img_path)
        if im is None:
            print(f"[WARN] Could not read image: {img_path}")
            continue
        h, w = im.shape[:2]
        dets = single_infer(im)

        miou_min_score = 0.36 if (extra_models or (multiscale and len(multiscale) > 1)) else 0.25
        pred_cls_canvas = np.zeros((len(CLASS_NAMES), h, w), dtype=np.uint8)
        for cid, score, bmask in dets:
            if score >= miou_min_score and 0 <= cid < len(CLASS_NAMES):
                pred_cls_canvas[cid] = np.maximum(pred_cls_canvas[cid], bmask)

            if mask_format == "polygon":
                seg = mask_to_coco_polygons(bmask)
                if not seg:
                    continue
            else:
                seg = mask_to_rle_coco(bmask)

            predictions.append({
                "image_id": int(img_id),
                "file_name": img_path.name,
                "category_id": int(cat_map[cid]),
                "segmentation": seg,
                "bbox": bbox_xywh_from_mask(bmask),
                "score": round(float(score), 5),
            })

        # Accumulate pixel-level class mIoU if ground-truth labels exist
        if labels_dir and labels_dir.exists():
            gt_cls_canvas = np.zeros((len(CLASS_NAMES), h, w), dtype=np.uint8)
            lbl_file = labels_dir / f"{img_path.stem}.txt"
            if lbl_file.exists():
                for line in lbl_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 7:
                        continue
                    gcid = int(parts[0])
                    coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                    if len(coords) % 2 != 0:
                        coords = coords[:-1]
                    pts = np.clip(coords.reshape(-1, 2), 0.0, 1.0)
                    pts[:, 0] *= w
                    pts[:, 1] *= h
                    if len(pts) >= 3 and 0 <= gcid < len(CLASS_NAMES):
                        cv2.fillPoly(gt_cls_canvas[gcid], [np.round(pts).astype(np.int32)], 1)

            for c in range(len(CLASS_NAMES)):
                inter_per_cls[c] += float(np.logical_and(pred_cls_canvas[c] > 0, gt_cls_canvas[c] > 0).sum())
                union_per_cls[c] += float(np.logical_or(pred_cls_canvas[c] > 0, gt_cls_canvas[c] > 0).sum())

    elapsed = time.perf_counter() - t0
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(predictions), encoding="utf-8")
    print(f"[P4] Wrote {len(predictions)} mask predictions across {len(image_entries)} images -> {output_json} ({elapsed:.2f}s)")

    metrics = {
        "team": "ECOVision 4.0",
        "model": str(model_path),
        "num_images": len(image_entries),
        "num_predictions": len(predictions),
        "tta_enabled": tta,
    }

    if labels_dir and labels_dir.exists():
        per_class_iou = {}
        valid_ious = []
        for c in range(len(CLASS_NAMES)):
            if union_per_cls[c] > 0:
                iou_c = float(inter_per_cls[c] / union_per_cls[c])
                per_class_iou[CLASS_NAMES[c]] = round(iou_c * 100.0, 2)
                valid_ious.append(iou_c)
        mean_iou = float(np.mean(valid_ious)) * 100.0 if valid_ious else 0.0
        metrics["mIoU_percent"] = round(mean_iou, 2)
        metrics["per_class_IoU_percent"] = per_class_iou
        print(f"[P4] Test Set mIoU = {metrics['mIoU_percent']:.2f}% | Per-class IoU: {per_class_iou}")

        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval

            gt_dict = build_yolo_gt_coco_dict(images_dir, labels_dir, category_offset=category_offset)
            gt_tmp = output_json.parent / "_tmp_gt_coco.json"
            gt_tmp.write_text(json.dumps(gt_dict), encoding="utf-8")

            coco_gt = COCO(str(gt_tmp))
            if len(predictions) > 0:
                coco_dt = coco_gt.loadRes(str(output_json))
                coco_eval = COCOeval(coco_gt, coco_dt, iouType="segm")
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()

                metrics["coco_mask_mAP_50_95"] = round(float(coco_eval.stats[0]) * 100.0, 2)
                metrics["coco_mask_mAP_50"] = round(float(coco_eval.stats[1]) * 100.0, 2)
                metrics["coco_mask_mAP_75"] = round(float(coco_eval.stats[2]) * 100.0, 2)

                # Per-class COCO segm mAP@0.5:0.95
                precisions = coco_eval.eval["precision"]  # (T, R, K, A, M)
                per_cls_map = {}
                for k_idx, name in enumerate(CLASS_NAMES):
                    p_k = precisions[:, :, k_idx, 0, -1]
                    p_k = p_k[p_k > -1]
                    per_cls_map[name] = round(float(np.mean(p_k)) * 100.0, 2) if p_k.size else 0.0
                metrics["per_class_coco_mask_mAP_50_95"] = per_cls_map
            gt_tmp.unlink(missing_ok=True)
        except Exception as e:
            print(f"[P4] Note: pycocotools COCOeval skipped or warning: {e}")

        metrics_out = output_json.parent / f"{output_json.stem}_metrics.json"
        metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[P4] Saved evaluation metrics -> {metrics_out}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECOVision 4.0 - P4 Official COCO JSON Submission Exporter")
    parser.add_argument("--model", type=str, required=True, help="Path to trained Student .pt or .onnx weights")
    parser.add_argument("--images", type=str, required=True, help="Path to unseen test images directory")
    parser.add_argument("--labels", type=str, default="", help="Optional ground-truth YOLO labels folder to compute mAP & mIoU")
    parser.add_argument("--coco-template", type=str, default="", help="Optional organizer COCO JSON template for image_id/category_id")
    parser.add_argument("--out", type=str, default="submissions/ECOVision_4.0_predictions.json", help="Output COCO JSON filename")
    parser.add_argument("--mask-format", choices=["polygon", "rle"], default="polygon", help="COCO segmentation encoding (polygon matches GT rasterization & custom evaluators)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.55)
    parser.add_argument("--no-tta", action="store_true", help="Disable horizontal-flip Test-Time Augmentation")
    parser.add_argument("--category-offset", type=int, default=0, help="0 for 0..6 IDs, 1 for 1..7 IDs (ignored if --coco-template is set)")
    parser.add_argument("--extra-models", type=str, default="", help="Comma-separated extra .pt checkpoints for multi-seed mask fusion")
    parser.add_argument("--multiscale", type=str, default="", help="Comma-separated image sizes for multi-scale mask fusion, e.g. 640,768")
    args = parser.parse_args()

    lbl_dir = Path(args.labels) if args.labels else None
    tpl_path = Path(args.coco_template) if args.coco_template else None
    extras = [Path(s.strip()) for s in args.extra_models.split(",") if s.strip()] if args.extra_models else None
    scales = [int(s.strip()) for s in args.multiscale.split(",") if s.strip()] if args.multiscale else None
    generate_coco_predictions_and_eval(
        model_path=Path(args.model),
        images_dir=Path(args.images),
        output_json=Path(args.out),
        labels_dir=lbl_dir,
        coco_template_path=tpl_path,
        mask_format=args.mask_format,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        tta=not args.no_tta,
        category_offset=args.category_offset,
        extra_models=extras,
        multiscale=scales,
    )
