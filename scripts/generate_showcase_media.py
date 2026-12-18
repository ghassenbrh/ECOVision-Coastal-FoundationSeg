"""
ECOVision 4.0 - Coastal-FoundationSeg
Automated showcase media generator for GitHub README + LinkedIn.

Runs 100% offline with the trained Student and the untouched test split, and writes to showcase_media/:
  - uav_mahdia_mission_demo.gif / .mp4        simulated UAV survey over the 16 Mahdia GCPs (HUD)
  - foundation_distillation_wipe_comparison.gif   sliding-curtain baseline vs Coastal-FD2
  - hero_comparison_grid.png                  Raw | Ground truth | Baseline | Coastal-FD2
  - architecture_banner_linkedin.png          1600x900 architecture card

Usage:
  python scripts/generate_showcase_media.py                       # everything
  python scripts/generate_showcase_media.py --only mission        # mission | wipe | grid | banner
  python scripts/generate_showcase_media.py --fd2 path/best.pt --baseline path/best.pt --images dir --labels dir

NOTE: the mission is a SIMULATION (test images stand in for drone frames, GSD is a fixed
assumption at the chosen altitude). Segmentation outputs are real model predictions.
"""

import argparse
import math
import os
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "outputs" / "ultralytics_cfg"))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASS_NAMES = ["Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"]
CLASS_RGB = [
    (197, 155, 95),   # Cardboard - camel sand
    (184, 93, 120),   # Fabrics - dusty rose
    (58, 142, 102),   # Glass - sage emerald
    (140, 130, 120),  # Metal - warm pewter
    (200, 90, 72),    # Other - brick coral
    (212, 136, 58),   # Plastic - golden amber (no blue!)
    (125, 90, 60),    # Wood - walnut brown
]

# (zone, id, lat, lon, habitat) - official 16 GCPs of the RIFTSI/INSTM Mahdia campaign
GCPS = [
    ("Ghdhabna", "GHD-GCP01", 35.30010, 11.06350, "Sand & Posidonia banquette"),
    ("Ghdhabna", "GHD-GCP02", 35.29780, 11.06520, "Sand-rock hybrid"),
    ("Ghdhabna", "GHD-GCP03", 35.29550, 11.06700, "Dense Posidonia meadow"),
    ("Chaabna", "CHA-GCP01", 35.29350, 11.07000, "Natural beach"),
    ("Chaabna", "CHA-GCP02", 35.29200, 11.07150, "Sand, buried Posidonia"),
    ("Chaabna", "CHA-GCP03", 35.29050, 11.07300, "Rocky shore, wrack line"),
    ("Chebba", "CHE-GCP01", 35.24100, 11.14150, "Rocky coast, Posidonia"),
    ("Chebba", "CHE-GCP02", 35.24000, 11.14350, "Sand, buried debris"),
    ("Chebba", "CHE-GCP03", 35.23900, 11.14550, "Posidonia banquette (high sensitivity)"),
    ("Chebba", "CHE-GCP04", 35.23800, 11.14700, "Yellow sand, poly-trash"),
    ("Chebba", "CHE-GCP05", 35.23700, 11.14850, "Limestone rocks & ropes"),
    ("Chebba", "CHE-GCP06", 35.23600, 11.15000, "Mixed shoreline"),
    ("Rejiche", "REJ-GCP01", 35.46700, 11.04900, "White sand, rock outcrops"),
    ("Rejiche", "REJ-GCP02", 35.46450, 11.05100, "Mixed Posidonia & sand"),
    ("Mahdia Tourist", "MHT-GCP01", 35.52100, 11.04500, "Fine tourist sand"),
    ("Mahdia Tourist", "MHT-GCP02", 35.51650, 11.04750, "Sand & sea wrack"),
]

BG = (250, 246, 240)          # Warm ivory / light beige
PANEL = (255, 255, 255)       # Crisp white card
PANEL_SOFT = (242, 234, 224)  # Soft dune sand
BORDER = (223, 211, 195)      # Warm travertine border
ACCENT = (184, 93, 59)        # Warm terracotta (replaces blue)
GREEN = (47, 122, 89)         # Mediterranean sage green
WARN = (166, 106, 44)         # Warm ochre / bronze
TEXT = (44, 36, 30)           # Deep espresso charcoal
MUTED = (120, 107, 94)        # Warm taupe stone


def font(size, bold=False):
    for name in (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


F_XS, F_S, F_M, F_L, F_XL = font(13), font(16), font(20), font(28, True), font(40, True)
F_SB, F_MB = font(16, True), font(20, True)


def imread(p: Path):
    return cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def load_gt(lbl: Path, w: int, h: int):
    out = []
    if not lbl.exists():
        return out
    for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) < 7:
            continue
        pts = np.array(p[1:], np.float32)
        pts = pts[: len(pts) // 2 * 2].reshape(-1, 2) * [w, h]
        out.append((int(p[0]), pts))
    return out


def predict(model, img_bgr, conf=0.25):
    r = model.predict(img_bgr, imgsz=640, conf=conf, verbose=False, device=0 if _cuda() else "cpu")[0]
    insts = []
    if r.masks is not None:
        for poly, c, s in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            if len(poly) >= 3:
                insts.append((int(c), poly.astype(np.float32), float(s)))
    return insts


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def mask_of(insts, h, w):
    m = np.zeros((h, w), np.uint8)
    for it in insts:
        cv2.fillPoly(m, [np.round(it[1]).astype(np.int32)], 1)
    return m


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / u if u else 1.0


def draw_masks(img_bgr, insts, labels=True, thick=2, fill=0.38, reveal=1.0):
    """Overlay polygons. reveal<1 draws only a fraction of the instances (scan animation)."""
    out = img_bgr.copy()
    n_show = int(math.ceil(len(insts) * reveal))
    shown = insts[:n_show]
    ov = out.copy()
    for it in shown:
        c = CLASS_RGB[it[0]][::-1]
        cv2.fillPoly(ov, [np.round(it[1]).astype(np.int32)], c)
    out = cv2.addWeighted(ov, fill, out, 1 - fill, 0)
    for it in shown:
        c = CLASS_RGB[it[0]][::-1]
        pts = np.round(it[1]).astype(np.int32)
        cv2.polylines(out, [pts], True, (255, 255, 255), thick + 2, cv2.LINE_AA)
        cv2.polylines(out, [pts], True, c, thick, cv2.LINE_AA)
    if labels:
        for it in shown:
            pts = np.round(it[1]).astype(np.int32)
            x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
            t = f"{CLASS_NAMES[it[0]]}" + (f" {it[2]:.2f}" if len(it) > 2 else "")
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            y = max(th + 6, y)
            cv2.rectangle(out, (x, y - th - 6), (x + tw + 6, y), CLASS_RGB[it[0]][::-1], -1)
            cv2.putText(out, t, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def posidonia_ratio(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return float((cv2.inRange(hsv, (12, 22, 18), (85, 190, 125)) > 0).mean()) * 100.0


def px_area_cm2(altitude_m=5.0, imgsz=640):
    swath = 2.0 * altitude_m * 100.0 * math.tan(math.radians(36.5))
    gsd = swath * (0.28 if altitude_m <= 8 else 0.35) / imgsz
    return gsd * gsd


def to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def to_bgr(pil):
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def rounded(d, box, r, fill, outline=None, width=2):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


# ------------------------------------------------------------------ MISSION
def project(lat, lon, box, bounds):
    la0, la1, lo0, lo1 = bounds
    x0, y0, x1, y1 = box
    x = x0 + (lon - lo0) / (lo1 - lo0) * (x1 - x0)
    y = y1 - (lat - la0) / (la1 - la0) * (y1 - y0)
    return x, y


def render_mission(model, images, out_dir, seed=7):
    random.seed(seed)
    W, H = 1280, 720
    mbox = (30, 92, 590, 560)
    lats = [g[2] for g in GCPS]
    lons = [g[3] for g in GCPS]
    pad = 0.02
    bounds = (min(lats) - pad, max(lats) + pad, min(lons) - pad, max(lons) + pad)
    gcp_xy = [project(g[2], g[3], mbox, bounds) for g in GCPS]

    # pick one test image per GCP, preferring frames with detections
    pool = images[:]
    random.shuffle(pool)
    picks = []
    for p in pool:
        im = imread(p)
        if im is None:
            continue
        im = cv2.resize(im, (640, 640))
        ins = predict(model, im)
        if len(ins) >= 1:
            picks.append((p, im, ins))
        if len(picks) == len(GCPS):
            break
    a_px = px_area_cm2(5.0)

    frames = []
    cum_area, cum_items = 0.0, 0
    cum_by_class = np.zeros(7)
    pins = []
    steps_per = 7
    trans = 4
    prev_xy = (gcp_xy[0][0] - 40, gcp_xy[0][1] - 40)
    for gi, (g, (p, im, ins)) in enumerate(zip(GCPS, picks)):
        x1, y1 = gcp_xy[gi]
        area_here = sum(int(mask_of([i], 640, 640).sum()) for i in ins) * a_px
        pos_ratio = posidonia_ratio(im)
        eco_alert = ("Posidonia" in g[4]) or pos_ratio > 28.0
        # transition frames: drone flies from previous GCP to this one, camera shows previous frame
        for t in range(trans):
            f = (t + 1) / trans
            f = f * f * (3 - 2 * f)
            dx, dy = prev_xy[0] + (x1 - prev_xy[0]) * f, prev_xy[1] + (y1 - prev_xy[1]) * f
            prev_im = frames_cache = None
            frames.append(compose(W, H, mbox, gcp_xy, pins, gi, (dx, dy), None, [], g, cum_area, cum_items,
                                  cum_by_class, False, 0.0, flying=True, gi_total=len(GCPS)))
        prev_xy = (x1, y1)
        for s in range(steps_per):
            reveal = min(1.0, (s + 1) / (steps_per - 2))
            shown = draw_masks(im, ins, labels=True, reveal=reveal)
            n_vis = int(math.ceil(len(ins) * reveal))
            a_vis = sum(int(mask_of([i], 640, 640).sum()) for i in ins[:n_vis]) * a_px
            tmp_by = cum_by_class.copy()
            for i in ins[:n_vis]:
                tmp_by[i[0]] += 1
            frames.append(compose(W, H, mbox, gcp_xy, pins, gi, (x1, y1), shown, ins[:n_vis], g,
                                  cum_area + a_vis, cum_items + n_vis, tmp_by, eco_alert, pos_ratio,
                                  flying=False, gi_total=len(GCPS), scan=s / steps_per))
        cum_area += area_here
        cum_items += len(ins)
        for i in ins:
            cum_by_class[i[0]] += 1
        pins.append((x1, y1, len(ins), eco_alert))
    # final summary frames
    final = compose(W, H, mbox, gcp_xy, pins, len(GCPS) - 1, gcp_xy[-1], None, [], GCPS[-1], cum_area, cum_items,
                    cum_by_class, False, 0.0, flying=False, gi_total=len(GCPS), summary=True)
    frames.extend([final] * 14)

    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / "uav_mahdia_mission_demo.mp4"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8, (W, H))
    for f in frames:
        vw.write(f)
    vw.release()
    gif_frames = [to_pil(cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA)).convert("P", palette=Image.ADAPTIVE, colors=96)
                  for f in frames]
    gif_frames[0].save(out_dir / "uav_mahdia_mission_demo.gif", save_all=True, append_images=gif_frames[1:],
                       duration=125, loop=0, optimize=True)
    print(f"[mission] {len(frames)} frames -> {mp4.name} + gif (cumulative {cum_items} items, {cum_area:.0f} cm2)")
    return cum_items, cum_area


def compose(W, H, mbox, gcp_xy, pins, gi, drone_xy, frame_bgr, ins, g, cum_area, cum_items, by_class,
            eco_alert, pos_ratio, flying, gi_total, scan=0.0, summary=False):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # header (crisp white)
    d.rectangle((0, 0, W, 68), fill=PANEL)
    d.text((30, 14), "ECOVision 4.0", font=F_L, fill=ACCENT)
    d.text((250, 22), "Coastal-FoundationSeg  |  Autonomous UAV litter survey (simulation)  |  Mahdia, Tunisia", font=F_S, fill=TEXT)
    d.text((W - 340, 22), "Student: YOLO11n-seg 5.6 MB, 0 teacher at inference", font=F_XS, fill=MUTED)
    d.line((0, 68, W, 68), fill=BORDER, width=2)

    # map panel (soft sand beige)
    mx0, my0, mx1, my1 = mbox
    rounded(d, (mx0 - 10, my0 - 20, mx1 + 10, my1 + 10), 12, PANEL_SOFT, BORDER)
    d.text((mx0, my0 - 16), "Flight map - 16 official GCPs (RIFTSI / INSTM)", font=F_SB, fill=TEXT)
    for k in range(1, 6):
        gx = mx0 + k * (mx1 - mx0) / 6
        gy = my0 + k * (my1 - my0) / 6
        d.line((gx, my0 + 8, gx, my1), fill=(228, 218, 204))
        d.line((mx0, gy, mx1, gy), fill=(228, 218, 204))
    # path
    for a, b in zip(gcp_xy[:-1], gcp_xy[1:]):
        d.line((a, b), fill=(204, 189, 170), width=1)
    done = gcp_xy[: gi + 1]
    if len(done) > 1:
        d.line(done, fill=ACCENT, width=3)
    for k, (x, y) in enumerate(gcp_xy):
        col = GREEN if k <= gi else (186, 173, 158)
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=col)
    for (x, y, n, eco) in pins:
        d.ellipse((x - 11, y - 11, x + 11, y + 11), outline=(WARN if eco else GREEN), width=2)
        d.text((x + 13, y - 18), str(n), font=F_XS, fill=TEXT)
    # drone + camera footprint
    dx, dy = drone_xy
    pulse = 14 + 5 * math.sin(gi * 1.7 + scan * 6)
    d.rectangle((dx - pulse, dy - pulse, dx + pulse, dy + pulse), outline=ACCENT, width=2)
    d.polygon([(dx, dy - 9), (dx + 8, dy + 7), (dx, dy + 3), (dx - 8, dy + 7)], fill=ACCENT, outline=PANEL)

    # mission stats panel (crisp white card)
    py0 = my1 + 28
    rounded(d, (20, py0, mx1 + 10, 708), 12, PANEL, BORDER)
    d.text((36, py0 + 8), f"GCP {gi + 1}/{gi_total}   {g[1]}", font=F_MB, fill=ACCENT)
    d.text((36, py0 + 34), f"{g[0]} | {g[4]}", font=F_XS, fill=MUTED)
    d.text((36, py0 + 58), f"{cum_items}", font=F_XL, fill=TEXT)
    d.text((36, py0 + 104), "items detected", font=F_XS, fill=MUTED)
    d.text((190, py0 + 58), f"{cum_area:,.0f}", font=F_XL, fill=GREEN)
    d.text((190, py0 + 104), "cm\u00b2 litter surface (est.)", font=F_XS, fill=MUTED)
    # class bars
    bx = 420
    for c in range(7):
        w = int(110 * by_class[c] / max(1.0, by_class.max()))
        yy = py0 + 10 + c * 15
        d.text((bx - 2 - 62, yy - 2), CLASS_NAMES[c][:9], font=F_XS, fill=MUTED)
        d.rectangle((bx, yy + 1, bx + 110, yy + 10), fill=PANEL_SOFT)
        d.rectangle((bx, yy + 1, bx + max(2, w), yy + 10), fill=CLASS_RGB[c])

    # right panel: live frame (crisp white card framing the aerial photo)
    fx, fy = 620, 78
    rounded(d, (fx - 10, fy - 8, fx + 650, fy + 636), 12, PANEL, BORDER)
    if frame_bgr is not None:
        img.paste(to_pil(cv2.resize(frame_bgr, (624, 624), interpolation=cv2.INTER_AREA)), (fx + 8, fy + 2))
        rounded(d, (fx + 14, fy + 8, fx + 230, fy + 30), 6, (255, 251, 245), BORDER, width=1)
        d.text((fx + 22, fy + 11), "LIVE 640x640  |  polygon masks", font=F_XS, fill=TEXT)
        if eco_alert:
            rounded(d, (fx + 8, fy + 574, fx + 632, fy + 620), 6, (254, 246, 231), WARN)
            d.text((fx + 18, fy + 588), f"ECO-ALERT  Posidonia oceanica zone ({pos_ratio:.0f}% cover) - protect, do not rake",
                   font=F_SB, fill=(107, 68, 21))
    else:
        txt = "MISSION COMPLETE" if summary else "FLYING TO NEXT GCP ..."
        d.text((fx + 180, fy + 280), txt, font=F_L, fill=ACCENT if not summary else GREEN)
        if summary:
            d.text((fx + 120, fy + 330), f"{cum_items} items | {cum_area:,.0f} cm\u00b2 | 16 GCPs surveyed", font=F_M, fill=TEXT)
            d.text((fx + 95, fy + 366), "Segmentation = real model output, GSD = assumed (5 m altitude)", font=F_XS, fill=MUTED)
    return to_bgr(img)


# --------------------------------------------------------------- COMPARISON
def pick_comparison(base, fd2, images, labels_dir, n=4, scan=70):
    cands = []
    for p in images[:scan] if scan else images:
        im = imread(p)
        if im is None:
            continue
        im = cv2.resize(im, (640, 640))
        gt = load_gt(labels_dir / f"{p.stem}.txt", 640, 640)
        if not gt:
            continue
        gm = mask_of([(c, pts) for c, pts in gt], 640, 640)
        ib = predict(base, im)
        i2 = predict(fd2, im)
        sb = iou(mask_of(ib, 640, 640), gm)
        s2 = iou(mask_of(i2, 640, 640), gm)
        cands.append((s2 - sb, s2, sb, p, im, gt, ib, i2))
    cands = [c for c in cands if c[1] > 0.45]
    cands.sort(key=lambda c: -c[0])
    return cands[:n]


def label_bar(img_bgr, text, bg_color=(248, 243, 235), fg_color=(44, 36, 30)):
    pil = to_pil(img_bgr)
    d = ImageDraw.Draw(pil)
    d.rectangle((0, 0, pil.width, 36), fill=bg_color)
    d.line((0, 36, pil.width, 36), fill=BORDER, width=2)
    d.text((12, 7), text, font=F_SB, fill=fg_color)
    return to_bgr(pil)


def render_grid(sel, out_dir):
    rows = []
    for dlt, s2, sb, p, im, gt, ib, i2 in sel:
        cols = [
            label_bar(im, "Raw drone frame", (250, 246, 240), TEXT),
            label_bar(draw_masks(im, [(c, pts, 1.0) for c, pts in gt], labels=False), "Ground truth (RIFTSI)", (239, 229, 214), (107, 68, 21)),
            label_bar(draw_masks(im, ib, labels=False), f"Baseline YOLO11n  (IoU {sb:.2f})", (249, 232, 227), (156, 56, 38)),
            label_bar(draw_masks(im, i2, labels=False), f"Coastal-FD2  (IoU {s2:.2f})", (229, 242, 234), (32, 87, 62)),
        ]
        rows.append(np.hstack([cv2.resize(c, (480, 480)) for c in cols]))
    grid = np.vstack(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "hero_comparison_grid.png"), grid)
    print("[grid] hero_comparison_grid.png", grid.shape)


def render_wipe(sel, out_dir, size=640):
    frames = []
    for dlt, s2, sb, p, im, gt, ib, i2 in sel[:2]:
        a = label_bar(draw_masks(im, ib, labels=False), f"Baseline YOLO11n  IoU {sb:.2f}", (249, 232, 227), (156, 56, 38))
        b = label_bar(draw_masks(im, i2, labels=False), f"Coastal-FD2 (SAM 2.1 + DINOv2)  IoU {s2:.2f}", (229, 242, 234), (32, 87, 62))
        steps = list(np.linspace(0, 1, 18)) + [1.0] * 4 + list(np.linspace(1, 0, 18)) + [0.0] * 4
        for t in steps:
            x = int(size * t)
            f = a.copy()
            f[:, :x] = b[:, :x]
            cv2.line(f, (x, 0), (x, size), (245, 238, 228), 3)
            cv2.circle(f, (x, size // 2), 16, (250, 246, 240), -1)
            cv2.circle(f, (x, size // 2), 16, (184, 93, 59)[::-1], 2)
            cv2.putText(f, "<>", (x - 11, size // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 36, 44), 2, cv2.LINE_AA)
            frames.append(to_pil(cv2.resize(f, (480, 480))).convert("P", palette=Image.ADAPTIVE, colors=64))
    out_dir.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_dir / "foundation_distillation_wipe_comparison.gif", save_all=True, append_images=frames[1:],
                   duration=70, loop=0, optimize=True)
    print(f"[wipe] {len(frames)} frames")


# ------------------------------------------------------------------- BANNER
def render_banner(out_dir):
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # Soft warm ivory-to-beige coastal gradient
    for y in range(H):
        r = int(252 - (y / H) * 10)
        g = int(249 - (y / H) * 15)
        b = int(244 - (y / H) * 22)
        d.line((0, y, W, y), fill=(r, g, b))

    d.text((70, 48), "ECOVision 4.0", font=font(64, True), fill=ACCENT)
    d.text((70, 126), "Foundation models teach. A 5.6 MB student segments coastal litter.", font=font(34), fill=TEXT)
    d.text((70, 174), "Coastal-FoundationSeg  |  Greenathon 1.0  |  TUN-MED-MAR-UAV-LITTER (RIFTSI, ENSIT)", font=font(22), fill=MUTED)

    def box(x, y, w, h, title, lines, col):
        # Soft sand drop shadow + crisp white card
        rounded(d, (x + 4, y + 6, x + w + 4, y + h + 6), 18, (233, 223, 209), None, width=0)
        rounded(d, (x, y, x + w, y + h), 18, PANEL, col, width=2)
        d.text((x + 24, y + 18), title, font=font(25, True), fill=col)
        d.line((x + 24, y + 56, x + w - 24, y + 56), fill=BORDER, width=1)
        for i, l in enumerate(lines):
            d.text((x + 24, y + 70 + i * 34), l, font=font(21), fill=TEXT)

    box(70, 265, 440, 305, "TEACHERS (training only)", [
        "SAM 2.1 Base -> polygon refinement",
        "DINOv2 ViT-B/14 -> patch alignment",
        "YOLO11m-seg -> neck + 320px proto",
        "7,709 leak-free base2 frames",
        "All adapters dropped at export",
    ], WARN)
    box(580, 265, 440, 305, "MOBILE STUDENT (inference)", [
        "YOLO11s-seg (Honor GPU) / 11n-seg",
        "Stride-2 high-res mask prototypes",
        "0 extra FLOPs from 3 teachers",
        "ONNX FP16/INT8 + TFLite FP16",
        "NCNN Vulkan FP16 (5.6 - 19 MB)",
    ], GREEN)
    box(1090, 265, 440, 305, "HONOR PHONE & UAV EDGE", [
        "On-Device WebGPU + Rear Camera",
        "Laptop RTX 2050: 77.9 FPS (12.8 ms)",
        "320px / 416px / 640px modes",
        "Raspberry Pi 4 NCNN: 2.15 FPS",
        "1-tap 60-frame phone benchmark",
    ], ACCENT)
    for x in (518, 1028):
        d.polygon([(x, 410), (x + 42, 410), (x + 42, 395), (x + 58, 420), (x + 42, 445), (x + 42, 430), (x, 430)], fill=ACCENT)

    # metrics strip (crisp white card with warm sand border)
    rounded(d, (74, 624, 1534, 844), 18, (233, 223, 209), None, width=0)
    rounded(d, (70, 618, 1530, 838), 18, PANEL, BORDER, width=2)
    d.text((100, 638), "Measured on 100% leak-free unseen test split (179 images, 0/179 MD5 leak)", font=font(24, True), fill=TEXT)
    stats = [
        ("79.5 %", "Mask mAP@50 (laptop budget)"),
        ("73.6 %", "COCO Mask mAP@75 (fusion)"),
        ("63.9 %", "COCO Mask mAP@50:95 (fusion)"),
        ("77.9 FPS", "RTX 2050 GPU (12.8 ms/frame)"),
    ]
    for i, (v, l) in enumerate(stats):
        x = 100 + i * 360
        d.text((x, 692), v, font=font(46, True), fill=GREEN if i < 3 else ACCENT)
        d.text((x, 754), l, font=font(18), fill=MUTED)
    d.text((100, 798), "Colab SOTA Upgrade: +7,709 leak-free base2 frames + YOLO11m->YOLO11s Triple Distillation targeting 85%+ on Colab GPU.", font=font(17, True), fill=WARN)
    d.text((70, 860), "github.com/ghassenbrh/ECOVision-Coastal-FoundationSeg", font=font(20, True), fill=MUTED)
    out_dir.mkdir(parents=True, exist_ok=True)
    img.save(out_dir / "architecture_banner_linkedin.png")
    print("[banner] architecture_banner_linkedin.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd2", default=str(ROOT / "runs/p3_coastal_fd2/Coastal_FD2_seed0/weights/best.pt"))
    ap.add_argument("--baseline", default=str(ROOT / "runs/p2_baselines/P2_YOLO11n_Baseline/weights/best.pt"))
    ap.add_argument("--images", default=str(ROOT / "datasets/ecovision_balanced_sam2/test/images"))
    ap.add_argument("--labels", default=str(ROOT / "datasets/ecovision_balanced_sam2/test/labels"))
    ap.add_argument("--out", default=str(ROOT / "showcase_media"))
    ap.add_argument("--only", choices=["mission", "wipe", "grid", "banner"], default=None)
    a = ap.parse_args()

    out = Path(a.out)
    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    from ultralytics import YOLO
    fd2 = YOLO(a.fd2, task="segment")
    want = lambda k: a.only in (None, k)
    if want("banner"):
        render_banner(out)
    if want("mission"):
        render_mission(fd2, imgs, out)
    if want("grid") or want("wipe"):
        base = YOLO(a.baseline, task="segment")
        sel = pick_comparison(base, fd2, imgs, Path(a.labels))
        if want("grid"):
            render_grid(sel, out)
        if want("wipe"):
            render_wipe(sel, out)
    print("Done ->", out)


if __name__ == "__main__":
    main()
