"""
Courbe précision–latence–énergie à partir de la MESURE RÉELLE Raspberry Pi 4 (NCNN FP16, 640x640).

Seul le point "Coastal-FD² (NCNN FP16)" est mesuré sur la carte. Les autres configurations sont
des ESTIMATIONS clairement marquées (marqueurs creux): latence ~ proportionnelle aux GFLOPs à partir de
la mesure (ms par GFLOP). L'énergie (J/image) n'est affichée que si la puissance a été mesurée au wattmètre
USB (--watts ou champ power_watts du JSON mesuré).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MEASURED = ROOT / "raspberry_pi_deploy" / "p5_jury_live_results.json"
OUT_PNG = ROOT / "outputs" / "p6_automl_agent" / "p6_pareto_precision_latency_energy.png"

# Points (mAP test mesurée sur le laptop, GFLOPs réels). Latence Pi: mesurée ou estimée.
POINTS = [
    ("P2: YOLO11n-seg (base)", 54.30, 9.86, "#0EA5E9"),
    ("P2: YOLO26n-seg (base)", 55.29, 10.43, "#10B981"),
    ("P2: YOLOv12n-seg (base)", 27.01, 10.75, "#8B5CF6"),
    ("P3-A2: +SAM2 +Stride-2", 55.27, 9.86, "#F87171"),
    ("Coastal-FD² (Seed 0, FP16 NCNN)", 56.97, 9.86, "#DC2626"),
]
MEASURED_LABEL = "Coastal-FD² (Seed 0, FP16 NCNN)"


def main(watts=None):
    m = json.loads(MEASURED.read_text(encoding="utf-8"))
    p95 = m["performance"]["latency_p95_ms"]
    fps = m["performance"]["fps_mean"]
    ref_gflops = 9.86
    if watts is None:
        watts = m.get("energy", {}).get("power_watts")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0), dpi=185)

    ax = axes[0]
    ax.axvline(500, color="#B45309", ls="--", lw=1.4)
    ax.text(503, 0.04, "limite Palier 2 (500 ms)", transform=ax.get_xaxis_transform(), fontsize=7.5, color="#B45309")

    rows = []
    for label, mAP, gf, col in POINTS:
        measured = label == MEASURED_LABEL
        lat = p95 if measured else p95 * gf / ref_gflops
        f = fps if measured else fps * ref_gflops / gf
        rows.append((label, mAP, lat, f, col, measured))

    off = {0: (-150, -26), 1: (24, -6), 2: (14, -22), 3: (-175, 22), 4: (28, 44)}
    for i, (label, mAP, lat, f, col, measured) in enumerate(rows):
        size = 190 if measured else 120
        ax.scatter(lat, mAP, s=size, facecolors=col if measured else "white", edgecolors=col,
                   linewidths=2.2, marker="*" if measured else "o", zorder=4)
        tag = "MESURÉ Pi 4" if measured else "estimé"
        txt = f"{label}\n{mAP:.2f}% | {lat:.0f} ms ({tag})"
        if watts:
            txt += f" | {watts / f:.2f} J/img"
        ax.annotate(txt, (lat, mAP), xytext=off.get(i, (10, 10)), textcoords="offset points", fontsize=7.4,
                    fontweight="bold" if measured else "normal",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CBD5E1", alpha=0.9),
                    arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8))
    ax.set_xlim(300, 700)
    ax.set_ylim(24, 66)
    ax.set_xlabel("Latence p95 Raspberry Pi 4 à 640×640 (ms)  [← plus rapide]")
    ax.set_ylabel("Test Mask mAP@0.5:0.95 (%)  [plus précis →]")
    ax.set_title("Précision vs latence (Raspberry Pi 4, NCNN)", fontsize=10.8, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.35)

    ax2 = axes[1]
    for i, (label, mAP, lat, f, col, measured) in enumerate(rows):
        x = (f / watts) if watts else f
        ax2.scatter(x, mAP, s=190 if measured else 120, facecolors=col if measured else "white", edgecolors=col,
                    linewidths=2.2, marker="*" if measured else "o", zorder=4)
        ax2.annotate(f"{label}\n{f:.2f} FPS", (x, mAP), xytext=off.get(i, (10, 10)), textcoords="offset points",
                     fontsize=7.4, bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CBD5E1", alpha=0.9),
                     arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8))
    if watts:
        ax2.set_xlabel(f"Efficacité énergétique FPS/W (puissance mesurée {watts:.2f} W)")
        ax2.set_title("Précision vs efficacité énergétique", fontsize=10.8, fontweight="bold")
    else:
        ax2.set_xlabel("Débit (FPS) — énergie J/image = P / FPS : à compléter avec la mesure au wattmètre USB")
        ax2.set_title("Précision vs débit (énergie : wattmètre USB non encore mesuré)", fontsize=10.8, fontweight="bold")
    ax2.set_ylim(24, 66)
    xs = [(r[3] / watts) if watts else r[3] for r in rows]
    ax2.set_xlim(min(xs) * 0.85, max(xs) * 1.35)
    ax2.grid(True, ls="--", alpha=0.35)

    fig.text(0.5, 0.005,
             "★ plein = mesuré sur Raspberry Pi 4 Model B (NCNN, 4 threads, 60 images, 640×640) · ○ creux = estimé (latence ∝ GFLOPs) · "
             "mAP = mesures sur le jeu de test (RTX 2050)", ha="center", fontsize=7.8, color="#334155")
    fig.suptitle("GREENATHON 1.0 · Courbe précision–latence–énergie (ECOVision 4.0)", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, bbox_inches="tight")
    plt.close(fig)
    print(f"[Pareto] saved {OUT_PNG} (watts={watts})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--watts", type=float, default=None, help="Puissance mesurée au wattmètre USB (W)")
    main(ap.parse_args().watts)
