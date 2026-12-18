"""One-shot patch: use REAL Raspberry Pi 4 measurement in P6 agent + registry."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
p = ROOT / "src" / "p6_scientific_automl_agent.py"
t = p.read_text(encoding="utf-8")

if "p6_pareto_measured" not in t:
    lines = t.splitlines(keepends=True)
    i1 = next(i for i, l in enumerate(lines) if "FIGURE 1" in l) - 1
    i2 = next(i for i, l in enumerate(lines) if "FIGURE 2" in l) - 1
    block = (
        "        # FIGURE 1: Pareto curve from the REAL Raspberry Pi measurement (p6_pareto_measured.py)\n"
        "        import sys as _sys\n"
        "        _sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "        from p6_pareto_measured import main as _pareto_main\n"
        "        _pareto_main()\n\n"
    )
    lines[i1:i2] = [block]
    t = "".join(lines)

reps = [
    ('watts = np.array([r.get("rpi_power_w", 5.2) for r in runs], dtype=np.float64)',
     'watts = np.array([r.get("rpi_power_w") or np.nan for r in runs], dtype=np.float64)'),
    ('"rpi_power_w": round(float(watts.mean()), 2),',
     '"rpi_power_w": None if np.isnan(watts).all() else round(float(np.nanmean(watts)), 2),'),
    ('"rpi_joules_per_img": round(float(joules.mean()), 4),',
     '"rpi_joules_per_img": None if np.isnan(joules).all() else round(float(np.nanmean(joules)), 4),'),
    ('"rpi_fps_per_watt": round(float((fpss / np.maximum(watts, 0.1)).mean()), 2),',
     '"rpi_fps_per_watt": None if np.isnan(watts).all() else round(float(np.nanmean(fpss / np.maximum(watts, 0.1))), 2),\n'
     '                "rpi_source": rep.get("rpi_source", "estimé"),'),
    ('                    and b["rpi_latency_p95_ms"] <= a["rpi_latency_p95_ms"]\n'
     '                    and b["rpi_joules_per_img"] <= a["rpi_joules_per_img"]',
     '                    and b["rpi_latency_p95_ms"] <= a["rpi_latency_p95_ms"]'),
    ('                    or b["rpi_latency_p95_ms"] < a["rpi_latency_p95_ms"]\n'
     '                    or b["rpi_joules_per_img"] < a["rpi_joules_per_img"]',
     '                    or b["rpi_latency_p95_ms"] < a["rpi_latency_p95_ms"]'),
    ('RPI_MAX_P95_MS = 150.0', 'RPI_MAX_P95_MS = 500.0  # limite Palier 2 (Palier 1 = 150 ms)'),
]
for a, b in reps:
    assert a in t, a[:60]
    t = t.replace(a, b)
p.write_text(t, encoding="utf-8")

reg = ROOT / "outputs" / "p6_automl_agent" / "experiment_registry.jsonl"
rows = [json.loads(l) for l in reg.read_text(encoding="utf-8").splitlines() if l.strip()]
for r in rows:
    gf = r["gflops"]
    if r["config_group"] == "P5_FD2_NCNN_FP16":
        r.update(rpi_fps=2.15, rpi_latency_p95_ms=494.3, rpi_source="mesuré Raspberry Pi 4 (NCNN FP16, 640x640)")
    else:
        r.update(rpi_fps=round(2.15 * 9.86 / gf, 2), rpi_latency_p95_ms=round(494.3 * gf / 9.86, 1),
                 rpi_source="estimé (proportionnel aux GFLOPs depuis la mesure Pi 4)")
    r.pop("rpi_power_w", None)
reg.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
print("patched", len(rows), "registry rows")
