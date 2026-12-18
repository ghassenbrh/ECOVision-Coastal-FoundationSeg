"""
GREENATHON 1.0 - Challenge 3: Coastal-FoundationSeg
Team: ECOVision 4.0
Part P5 (30/30 pts): Edge Export (ONNX FP32/FP16/INT8 + NCNN ARM64),
Complexity Profiling (Params, GFLOPs, GMACs, Size MB), and Quantization mAP Retention Audit.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / "outputs" / "ultralytics_cfg"))

import cv2
import numpy as np


def imread_unicode(path: Path) -> np.ndarray | None:
    try:
        buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def quantize_onnx_int8(fp32_onnx_path: Path, int8_onnx_path: Path, calib_images_dir: Path | None, imgsz: int = 640):
    """Quantize ONNX model to INT8 (static QDQ with coastal calibration images if available, else dynamic)."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic, quantize_static
    import onnxruntime as ort

    sess = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    if calib_images_dir and calib_images_dir.exists():
        img_paths = sorted(
            [p for p in calib_images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )[:128]

        class CoastalCalibReader(CalibrationDataReader):
            def __init__(self, paths, in_name, size):
                self.paths = paths
                self.in_name = in_name
                self.size = size
                self.idx = 0

            def get_next(self):
                while self.idx < len(self.paths):
                    p = self.paths[self.idx]
                    self.idx += 1
                    im = imread_unicode(p)
                    if im is None:
                        continue
                    im_r = cv2.resize(im, (self.size, self.size))
                    im_rgb = cv2.cvtColor(im_r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    blob = np.transpose(im_rgb, (2, 0, 1))[None, ...]
                    return {self.in_name: blob}
                return None

        try:
            reader = CoastalCalibReader(img_paths, input_name, imgsz)
            quantize_static(
                model_input=str(fp32_onnx_path),
                model_output=str(int8_onnx_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                op_types_to_quantize=["Conv"],
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=False,
            )
            print(f"[P5] Static QDQ INT8 ONNX quantized on {len(img_paths)} coastal images -> {int8_onnx_path}")
            return "static_QDQ_INT8"
        except Exception as e:
            print(f"[P5] Static INT8 fallback to Dynamic INT8 ({e})")

    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(int8_onnx_path),
        weight_type=QuantType.QUInt8,
    )
    print(f"[P5] Dynamic INT8 ONNX exported -> {int8_onnx_path}")
    return "dynamic_INT8"


def export_and_audit_edge_models(
    pt_path: Path,
    data_yaml: Path | None,
    calib_dir: Path | None,
    out_dir: Path,
    imgsz: int = 640,
):
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[P5] Loading trained Student model: {pt_path}")
    model = YOLO(str(pt_path), task="segment")

    # 1. Complexity metrics (Parameters, GFLOPs, GMACs)
    params = int(get_num_params(model.model))
    gflops = float(get_flops(model.model, imgsz=imgsz))
    gmacs = gflops / 2.0
    pt_size_mb = round(pt_path.stat().st_size / (1024 * 1024), 2)

    shutil.copy2(pt_path, out_dir / "ecovision_student_fp32.pt")

    # 2. Export ONNX FP32 (opset 17, simplified for ARM64 ONNX Runtime)
    onnx_fp32_exported = Path(model.export(format="onnx", imgsz=imgsz, half=False, simplify=True, opset=17))
    onnx_fp32_dst = out_dir / "ecovision_student_fp32.onnx"
    shutil.copy2(onnx_fp32_exported, onnx_fp32_dst)

    # 3. Export ONNX FP16 (lightweight storage & mobile/GPU/ARMv8.2-FP16 acceleration)
    onnx_fp16_dst = out_dir / "ecovision_student_fp16.onnx"
    try:
        import onnx
        from onnxconverter_common import float16
        m_proto = onnx.load(str(onnx_fp32_dst))
        m_fp16 = float16.convert_float_to_float16(m_proto, keep_io_types=True)
        onnx.save(m_fp16, str(onnx_fp16_dst))
    except Exception:
        onnx_fp16_exp = Path(model.export(format="onnx", imgsz=imgsz, half=True, simplify=True, opset=17))
        shutil.copy2(onnx_fp16_exp, onnx_fp16_dst)

    # 4. Export ONNX INT8 Quantized
    onnx_int8_dst = out_dir / "ecovision_student_int8.onnx"
    quant_mode = "none"
    try:
        quant_mode = quantize_onnx_int8(onnx_fp32_dst, onnx_int8_dst, calib_dir, imgsz=imgsz)
    except Exception as e:
        print(f"[P5] INT8 quantization skipped ({e})")

    # 5. Export NCNN FP16 (Fastest ARM NEON backend for Raspberry Pi 4 & Pi 5!)
    ncnn_dst = out_dir / "ecovision_student_ncnn_model"
    ncnn_ready = False
    try:
        ncnn_exp = Path(model.export(format="ncnn", imgsz=imgsz, half=True))
        if ncnn_dst.exists():
            shutil.rmtree(ncnn_dst)
        shutil.copytree(ncnn_exp, ncnn_dst)
        ncnn_ready = True
        print(f"[P5] Exported ARM NEON NCNN FP16 package -> {ncnn_dst}")
    except Exception as e:
        print(f"[P5] Note: NCNN export on host skipped ({e}) - can export directly on Pi or Kaggle")

    # 6. Measure mAP retention before vs after quantization (FP32 vs FP16 vs INT8)
    accuracy_audit = {}
    if data_yaml and data_yaml.exists():
        print("[P5] Measuring quantization precision retention (FP32 vs FP16 vs INT8)...")
        variants = [("FP32_PyTorch", pt_path), ("FP32_ONNX", onnx_fp32_dst)]
        if ncnn_ready:
            variants.append(("FP16_NCNN_ARM", ncnn_dst))
        if onnx_int8_dst.exists():
            variants.append(("INT8_ONNX", onnx_int8_dst))

        base_mask_map = None
        for vname, vpath in variants:
            try:
                v_model = YOLO(str(vpath), task="segment")
                val_res = v_model.val(data=str(data_yaml), split="test", imgsz=imgsz, batch=1, verbose=False)
                m_map50_95 = round(float(val_res.seg.map) * 100.0, 2)
                m_map50 = round(float(val_res.seg.map50) * 100.0, 2)
                b_map50_95 = round(float(val_res.box.map) * 100.0, 2)
                if base_mask_map is None:
                    base_mask_map = m_map50_95
                accuracy_audit[vname] = {
                    "mask_mAP50_95": m_map50_95,
                    "mask_mAP50": m_map50,
                    "box_mAP50_95": b_map50_95,
                    "delta_mask_mAP50_95": round(m_map50_95 - base_mask_map, 2),
                }
            except Exception as e:
                print(f"[P5] Eval warning on {vname}: {e}")

    sizes_mb = {
        "pt_fp32_mb": pt_size_mb,
        "onnx_fp32_mb": round(onnx_fp32_dst.stat().st_size / (1024 * 1024), 2) if onnx_fp32_dst.exists() else None,
        "onnx_fp16_mb": round(onnx_fp16_dst.stat().st_size / (1024 * 1024), 2) if onnx_fp16_dst.exists() else None,
        "onnx_int8_mb": round(onnx_int8_dst.stat().st_size / (1024 * 1024), 2) if onnx_int8_dst.exists() else None,
        "ncnn_fp16_mb": round(
            sum(f.stat().st_size for f in ncnn_dst.glob("*") if f.is_file()) / (1024 * 1024), 2
        ) if ncnn_ready else None,
    }

    report = {
        "team": "ECOVision 4.0",
        "input_resolution": f"{imgsz}x{imgsz}",
        "complexity": {
            "parameters": params,
            "parameters_millions": round(params / 1e6, 3),
            "GFLOPs_at_640": round(gflops, 2),
            "GMACs_at_640": round(gmacs, 2),
        },
        "model_sizes_mb": sizes_mb,
        "int8_quantization_mode": quant_mode,
        "quantization_accuracy_retention": accuracy_audit,
    }
    report_path = out_dir / "p5_edge_export_audit.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[P5] Saved complete edge export & quantization report -> {report_path}")
    return report


def export_honor_smartphone_bundle(pt_path: Path, honor_models_dir: Path, export_tflite: bool = True):
    """
    Export multi-resolution Honor Smartphone (Android ARM64 / Adreno / Mali GPU / WebGPU) bundle:
      - ecovision_honor_416.onnx   (416x416, 2.37x fewer FLOPs -> real-time live Honor camera)
      - ecovision_honor_480.onnx   (480x480, balanced mobile mode)
      - ecovision_student_fp32.onnx (640x640, high-detail UAV survey mode)
      - ecovision_honor_ncnn_416_model/ & ecovision_honor_ncnn_640_model/ (NCNN Vulkan GPU Android)
      - ecovision_honor_fp16.tflite (optional TFLite GPU Delegate / Android NNAPI when TF/LiteRT installed)
    """
    from ultralytics import YOLO

    honor_models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pt_path, honor_models_dir / "ecovision_student_fp32.pt")
    exported_files = {}

    for sz, fname in [(416, "ecovision_honor_416.onnx"), (480, "ecovision_honor_480.onnx"), (640, "ecovision_student_fp32.onnx")]:
        m = YOLO(str(pt_path), task="segment")
        ox = Path(m.export(format="onnx", imgsz=sz, half=False, simplify=True, opset=17))
        dst = honor_models_dir / fname
        shutil.copy2(ox, dst)
        exported_files[fname] = round(dst.stat().st_size / (1024 * 1024), 2)
        print(f"[Honor Export] Ready: {dst} ({exported_files[fname]} MB)")

    for sz in (416, 640):
        try:
            m = YOLO(str(pt_path), task="segment")
            nx = Path(m.export(format="ncnn", imgsz=sz, half=True))
            ndst = honor_models_dir / f"ecovision_honor_ncnn_{sz}_model"
            if ndst.exists():
                shutil.rmtree(ndst)
            shutil.copytree(nx, ndst)
            exported_files[ndst.name] = round(sum(f.stat().st_size for f in ndst.glob("*") if f.is_file()) / (1024 * 1024), 2)
            print(f"[Honor Export] Ready NCNN Vulkan/ARMv8.2-FP16 ({sz}px): {ndst}")
        except Exception as e:
            print(f"[Honor Export] NCNN {sz}px skipped ({e})")

    if export_tflite:
        try:
            m = YOLO(str(pt_path), task="segment")
            tf_exp = Path(m.export(format="tflite", imgsz=416, half=True))
            tfdst = honor_models_dir / "ecovision_honor_416_fp16.tflite"
            shutil.copy2(tf_exp, tfdst)
            exported_files[tfdst.name] = round(tfdst.stat().st_size / (1024 * 1024), 2)
            print(f"[Honor Export] Ready Android TFLite FP16 (GPU Delegate / NNAPI): {tfdst}")
        except Exception as e:
            print(f"[Honor Export] Note: TFLite export skipped locally ({e}) — exports automatically on Google Colab where TensorFlow is pre-installed.")

    manifest = {
        "target_device": "Honor Smartphone (Android MagicOS — Adreno/Mali GPU, WebGPU, NCNN Vulkan, TFLite NNAPI)",
        "source_checkpoint": str(pt_path),
        "exported_packages_mb": exported_files,
    }
    (honor_models_dir / "honor_export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECOVision 4.0 - P5 Edge Export & Quantization Suite (Honor Phone + Embedded)")
    parser.add_argument("--model", type=str, required=True, help="Trained Student .pt weights")
    parser.add_argument("--data", type=str, default="datasets/ecovision_balanced/data.yaml", help="data.yaml for quantization mAP drop check")
    parser.add_argument("--calib-images", type=str, default="datasets/ecovision_balanced/valid/images", help="Calibration images directory for static INT8")
    parser.add_argument("--out-dir", type=str, default="raspberry_pi_deploy/models", help="Output folder for exported models")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--honor-mobile", action="store_true", help="Export Honor Smartphone multi-res (416/480/640) ONNX + NCNN Vulkan + TFLite bundle into honor_phone_deploy/models")
    parser.add_argument("--honor-dir", type=str, default="honor_phone_deploy/models")
    args = parser.parse_args()

    if args.honor_mobile:
        export_honor_smartphone_bundle(Path(args.model), Path(args.honor_dir))
    else:
        export_and_audit_edge_models(
            pt_path=Path(args.model),
            data_yaml=Path(args.data) if args.data else None,
            calib_dir=Path(args.calib_images) if args.calib_images else None,
            out_dir=Path(args.out_dir),
            imgsz=args.imgsz,
        )
