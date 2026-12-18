# Deploying & Testing ECOVision 4.0 on Your Honor Smartphone

Why move from **Raspberry Pi 4 (`2.15 FPS`)** to an **Honor Smartphone (Android / MagicOS)**?
1. **GPU + NPU + Modern ARMv8.2/v9 Cores**: Raspberry Pi 4 has four 2019 Cortex-A72 CPU cores with no FP16 ISA and no AI GPU acceleration (`2.15 FPS` at `640×640`). An Honor smartphone has high-clock big cores with native FP16/INT8 SIMD **plus** an **Adreno / Mali GPU** (WebGPU, Vulkan, OpenCL) and **Android NNAPI NPU**.
2. **Allows a Stronger Student (`YOLO11s-seg`, `10.1M` params)**: Because the Honor phone is **5×–20× faster** than Raspberry Pi 4, you can deploy either **`YOLO11n-seg` (`2.86M` params, ultra-high FPS)** or **`YOLO11s-seg` (`10.1M` params, `85%+` accuracy target)** smoothly!

---

## Method 1 (Fastest — 60 Seconds): 100% On-Phone WebGPU + Live Honor Rear Camera

Runs inference **directly inside Chrome on your Honor phone** using `onnxruntime-web` (**WebGPU** on Honor's Adreno/Mali GPU, with automatic multi-threaded ARM SIMD WASM fallback) — **zero server GPU used during inference!**

1. Connect your laptop and your Honor smartphone to the **same Wi-Fi** (or turn on your Honor phone's mobile hotspot and connect your laptop to it).
2. On your laptop, run:
   ```powershell
   .\.venv\Scripts\python.exe scripts\launch_honor_phone_server.py
   ```
3. Open **Chrome** on your Honor phone and enter the printed URL:
   ```text
   https://<YOUR_PC_WIFI_IP>:8443/honor
   ```
   *(On first load, tap **Advanced → Proceed** once for the local self-signed HTTPS certificate — HTTPS unlocks both **WebGPU** and your **Honor Rear Camera**!)*
4. On your Honor phone:
   - Tap **📷 Live Honor Camera** to segment litter live in real time through your phone camera!
   - Tap **🏖️ Test Mahdia Sample** to test real unseen drone frames on the phone.
   - Tap **⚡ 60-Frame Phone Benchmark** to measure official **Phone FPS, `p50` ms, `p95` ms, and speedup vs RPi 4**, and tap **⬇️ Save JSON** (it also auto-saves to `honor_phone_deploy/honor_live_benchmark.json` on your PC!).

### Alternative via USB Cable (No Self-Signed Cert Prompt)
Enable **USB Debugging** on your Honor phone (`Settings → About phone → tap Build number 7 times → System & updates → Developer options → USB debugging`), plug in USB, and run:
```powershell
adb reverse tcp:8000 tcp:8000
.\.venv\Scripts\python.exe scripts\launch_honor_phone_server.py --http-only
```
Then open `http://localhost:8000/honor` in Chrome on your Honor phone.

---

## Method 2: Native C++ NCNN Vulkan GPU on Honor (30–60+ FPS Native Android / Termux)

Your exported NCNN package is ready in `honor_phone_deploy/models/ecovision_honor_ncnn_model/` (`model.ncnn.param` + `model.ncnn.bin`).

### Option 2A — Native Benchmark in Termux on Honor
Install **Termux** on your Honor phone, copy `honor_phone_deploy/` + sample images, and run:
```bash
pip install numpy opencv-python-headless ncnn
python3 honor_native_benchmark.py \
    --model models/ecovision_honor_ncnn_model \
    --images test_samples \
    --imgsz 416 --vulkan --threads 4 --frames 60
```

### Option 2B — Native Android Studio APK (`ncnn-android-yolo11-seg` Vulkan)
1. Clone nihui/Tencent's `ncnn-android-yolov8` / `yolo11-seg` Android Studio template.
2. Drop `honor_phone_deploy/models/ecovision_honor_ncnn_model/model.ncnn.param` and `model.ncnn.bin` (or the newly Colab-trained `YOLO11s-seg` export!) into `app/src/main/assets/`.
3. Set the 7 class names in `yolo11seg.cpp`:
   `{"Cardboard", "Fabrics", "Glass", "Metal", "Other", "Plastic", "Wood"}` and `opt.use_vulkan_compute = true;` (uses Honor's Adreno/Mali Vulkan GPU at `30–60+ FPS`!).
4. Or use `ecovision_honor_416_fp16.tflite` (automatically exported by the Google Colab notebook) with **Android TFLite GPU Delegate / NNAPI**.
