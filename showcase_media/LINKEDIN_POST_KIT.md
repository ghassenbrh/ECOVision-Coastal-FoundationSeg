# LinkedIn Launch Kit — ECOVision 4.0 (`Coastal-FoundationSeg`)

## Recommended Media Attachment Order
1. **`showcase_media/uav_mahdia_mission_demo.mp4`** — Native LinkedIn video (autoplays in feed — strongest hook!)
2. **`showcase_media/architecture_banner_linkedin.png`** — Visual summary of Foundation Teachers → Mobile Student → Edge AI
3. **`showcase_media/hero_comparison_grid.png`** — Raw Drone Frame vs. RIFTSI Ground Truth vs. Baseline vs. `Coastal-FD²`
4. **A live screenshot/photo of your Honor Smartphone** running the WebGPU live camera segmentation!

---

## Ready-to-Post Draft (English)

How do you get the segmentation power of **Meta SAM 2.1** and **DINOv2** onto a drone or smartphone when foundation models are 100× too heavy for edge hardware?

Make them **teachers during training only** — and ship a **5.6 MB student** with **zero extra inference FLOPs**.

Starting at **Greenathon 1.0** (organized by **ENSIT — RIFTSI Laboratory & INSTM**) on the `TUN-MED-MAR-UAV-LITTER` coastal drone dataset, I built and open-sourced **ECOVision 4.0 (`Coastal-FoundationSeg`)** to map plastic, glass, nets, and marine debris across Tunisian beaches while protecting *Posidonia oceanica* seagrass habitats.

### What we built & measured (100% leak-free unseen test split, 179 drone frames):
- **Forensic Data Hygiene First**: MD5 + perceptual hashing uncovered 2,946 orphan labels and 1,957 train/eval split duplicates in the raw augmented release — quarantining them while harvesting 7,709 clean coastal frames and fixing a 9.9:1 class imbalance via feathered polygon Copy-Paste.
- **Zero-Overhead Foundation Distillation**: Selective IoU-gated **SAM 2.1** polygon refinement + foreground-weighted **DINOv2** feature alignment + Stride-2 (`320×320`) mask prototypes + **Multi-Scale Mask-Probability Fusion**, reaching **79.5% Mask mAP@50**, **73.6% COCO Mask mAP@75**, **63.9% COCO Mask mAP@50:95**, and **64.3% mIoU** from a 4 GB laptop training budget (with a full `YOLO11m -> YOLO11s` Google Colab GPU pipeline included to push past 85%+).
- **3-Tier Hardware Deployment**:
  - **Laptop NVIDIA RTX 2050 (FP16 CUDA)**: **77.9 FPS** (`12.8 ms/frame`) powering a live 16-GCP Mahdia UAV survey simulator.
  - **Honor Smartphone (On-Device WebGPU / NCNN Vulkan)**: Zero-install mobile browser PWA running ONNX models directly on the phone's Adreno GPU with live rear camera & 1-tap latency benchmarking.
  - **Raspberry Pi 4 (ARM NEON NCNN FP16)**: **2.15 FPS** at full `640×640` in `243 MB` RAM with only `-0.25%` quantization mAP loss.

Full open-source repository, 1-click Google Colab GPU training notebook, and mobile WebGPU app:
🔗 https://github.com/ghassenbrh/ECOVision-Coastal-FoundationSeg
📱 Live Mobile WebGPU Demo (GitHub Pages): https://ghassenbrh.github.io/ECOVision-Coastal-FoundationSeg/honor_phone_deploy/pwa/

Huge thanks to **Prof. Hassene Seddik**, **Moataz Harrazi**, **RIFTSI Laboratory (ENSIT)**, and **INSTM** for releasing the `TUN-MED-MAR-UAV-LITTER` benchmark dataset!

#ComputerVision #EdgeAI #DeepLearning #YOLO #SAM2 #DINOv2 #WebGPU #MobileAI #UAV #Sustainability #Mediterranean #Tunisia #ENSIT

---

## Version Prête à Publier (Français)

Comment embarquer la précision de **SAM 2.1** et **DINOv2** sur un drone ou un smartphone alors que les modèles de fondation sont beaucoup trop lourds pour l'Edge AI ?

En les utilisant **uniquement comme professeurs pendant l'entraînement**, pour distiller leurs connaissances dans un **modèle élève de 5,6 Mo** avec **zéro surcoût de calcul à l'inférence**.

Initié lors du **Greenathon 1.0 (ENSIT — Laboratoire RIFTSI & INSTM)** sur la base drone `TUN-MED-MAR-UAV-LITTER`, j'ai développé et publié en open-source **ECOVision 4.0 (`Coastal-FoundationSeg`)** pour segmenter les déchets marins (plastique, verre, filets/cordages, bois…) sur les côtes de Mahdia tout en protégeant les banquettes de *Posidonia oceanica*.

### Résultats mesurés (jeu de test 100 % jamais vu, 0 fuite MD5/dHash, 179 images) :
- **Audit forensique & équilibrage** : Détection de 2 946 labels orphelins et isolation stricte des fuites inter-splits, récupération de 7 709 images côtières propres et rééquilibrage `9,9:1 → 1,02:1` par synthèse polygonale Copy-Paste.
- **Distillation de fondation sans surcoût** : Raffinement polygonal sélectif **SAM 2.1** + alignement de représentations **DINOv2** + prototypes haute résolution `320×320` + fusion multi-échelle → **79,5 % Mask mAP@50**, **73,6 % COCO Mask mAP@75**, **63,9 % COCO Mask mAP@50:95** et **64,3 % mIoU** (avec un notebook Google Colab GPU clé en main `YOLO11m → YOLO11s` visant 85 %+).
- **Déploiement multi-cibles mesuré** :
  - **PC Portable NVIDIA RTX 2050 (FP16 CUDA)** : **77,9 FPS** (`12,8 ms`) avec simulateur de mission drone sur les 16 GCP de Mahdia.
  - **Smartphone Honor (WebGPU embarqué / NCNN Vulkan)** : Application mobile exécutant l'inférence directement sur le GPU Adreno du téléphone avec caméra arrière en direct.
  - **Raspberry Pi 4 (NCNN FP16 ARM NEON)** : **2,15 FPS** en `640×640` dans `243 Mo` de RAM (`-0,25 %` de perte mAP seulement).

Code open-source, notebook Google Colab et démo mobile WebGPU :
🔗 https://github.com/ghassenbrh/ECOVision-Coastal-FoundationSeg
📱 Démo Mobile WebGPU en direct : https://ghassenbrh.github.io/ECOVision-Coastal-FoundationSeg/honor_phone_deploy/pwa/

Merci au **Prof. Hassene Seddik**, à **Moataz Harrazi**, au **Laboratoire RIFTSI (ENSIT)** et à l'**INSTM** pour ce jeu de données de référence !

#IA #ComputerVision #EdgeAI #DeepLearning #YOLO #SAM2 #DINOv2 #WebGPU #Drone #Environnement #Tunisie #ENSIT
