# ECOVision 4.0 — Playbook Victoire : Pitch 5 Minutes & Checklist Jury Raspberry Pi

## 1. Checklist Créneau Embarqué Raspberry Pi (Dimanche 6 déc., 9h00–12h00 · 15 min · 30 pts)

1. **Copier le dossier `raspberry_pi_deploy/`** (+ `datasets/ecovision_balanced/test/images` renommé en `test_samples_640`) sur la carte Raspberry Pi.
2. **Installation en 1 commande sur le Raspberry Pi** (à faire ce soir pour que demain matin tout soit 100 % hors-ligne et instantané !) :
   ```bash
   bash raspberry_pi_deploy/setup_raspberry_pi.sh
   ```
3. **Commande exacte à lancer devant le membre du jury** (résolution obligatoire `640×640`) :
   ```bash
   source .venv_rpi/bin/activate
   python3 raspberry_pi_deploy/rpi_jury_benchmark.py \
     --model raspberry_pi_deploy/models/ecovision_student_int8.onnx \
     --images test_samples_640 \
     --frames 120 --threads 4 --interactive
   ```
   *(Astuce : si vous avez aussi exporté le dossier NCNN ARM FP16 `ecovision_student_ncnn_model`, testez les deux ce soir sur votre Raspberry Pi et gardez celui qui affiche le meilleur FPS `≥ 10 FPS` et `p95 < 150 ms` ! À la fin des 120 images, tapez en direct la valeur en Watts lue sur le wattmètre USB du jury : le script calcule instantanément `J/image` et `FPS/W` et sauvegarde `p5_jury_live_results.json`.)*

---

## 2. Générer `ECOVision_4.0_predictions.json` dès que les organisateurs donnent le dossier Test

Dès que vous téléchargez le dossier d'images de test jamais vues des organisateurs (ex. `organizers_unseen_test/`), lancez :
```powershell
python src/p4_coco_submission_and_eval.py `
  --model raspberry_pi_deploy/models/ecovision_student_fp32.pt `
  --images organizers_unseen_test `
  --out submissions/ECOVision_4.0_predictions.json
```
*(Si les organisateurs fournissent un fichier squelette COCO `test_images.json` pour les `image_id`, ajoutez simplement `--coco-template test_images.json` — le script aligne automatiquement tous les `image_id` et `category_id` !)*

Puis créez l'archive finale unique à déposer sur Google Drive avant 13h00 :
```powershell
python scripts/package_final_submission_zip.py
```

---

## 3. Script Chronométré du Pitch de 5 Minutes (Dimanche 13h–16h)

- **0:00 – 0:45 | Le Diagnostic Forensique qui change tout (P1)** :
  > *"Bonjour au jury RIFTSI et INSTM. En auditant `TUN-MED-MAR-UAV-LITTER`, nous avons découvert pourquoi votre meilleur modèle `YOLO11n-seg` obtient 95 % en boîte mais chute de 8 points à 87 % en masque : vos polygones côtiers comptent jusqu'à 796 sommets, écrasés par les masques basse résolution `160×160`, avec un déséquilibre de 9,9 contre 1 qui persiste même dans `base2` (où nous avons aussi détecté 2 946 labels orphelins). Nous avons donc construit `ECOVision Balanced Base` : zéro fuite MD5/dHash et un ratio parfait de `1,01×` sur les 7 classes."*
- **0:45 – 2:00 | Notre Contribution Scientifique `Coastal-FD²` : Zéro Surcoût Embarqué (P2 & P3)** :
  > *"Comment distiller SAM 2.1 et DINOv2 sans alourdir l'élève d'un seul octet ? `Coastal-FD²` combine : (1) le raffinement polygonal par SAM 2.1 filtré par porte IoU `[0.70, 0.985]` pour ne jamais dériver sur la Posidonie, (2) des prototypes haute densité `320×320` (`stride 2`), et (3) un alignement cosinus pondéré avant-plan avec DINOv2 ViT-S/14 via un projecteur `1×1` jeté après l'entraînement. Résultat mesuré sur 3 seeds (jeu de test) : +4,4 points de mIoU et +3,6 points de mAP@50 en moyenne sur la baseline P2 (+6,8 mIoU pour le meilleur seed), avec exactement 0 FLOP ajouté à l'inférence !"*
- **2:00 – 3:00 | Preuve Embarquée Raspberry Pi & Agent Scientifique AutoML (P5 & P6)** :
  > *"Montrer le graphe de Pareto P6 et le workflow n8n. Mesure réelle Raspberry Pi 4 (NCNN FP16, 640×640) : 2,15 FPS, p95 = 494 ms, 243 Mo de RAM. Dire honnêtement que la Pi 4 est la limite (CPU Cortex-A72 sans FP16 natif, 74 °C atteints) et que le modèle est conçu léger (2,86 M params, 9,86 GFLOPs, 3,3 Mo en INT8) pour une Pi 5 ou un drone embarqué."*
- **3:00 – 4:30 | Démonstration Live : Simulateur de Mission Drone sur les 16 GCP de Mahdia (+10 Bonus)** :
  > *"Basculer sur l'application web `http://127.0.0.1:8000` -> Cliquer sur **Lancer Mission Drone Mahdia**. Montrer le drone survoler en temps réel Ghdhabna, Rejiche et Chebba à 15 m avec déduplication du recouvrement de 50 %, calcul de surface en $\text{cm}^2$ et déclenchement automatique de l'alerte éco-sensible INSTM protégeant les banquettes de Posidonia oceanica !"*
- **4:30 – 5:00 | Conclusion Impact National** :
  > *"De la fondation IA au Raspberry Pi embarqué sous un drone tunisien, ECOVision 4.0 transforme chaque pixel en décision écologique concrète pour le littoral méditerranéen. Merci !"*
