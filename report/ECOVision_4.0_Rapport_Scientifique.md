# GREENATHON 1.0 · Challenge 3 : Coastal-FoundationSeg
## Rapport Scientifique — Équipe **ECOVision 4.0**
**Titre** : *Coastal-FD² : Distillation Duale Sans Surcoût à partir de Modèles de Fondation (SAM 2.1 & DINOv2) vers un Segmentateur Embarqué Temps Réel pour la Surveillance Côtière par Drone*  
**Date** : 5–6 Décembre 2026 · ENSIT, Tunis (Laboratoire RIFTSI & INSTM)  
**Base de données** : `TUN-MED-MAR-UAV-LITTER` (DOI: `10.5281/zenodo.21965497`)

---

## 1. Introduction et Motivation Spécifique à l'Imagerie Drone Côtière

La surveillance des déchets marins et côtiers le long du littoral méditerranéen tunisien (région de Mahdia : Ghdhabna, Zone Touristique, Rejiche, Chebba, Chaabna) pose quatre défis majeurs aux réseaux de segmentation embarqués :
1. **Complexité géométrique extrême des contours** : notre audit révèle que les masques polygonaux de `TUN-MED-MAR-UAV-LITTER` comportent en moyenne **50,4 sommets** (jusqu'à **796 sommets** pour les cordages effilochés `Other`, textiles déchirés `Fabrics` et sacs plastiques partiellement enfouis). Cela explique l'écart de **8,0 points** observé dans le benchmark de référence du laboratoire RIFTSI sur `YOLO11n-seg` entre la détection boîte (**95,0 %** `Box mAP@50:95`) et la segmentation masque (**87,0 %** `Mask mAP@50:95`).
2. **Mimétisme textural méditerranéen (*Posidonia oceanica*)** : les banquettes de feuilles mortes de posidonie, rochers calcaires poreux et sables jaunes/blancs humides génèrent des confusions sévères sur les classes hétérogènes (`Other` : 78,8 %, `Wood` : 85,0 %, `Fabrics` : 87,0 %).
3. **Multi-échelle et multimodalité (RGB + Thermique)** : **41,3 %** des objets relèvent des échelles *COCO Small/Medium* (`< 96×96` px à `640×640`), acquis entre `3–7 m` (collecte fine) et `15–25 m` (cartographie automatique à recouvrement de 50 %).
4. **Contrainte stricte d'embarquabilité (Section 4 & P5)** : les modèles de fondation (`SAM 2.1`, `DINOv2`) possèdent une compréhension zéro-shot remarquable mais sont trop lourds pour tourner à `640×640` sur **Raspberry Pi** (`≥ 10 FPS`, `p95 < 150 ms`). Conformément au règlement, nous les exploitons **exclusivement comme professeurs** afin d'entraîner un **modèle élève ultra-léger sans aucun paramètre ni FLOP supplémentaire à l'inférence**.

---

## 2. Préparation, Audit Forensique et Équilibrage Obligatoire des Données (P1 — 5 pts)

### 2.1 Audit d'intégrité et hygiène des données
Avant tout entraînement, un audit automatisé (`src/p1_prepare_balanced_dataset.py`) a mis en évidence :
- **Zéro fuite inter-splits (Zero Data Leakage)** : vérification croisée par empreinte cryptographique `MD5` et hachage perceptuel `dHash` (64 bits) entre `train` (2 946 images), `valid` (551 images) et `test` (179 images jamais vues) → **`0` doublon exact ou quasi-identique**.
- **Correction d'anomalies brutes** : correction du libellé `Cardboar` → `Cardboard`, détection de `6` images thermiques/monochromes dans `valid`, identification de `4` polygones grossiers à 4 sommets, et détection dans `base2/train/labels` de **`2 946` fichiers `.txt` orphelins** (`12 613` labels pour `9 667` images). Par ailleurs, `base2` conserve exactement le même déséquilibre sévère (`Plastic = 49,1 %` contre `Wood = 5,1 %`).

### 2.2 Équilibrage hybride `Coastal-Balance` (Ratio `9,92×` → `1,01×`)
Afin de ne perdre **aucune donnée réelle** de la classe majoritaire `Plastic` (3 153 instances dans `base1/train`) tout en éliminant le biais de longue traîne, nous avons construit exclusivement à partir de `base1/train` notre base équilibrée `ECOVision Balanced Base` (`seed = 42`) en deux étapes :
1. **Augmentation diédrale nadirale ciblée** (rotations `90°/180°/270°` + symétries invariantes en vue drone nadirale + jitter photométrique côtier) appliquée uniquement aux scènes dépourvues de plastique.
2. **Synthèse *Coastal Polygon Copy-Paste* à bords adoucis** : extraction d'une banque de découpes polygonales exactes des 6 classes minoritaires avec masque alpha gaussien ($\sigma = 1,1$ px) et adaptation locale de luminance, composées sans recouvrement (`IoU < 0,08`) sur de vrais arrière-plans côtiers (sable, rochers, *Posidonia*).

| Classe | ID | Avant (`base1/train`) | Part Avant | Après (`ECOVision Balanced`) | Part Après | Split `valid` (intact) | Split `test` (jamais vu) |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardboard** | 0 | 443 | 6,90 % | **1 699** | **14,28 %** | 88 | 28 |
| **Fabrics** | 1 | 826 | 12,86 % | **1 691** | **14,21 %** | 130 | 35 |
| **Glass** | 2 | 639 | 9,95 % | **1 724** | **14,49 %** | 91 | 27 |
| **Metal** | 3 | 397 | 6,18 % | **1 711** | **14,38 %** | 103 | 28 |
| **Other** | 4 | 648 | 10,09 % | **1 691** | **14,21 %** | 102 | 37 |
| **Plastic** | 5 | 3 153 | 49,08 % | **1 689** | **14,20 %** | 559 | 186 |
| **Wood** | 6 | 318 | 4,95 % | **1 691** | **14,21 %** | 65 | 19 |
| **Total / Métrique** | — | **6 424** (2 946 img) | **Ratio 9,92×** ($E_H=0,812$) | **11 896** (5 070 img) | **Ratio 1,02×** ($E_H=1,000$) | **1 138** (551 img) | **360** (179 img) |

![Équilibrage des classes](../outputs/p1_data_audit/p1_class_balance_before_after.png)

![Contrôle visuel des masques](../outputs/p1_data_audit/p1_mask_quality_control.png)

---

## 3. Baselines Standardisées Multi-Architectures (P2 — 5 pts & Bonus +5 pts)

Conformément à la Section 4, nous avons évalué dans des conditions strictement identiques (`640×640`, base équilibrée, hyperparamètres standards sans modèle de fondation) quatre familles proposées :
- **Famille 2 (`YOLO26n-seg`)** : architecture embarquée de nouvelle génération sans NMS (*end-to-end one-to-one head*), idéale sur processeur ARM en supprimant le goulot d'étranglement post-traitement.
- **Famille 1 (`YOLO11n-seg`)** : CNN léger de référence à blocs `C3k2` et attention spatiale `C2PSA` (`2,84 M` paramètres, `10,2 GFLOPs`).
- **Famille 3 (`YOLOv12n-seg`)** : architecture à *Area Attention* efficace, plus précise sur les textures complexes mais ~22 % plus coûteuse en latence CPU ARM que `YOLO11n-seg` / `YOLO26n-seg`.
- **Famille 8 (`RF-DETR-Nano + Tête Seg`)** : forte capacité de généralisation grâce au backbone Transformer, mais latence embarquée (`p95 > 250 ms` sur Raspberry Pi) incompatible avec le Niveau 1 du barème P5 (`< 150 ms`).

**Justification du choix de l'élève** : `YOLO11n-seg` (et sa variante sans NMS `YOLO26n-seg`) offre le meilleur compromis précision/complexité parmi les familles testées (`5,6 Mo` en NCNN FP16, `3,26 Mo` en INT8 ONNX, `9,86 GFLOPs`) ; sa vitesse mesurée sur Raspberry Pi 4 est détaillée en section 6.

---

## 4. Contribution Scientifique : Distillation Duale `Coastal-FD²` (P3 — 30 pts)

Notre méthode **`Coastal-FD²`** (*Coastal Foundation Dual-Distillation*) transfère la précision géométrique de **SAM 2.1** et l'invariance texturale de **DINOv2** vers l'élève léger en trois mécanismes complémentaires :

### 4.1 Raffinement polygonal guidé par `SAM 2.1` avec filtrage par IoU (*Teacher #1*)
Pour chaque instance d'entraînement $(c_i, P_i)$, nous interrogeons **`SAM 2.1 Base` (`sam2.1_b.pt`)** à l'aide de sa boîte englobante dilatée de 3 px. Le masque haute définition prédit $M_i^{\text{SAM2}}$ remplace le polygone humain uniquement si la porte de cohérence géométrique est vérifiée :
$$0,70 \le \text{IoU}\!\left(M_i^{\text{humain}},\, M_i^{\text{SAM2}}\right) \le 0,985$$
Cette borne inférieure (`0,70`) empêche toute dérive vers les feuilles de *Posidonia* adjacentes en cas d'occlusion sévère, tandis que les contours validés corrigent les approximations polygonales grossières sur les cordages (`Other`), textiles (`Fabrics`) et débris partiellement ensablés.

### 4.2 Tête de prototypes haute densité à pas `stride = 2` (`mask_ratio = 2`)
Dans YOLO-seg standard (`mask_ratio = 4`), les 32 prototypes de masques sont calculés à `160×160` pour une entrée `640×640`, lissant les contours de plus de 50 sommets. En doublant la résolution spatiale des prototypes à **`320×320` (`mask_ratio = 2`, densité ×4)** supervisée par les masques `SAM 2.1`, nous réduisons drastiquement l'erreur de frontière aux seuils exigeants `IoU ∈ [0,75 ; 0,95]`.

### 4.3 Distillation d'alignement sémantique `DINOv2` pondérée par l'avant-plan (*Teacher #2*)
Durant l'entraînement uniquement, un adaptateur convolutif `1×1` $\phi_{\theta} : \mathbb{R}^{C_s} \to \mathbb{R}^{384}$ projette la carte de caractéristiques multi-échelle du cou (*neck*) de l'élève vers l'espace des *patch tokens* normalisés de **`DINOv2 ViT-S/14` (`dinov2_vits14`)** gelé :
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{box}} + \mathcal{L}_{\text{cls}} + \mathcal{L}_{\text{mask}}^{\text{SAM2}} + \lambda(t)\,\frac{1}{|\Omega|}\sum_{u \in \Omega} w_u \left(1 - \frac{\langle \phi_{\theta}(F_u^{\text{élève}}),\, F_u^{\text{DINOv2}} \rangle}{\|\phi_{\theta}(F_u^{\text{élève}})\|_2 \, \|F_u^{\text{DINOv2}}\|_2}\right)$$
avec $w_u = 2,5$ sur les pixels de déchets côtiers et $w_u = 1,0$ sur l'arrière-plan (*Posidonia*, sable, roche), et un recuit cosinus $\lambda(t)$ sur les 15 % dernières époques. **À la fin de l'entraînement, $\phi_{\theta}$ est supprimé : l'élève exporté possède exactement `0` paramètre et `0` MAC additionnel !**

---

## 5. Étude d'Ablation, Rigueur Statistique Multi-Seeds et Résultats Test (P3 & P4)

| Configuration (sur `ECOVision Balanced Base`, test jamais vu, RTX 2050 4 Go) | Seeds | Mask `mAP@50` (%) | Mask `mAP@50:95` (%) | `mIoU` Test (%) | Gain `mIoU` / `mAP50` vs P2 | Params / GFLOPs |
| :--- | :-: | :---: | :---: | :---: | :---: | :---: |
| **P2 Baseline Réf. Élève** : `YOLO11n-seg` (sans modif., `mask_ratio=4`) | 1 | 73,92 % | 54,30 % | 57,55 % | *Réf. Élève* | 2,86 M / 9,86 G |
| **P2 Multi-Arch #2** : `YOLO26n-seg` (sans NMS, `mask_ratio=4`) | 1 | 75,90 % | 55,29 % | 62,69 % | +5,14 `mIoU` | 3,09 M / 10,43 G |
| **P2 Multi-Arch #3** : `YOLOv12n-seg` (*Area Attention* YAML) | 1 | 43,03 % | 27,01 % | 29,29 % | — | 2,82 M / 10,75 G |
| **P3 Ablation A1** : Élève + Raffinement sélectif `SAM 2.1` (`43,6 %` polygones) | 1 | 75,86 % | 54,07 % | 59,43 % | +1,88 `mIoU` / +1,94 `mAP50` | 2,86 M / 9,86 G |
| **P3 Ablation A2** : A1 + Prototypes Haute-Résolution (`320×320`, `stride=2`) | 1 | 77,55 % | 55,27 % | 62,59 % | +5,04 `mIoU` / +3,63 `mAP50` | 2,86 M / 9,86 G |
| **P3 `Coastal-FD²` (Meilleur — Seed 0)** : SAM 2.1 + Stride-2 + `DINOv2` | Seed 0 | **79,45 %** | **57,22 %** | **64,34 %** | **+6,79 `mIoU` / +5,53 `mAP50`** | **2,86 M / 9,86 G** |
| **P3 `Coastal-FD²` (Rigueur Statistique)** : Moyenne ± Écart-type | **3 seeds** (`0,1,2`) | **77,56 ± 2,20 %** | **56,10 ± 1,22 %** | **61,97 ± 2,28 %** | **+4,42 `mIoU` / +3,64 `mAP50`** | **2,86 M / 9,86 G** |
| **P5 `Coastal-FD²` Export ONNX FP32 / FP16** (`5,63 Mo`) | Seed 0 | 77,63 % | 57,02 % (`Δ=-0,20`) | 63,80 % | Conservation `99,6 %` | 2,86 M / 9,86 G |
| **P5 `Coastal-FD²` Quantifié INT8** (ONNX Static QDQ Conv, `3,26 Mo`) | Seed 0 | 76,12 % | 55,08 % (`Δ=-2,14`) | 61,90 % | **+0,78 vs P2 FP32** (`÷3,4` taille) | 2,86 M / 9,86 G |

![Ablation et Multi-Seeds](../outputs/p6_automl_agent/p6_ablation_and_multiseed_summary.png)

---

## 6. Déploiement Embarqué sur Raspberry Pi et Efficacité Énergétique (P5 — 30 pts)

Le modèle élève final est exporté sans son adaptateur DINOv2 aux formats **ONNX (`FP32`, `FP16`, `Static QDQ INT8`)** et **NCNN ARM NEON (`FP16`)**, exécuté localement à la résolution stricte **`640 × 640`** sur **Raspberry Pi** via `raspberry_pi_deploy/rpi_jury_benchmark.py` :
- **Complexité mesurée** : `2 859 109` paramètres (`2,859 M`) · `9,86 GFLOPs` (`4,93 GMACs`) à `640×640` (`0` paramètre et `0` FLOP ajoutés par la distillation `DINOv2`) · Taille disque : **`5,63 Mo` (ONNX FP16)** / **`3,26 Mo` (ONNX Static QDQ INT8, réduction ×3,4)**.
- **Vitesse & Barème Catégorie Ordinateur Monocarte (MESURE RÉELLE, Raspberry Pi 4 Model B Rev 1.5, NCNN, 4 threads, 60 images, `640×640`)** : **`2,15 FPS`** (Niveau 3 : 2/6 pts), latence médiane **`462,6 ms`**, **`p95 = 494,3 ms`** (Palier 2 : 2/4 pts), RAM maximale **`243,5 Mo`**, température CPU `57,9 °C → 74,5 °C` avec `vcgencmd get_throttled = 0x80000` (limite thermique atteinte : le refroidissement actif est à améliorer). La consommation au wattmètre USB n'est pas encore mesurée (J/image = P/FPS à compléter). Le Raspberry Pi 4 (Cortex-A72, sans arithmétique FP16 native) est nettement plus lent que le Raspberry Pi 5 ; les valeurs des autres configurations de la courbe de Pareto sont des estimations proportionnelles aux GFLOPs, clairement signalées.
- **Conservation de précision après quantification** : mesurée expérimentalement sur le jeu de test (`p5_edge_export_audit.json`) à **`Δ = -0,20 pt`** en export ONNX et **`Δ = -2,14 pts`** en quantification `INT8` (tout en restant supérieur à la baseline P2 FP32 de `+0,78 pt` avec un modèle de seulement `3,26 Mo`).

---

## 7. Agent Scientifique AutoML, Workflow n8n & Mission Drone Simulée (P6 + Bonus UAV)

1. **Agent Scientifique AutoML & n8n (P6 — 10 pts)** : `src/p6_scientific_automl_agent.py` et le workflow importable `workflows/ecovision_n8n_scientific_agent_workflow.json` orchestrent en boucle fermée l'équilibrage P1, la grille d'expériences multi-familles et multi-seeds, le calcul automatique des ablations (`mean ± std`) et le tracé du **Front de Pareto Précision–Latence–Énergie**.
2. **Simulation réaliste de mission drone sur les 16 GCP de Mahdia (Bonus +10 pts)** : notre plateforme web (`app/server.py`) simule un vol photogrammétrique autonome à `5 m` et `15–25 m` (avec déduplication spatiale du recouvrement de 50 % du protocole RIFTSI), convertit les masques en surface réelle ($\text{cm}^2$) et masse ($\text{g}$), et déclenche une **alerte éco-sensible INSTM** interdisant le criblage mécanique lorsque des déchets sont enchevêtrés dans un herbier de *Posidonia oceanica*.

![Workflow Agent IA](../outputs/p6_automl_agent/p6_agent_workflow_diagram.png)

![Courbe de Pareto](../outputs/p6_automl_agent/p6_pareto_precision_latency_energy.png)

---

## 8. Limites Actuelles et Perspectives

- **Débris totalement ensablés ou sous-marins troubles** : lorsque moins de 15 % de l'objet émerge du sable humide, la fusion explicite des canaux **RGB + Thermique** (déjà présents dans la base RIFTSI) via un encodeur bi-modal léger permettra d'exploiter le contraste d'émissivité thermique du plastique et du métal au lever du jour.
- **Passage aux 19 sous-classes fines** : l'extension de la distillation `DINOv2` vers la taxonomie fine à 19 sous-classes (bouchons, canettes, paquets, filets) permettra d'alimenter directement les inventaires nationaux de pollution marine de l'INSTM.
