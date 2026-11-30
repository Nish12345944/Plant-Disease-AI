# Corn Plant Phenotyping System (Zea mays L.)

A modular, multi-stage computer vision and phenotyping framework for maize, integrated as an independent module alongside the plant disease prediction pipeline.

---

## 1. Project Objective

The Corn Plant Phenotyping module aims to quantify holistic and component-level maize traits throughout the entire crop lifecycle:
- **Structural Detection & Counting:** Real-time identification of whole plants, leaves, stems, tassels, ears, silks, and kernels.
- **Instance & Semantic Segmentation:** Boundary delineation of overlapping leaves, stem thickness, and disease/damage severity index.
- **Temporal Tracking & Emergence:** Tracking leaf emergence rate, organ growth kinetics, and vegetative collar staging ($V_1 \dots V_T$).
- **Physiological Quality Assessment:** Chlorophyll/greenness metrics, senescence progression, and drought/lodging vulnerability.
- **Productivity & Yield Estimation:** Biomass projection, ear count per plant, and kernel row density.

---

## 2. Module Architecture & Responsibilities

The system is structured into self-contained submodules:

```
corn_phenotyping/
├── datasets/                 # Local dataset repository (ignored in git)
│   ├── raw/                  # Original unmodified downloads (e.g., UNL-CPPD)
│   ├── processed/            # Cleaned, standardized, normalized imagery
│   ├── annotations/          # Ground truth bounding boxes, masks, metadata
│   ├── splits/               # Train, validation, test partitioned manifests
│   └── metadata/             # Image dimensions, camera params, timestamps
├── detection/                # Object detection (Faster R-CNN, YOLO, RT-DETR)
├── segmentation/             # Instance & semantic masks (Mask R-CNN, SegFormer)
├── tracking/                 # Multi-frame association (ByteTrack, temporal graph)
├── growth_stage/             # Vegetative (VE-VT) & Reproductive (R1-R6) staging
├── quality_assessment/       # Greenness, canopy vigor, chlorophyll indexing
├── productivity/             # Ear counting, kernel estimation, biomass proxy
├── evaluation/               # Benchmark metrics (mAP, IoU, Dice, MOTA)
├── training/                 # Model training scripts, pipelines, and losses
├── configs/                  # Annotation taxonomies and hyperparameter configs
├── scripts/                  # Dataset auditing, verification, and preparation tools
└── reports/                  # Generated audit reports, manifests, and documentation
```

### Module Responsibilities

| Module | Core Responsibility | Input | Output |
| :--- | :--- | :--- | :--- |
| `detection` | Component localization & population counting | RGB images / frames | Bounding boxes `[x1, y1, x2, y2]`, class ID, score |
| `segmentation` | Pixel-level boundaries of organs and lesions | Cropped or full ROIs | Instance polygonal masks & semantic label rasters |
| `tracking` | Organ temporal consistency across sequential days | Multi-day image sequences | Track IDs per leaf/plant, leaf appearance order |
| `growth_stage` | Biological developmental staging | Multi-organ detections | Staging classification (e.g. $V_3$, $V_6$, $R_1$) |
| `quality_assessment` | Physiological vigor & pathology severity | Segmented leaf masks | Chlorophyll index, necrotic area %, health score |
| `productivity` | Agronomic yield component modeling | Detected ears & kernels | Ear count, kernel density, estimated yield index |
| `evaluation` | Rigorous statistical validation | Predictions vs. ground truth | Precision, Recall, mAP@50-95, mIoU, Dice |
| `training` | Repeatable training pipelines | Data manifests & configs | Checkpoints, logs, training curves |

---

## 3. Dataset Directory Structure

Datasets are kept in `corn_phenotyping/datasets/` and isolated from core application files:

```
corn_phenotyping/datasets/
├── raw/                      # Active raw datasets
│   ├── openear_base/         # OpenEar 919 base ear images and binary masks
│   ├── openear_augmented/    # OpenEar 3,859 augmented ear images and masks
│   ├── MTC-303/              # 303 maize tassel images and binary masks
│   ├── maize-Redmi-61/       # 61 smartphone field tassel images and masks
│   └── MrMT-1000/            # 1,000 unlabelled field images (pretraining/OOD)
├── archive/                  # Non-active datasets preserved read-only
│   └── unl_cppd/             # UNL-CPPD (archived per Phase 2B directive)
├── processed/                # Preprocessed images (resized, EXIF-corrected)
├── annotations/              # Reconciled annotations in COCO or Pascal VOC format
├── splits/                   # Manifests: train.csv, val.csv, test.csv
└── metadata/                 # Sensor metadata, camera calibrations, daily logs
```

---

## 4. Dataset Preparation Workflow

1. **Acquisition:** Download raw datasets to `corn_phenotyping/datasets/raw/`.
2. **Extraction & Auditing:** Extract Parquet/archives without resizing or synthetic modifications.
3. **Integrity Audit:** Execute `audit_dataset.py` to identify corrupted or unreadable images and build `dataset_manifest.csv`.
4. **Duplicate Detection:** Execute `detect_duplicates.py` to discover exact duplicates via SHA-256 without modifying files.
5. **Annotation Inspection:** Execute `inspect_annotations.py` to audit labels, bounding boxes, masks, and image-annotation alignments.
6. **Unified Report:** Execute `generate_dataset_report.py` to generate an executive Markdown and JSON summary under `reports/`.
7. **Harmonization & Split:** Reconcile class labels to `configs/dataset_mapping.yaml` and create split manifests under `splits/`.

---

## 5. Annotation Strategy

Configured in [`configs/annotation_classes.yaml`](./configs/annotation_classes.yaml) and [`configs/dataset_mapping.yaml`](./configs/dataset_mapping.yaml):

| Class | Category | Supplying Datasets | Annotation Format | Phenotyping Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Ear / Cob** | Reproductive | `openear_base`, `openear_augmented` | Binary Semantic Mask | Whole-ear segmentation, ear length, ear width, ear count |
| **Tassel** | Reproductive | `MTC-303`, `maize-Redmi-61` | Binary Semantic Mask | Emergence date (VT staging), flowering timing, tassel area |
| **Whole Plant** | Holistic | `archive/unl_cppd` (ref) | Silhouette Mask | Historical reference for canopy projected area |
| **Leaf** | Vegetative | `archive/unl_cppd` (ref) | Keypoints (Collar, Tip) | Historical reference for phyllochron staging & collar tracking |
| **Stem / Stalk** | Vegetative | `archive/unl_cppd` (ref) | Keypoint (Base landmark) | Stalk diameter, lodging indicator |
| **Silk** | Reproductive | (Pending acquisition) | Bounding Box | Silking date (R1 staging), Anthesis-Silking Interval |
| **Kernel** | Yield Component | (Pending acquisition) | Bounding Box | Kernel count, row count, abortion rate at cob tip |
| **Disease Lesions** | Pathology | (Pending acquisition) | Semantic Mask | Fractional necrotic leaf area %, severity grading |
| **Physical Damage** | Stress Damage | (Pending acquisition) | Semantic Mask | Hail tearing, insect feeding gaps, mechanical tears |

> **Occlusion Rule:** Overlapping foliage or partially occluded organs are never treated as absent or healthy. They are assigned an explicit `occlusion_level` attribute (`low`, `moderate`, `heavy`) and preserved for tracking.

---

## 6. Audit & Inspection Scripts

All scripts run standalone with command-line arguments:

### A. Run Image Audit
```bash
python corn_phenotyping/scripts/audit_dataset.py --data-dir corn_phenotyping/datasets/raw
```
*Generates:* `reports/dataset_manifest.csv` and `reports/audit_summary.json`.

### B. Run Duplicate Detection
```bash
python corn_phenotyping/scripts/detect_duplicates.py --data-dir corn_phenotyping/datasets/raw
```
*Generates:* `reports/duplicate_report.json` and `reports/duplicate_report.csv`.

### C. Run Annotation Inspection
```bash
python corn_phenotyping/scripts/inspect_annotations.py --data-dir corn_phenotyping/datasets/raw
```
*Generates:* `reports/annotation_inspection.json`.

### D. Generate Full Unified Report
```bash
python corn_phenotyping/scripts/generate_dataset_report.py --data-dir corn_phenotyping/datasets/raw
```
*Generates:* `reports/DATASET_AUDIT_REPORT.md` and `reports/dataset_audit_report.json`.

---

## 7. Current Progress & Phase Status

- [x] Clean modular repository structure initialized.
- [x] Package `__init__.py` files configured across all 10 submodules.
- [x] UNL-CPPD investigated and archived to `datasets/archive/unl_cppd/` (removed from active training).
- [x] Phase 2A: Integrated `MTC-303`, `maize-Redmi-61`, and `MrMT-1000` into `configs/dataset_mapping.yaml`.
- [x] Phase 2B: Extracted OpenEar Base (919 images/masks) and OpenEar Augmented (3,859 images/masks) from Parquet.
- [x] Verified zero extraction failures and documented exact ear segmentation schema in `reports/OPENEar_EXTRACTION_REPORT.md`.

- [x] Clean modular repository structure initialized.
- [x] Package `__init__.py` files configured across all 10 submodules.
- [x] Annotation taxonomy and strategy formulated in `configs/annotation_classes.yaml`.
- [x] Four reusable dataset auditing scripts implemented and validated with synthetic test suite.
- [x] UNL-CPPD dataset documentation and limitations established from official sources.
- [ ] Manual download and licensing agreement for UNL-CPPD (*Pending User Action*).
- [ ] Execution of audit pipeline on uncompressed UNL-CPPD archive.
- [ ] Conversion of UNL-CPPD XML annotations into COCO format for Phase 2 detection.
