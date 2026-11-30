#!/usr/bin/env python3
"""
Corn Plant Phenotyping - Phase 3A
Dataset Manifest Generation and Leakage-Proof Splits

Generates deterministic, leakage-proof train, validation, and test splits for:
  1. OpenEar (base + augmented) - Grouped by base ear ID
  2. Tassel Segmentation (MTC-303 + maize-Redmi-61) - Disjoint external test
  3. Maize Disease Classification - Hash-grouped stratified split
  4. MrMT-1000 - Unlabelled field imagery manifest

Saves manifests to:
  corn_phenotyping/datasets/splits/
"""

import os
import io
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
BASE_DIR = Path(".")
RAW_DIR = Path("corn_phenotyping/datasets/raw")
SPLITS_DIR = Path("corn_phenotyping/datasets/splits")
REPORTS_DIR = Path("corn_phenotyping/reports")

RANDOM_SEED = 42

# -----------------------------------------------------------------------------
# 1. OpenEar Split Generation (GroupKFold by base_ear_id)
# -----------------------------------------------------------------------------
def process_openear():
    print("--- Processing OpenEar Datasets ---")
    df_base = pd.read_csv(RAW_DIR / "openear_base/manifest.csv")
    df_aug = pd.read_csv(RAW_DIR / "openear_augmented/manifest.csv")

    base_ear_ids = sorted(df_base["base_ear_id"].unique())
    n_base = len(base_ear_ids)  # 919

    np.random.seed(RANDOM_SEED)
    shuffled_ids = np.random.permutation(base_ear_ids)

    n_train = int(np.round(n_base * 0.70))  # 643
    n_val = int(np.round(n_base * 0.15))    # 138
    n_test = n_base - n_train - n_val       # 138

    train_ids = set(shuffled_ids[:n_train])
    val_ids = set(shuffled_ids[n_train:n_train + n_val])
    test_ids = set(shuffled_ids[n_train + n_val:])

    assert len(train_ids.intersection(val_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    assert len(val_ids.intersection(test_ids)) == 0

    # Build standardized records for OpenEar Base
    def format_openear_record(row, is_augmented=False, parent_id=None):
        sub_dir = "openear_augmented" if is_augmented else "openear_base"
        img_name = row["image_filename"]
        mask_name = row["mask_filename"]
        return {
            "image_id": Path(img_name).stem,
            "parent_ear_id": parent_id if is_augmented else row["base_ear_id"],
            "source_dataset": sub_dir,
            "is_augmented": is_augmented,
            "relative_image_path": f"corn_phenotyping/datasets/raw/{sub_dir}/images/{img_name}",
            "relative_mask_path": f"corn_phenotyping/datasets/raw/{sub_dir}/annotations/{mask_name}",
            "width": int(row["width"]),
            "height": int(row["height"]),
            "class_name": "ear",
            "task": "binary_semantic_segmentation"
        }

    # Base splits
    base_train = [format_openear_record(r, False) for _, r in df_base[df_base["base_ear_id"].isin(train_ids)].iterrows()]
    base_val = [format_openear_record(r, False) for _, r in df_base[df_base["base_ear_id"].isin(val_ids)].iterrows()]
    base_test = [format_openear_record(r, False) for _, r in df_base[df_base["base_ear_id"].isin(test_ids)].iterrows()]

    # Augmented samples whose parent belongs to train_ids (strictly in train)
    aug_train = [format_openear_record(r, True, r["source_base_id"]) for _, r in df_aug[df_aug["source_base_id"].isin(train_ids)].iterrows()]
    aug_excluded = len(df_aug[~df_aug["source_base_id"].isin(train_ids)])

    # Combined training manifest
    openear_train_df = pd.DataFrame(base_train + aug_train)
    openear_val_df = pd.DataFrame(base_val)
    openear_test_df = pd.DataFrame(base_test)

    openear_train_df.to_csv(SPLITS_DIR / "openear_train.csv", index=False)
    openear_val_df.to_csv(SPLITS_DIR / "openear_val.csv", index=False)
    openear_test_df.to_csv(SPLITS_DIR / "openear_test.csv", index=False)

    print(f"  OpenEar Base ears: {n_base} (Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)})")
    print(f"  openear_train.csv: {len(openear_train_df)} (Base: {len(base_train)}, Augmented: {len(aug_train)})")
    print(f"  openear_val.csv: {len(openear_val_df)} (Base only: {len(base_val)}, Augmented: 0)")
    print(f"  openear_test.csv: {len(openear_test_df)} (Base only: {len(base_test)}, Augmented: 0)")
    print(f"  Augmented samples excluded from training to prevent leakage: {aug_excluded}")

    return {
        "train_base_ears": len(train_ids),
        "val_base_ears": len(val_ids),
        "test_base_ears": len(test_ids),
        "train_samples_total": len(openear_train_df),
        "train_samples_base": len(base_train),
        "train_samples_augmented": len(aug_train),
        "val_samples_total": len(openear_val_df),
        "test_samples_total": len(openear_test_df),
        "augmented_excluded": aug_excluded
    }


# -----------------------------------------------------------------------------
# 2. Tassel Segmentation Split Generation (MTC-303 + maize-Redmi-61)
# -----------------------------------------------------------------------------
def process_tassel():
    print("--- Processing Tassel Segmentation Datasets ---")
    mtc_img_dir = RAW_DIR / "MTC-303/MTC-303/MTC-maize-all-images"
    mtc_mask_dir = RAW_DIR / "MTC-303/MTC-303/MTC-maize-all-masks"

    mtc_images = sorted(list(mtc_img_dir.glob("*.png")))
    n_mtc = len(mtc_images)  # 303

    np.random.seed(RANDOM_SEED)
    shuffled_indices = np.random.permutation(n_mtc)

    n_train = int(np.round(n_mtc * 0.80))  # 242
    n_val = n_mtc - n_train                # 61

    train_indices = shuffled_indices[:n_train]
    val_indices = shuffled_indices[n_train:]

    mtc_records = []
    for img_p in mtc_images:
        mask_p = mtc_mask_dir / img_p.name
        assert mask_p.exists(), f"Missing mask: {mask_p}"
        mtc_records.append({
            "image_id": img_p.stem,
            "filename": img_p.name,
            "source_dataset": "MTC-303",
            "relative_image_path": img_p.as_posix(),
            "relative_mask_path": mask_p.as_posix(),
            "width": 512,
            "height": 512,
            "class_name": "tassel",
            "task": "binary_semantic_segmentation"
        })

    df_mtc = pd.DataFrame(mtc_records)
    mtc_train_df = df_mtc.iloc[train_indices].reset_index(drop=True)
    mtc_val_df = df_mtc.iloc[val_indices].reset_index(drop=True)

    mtc_train_df.to_csv(SPLITS_DIR / "tassel_mtc303_train.csv", index=False)
    mtc_val_df.to_csv(SPLITS_DIR / "tassel_mtc303_val.csv", index=False)

    # Process maize-Redmi-61 (100% external test)
    redmi_img_dir = RAW_DIR / "maize-Redmi-61/maize-Redmi-note12pro/images"
    redmi_mask_dir = RAW_DIR / "maize-Redmi-61/maize-Redmi-note12pro/masks"
    redmi_images = sorted(list(redmi_img_dir.glob("*.png")))

    redmi_records = []
    for img_p in redmi_images:
        mask_p = redmi_mask_dir / img_p.name
        assert mask_p.exists(), f"Missing Redmi mask: {mask_p}"
        redmi_records.append({
            "image_id": img_p.stem,
            "filename": img_p.name,
            "source_dataset": "maize-Redmi-61",
            "split": "external_test",
            "relative_image_path": img_p.as_posix(),
            "relative_mask_path": mask_p.as_posix(),
            "width": 1024,
            "height": 1024,
            "class_name": "tassel",
            "task": "binary_semantic_segmentation",
            "sensor": "Xiaomi Redmi Note 12 Pro"
        })

    redmi_test_df = pd.DataFrame(redmi_records)
    redmi_test_df.to_csv(SPLITS_DIR / "tassel_redmi61_external_test.csv", index=False)

    print(f"  MTC-303: 303 images (Train: {len(mtc_train_df)}, Val: {len(mtc_val_df)})")
    print(f"  maize-Redmi-61: 61 images (100% External Test, 0 in Train/Val)")

    return {
        "mtc303_total": n_mtc,
        "mtc303_train": len(mtc_train_df),
        "mtc303_val": len(mtc_val_df),
        "redmi61_external_test": len(redmi_test_df)
    }


# -----------------------------------------------------------------------------
# 3. Maize Disease Classification Split Generation (Hash-Grouped Stratified)
# -----------------------------------------------------------------------------
def process_disease():
    print("--- Processing Maize Disease Classification Dataset ---")
    manifest_path = RAW_DIR / "maize_disease_classification/manifest.csv"
    df = pd.read_csv(manifest_path)

    # Group records by md5_hash
    hash_to_indices = defaultdict(list)
    for idx, row in df.iterrows():
        hash_to_indices[row["md5_hash"]].append(idx)

    hash_records = []
    for h, idxs in hash_to_indices.items():
        classes = [df.loc[i, "label_id"] for i in idxs]
        dom_cls = Counter(classes).most_common(1)[0][0]
        hash_records.append({
            "md5_hash": h,
            "indices": idxs,
            "label_id": dom_cls,
            "count": len(idxs)
        })

    df_hashes = pd.DataFrame(hash_records)

    np.random.seed(RANDOM_SEED)
    train_indices = []
    val_indices = []
    test_indices = []

    for lbl in range(4):
        sub = df_hashes[df_hashes["label_id"] == lbl].sample(frac=1.0, random_state=RANDOM_SEED)
        n = len(sub)
        n_train = int(np.round(n * 0.70))
        n_val = int(np.round(n * 0.15))

        sub_train = sub.iloc[:n_train]
        sub_val = sub.iloc[n_train:n_train + n_val]
        sub_test = sub.iloc[n_train + n_val:]

        for idxs in sub_train["indices"]:
            train_indices.extend(idxs)
        for idxs in sub_val["indices"]:
            val_indices.extend(idxs)
        for idxs in sub_test["indices"]:
            test_indices.extend(idxs)

    df_train = df.loc[train_indices].copy().reset_index(drop=True)
    df_val = df.loc[val_indices].copy().reset_index(drop=True)
    df_test = df.loc[test_indices].copy().reset_index(drop=True)

    df_train["split"] = "train"
    df_val["split"] = "val"
    df_test["split"] = "test"

    df_train.to_csv(SPLITS_DIR / "maize_disease_train.csv", index=False)
    df_val.to_csv(SPLITS_DIR / "maize_disease_val.csv", index=False)
    df_test.to_csv(SPLITS_DIR / "maize_disease_test.csv", index=False)

    train_hashes = set(df_train["md5_hash"])
    val_hashes = set(df_val["md5_hash"])
    test_hashes = set(df_test["md5_hash"])

    assert len(train_hashes.intersection(val_hashes)) == 0, "Hash leak: Train & Val"
    assert len(train_hashes.intersection(test_hashes)) == 0, "Hash leak: Train & Test"
    assert len(val_hashes.intersection(test_hashes)) == 0, "Hash leak: Val & Test"

    train_classes = {str(k): int(v) for k, v in df_train["label_name"].value_counts().items()}
    val_classes = {str(k): int(v) for k, v in df_val["label_name"].value_counts().items()}
    test_classes = {str(k): int(v) for k, v in df_test["label_name"].value_counts().items()}

    print(f"  Maize Disease splits: Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}")
    print(f"  Train classes: {train_classes}")
    print(f"  Val classes:   {val_classes}")
    print(f"  Test classes:  {test_classes}")
    print("  Hash leakage check: 0 duplicate hashes across splits (PASS)")

    return {
        "train_total": len(df_train),
        "val_total": len(df_val),
        "test_total": len(df_test),
        "train_classes": train_classes,
        "val_classes": val_classes,
        "test_classes": test_classes
    }


# -----------------------------------------------------------------------------
# 4. MrMT-1000 Unlabelled Field Manifest
# -----------------------------------------------------------------------------
def process_mrmt():
    print("--- Processing MrMT-1000 Unlabelled Dataset ---")
    mrmt_dir = RAW_DIR / "MrMT-1000/MrMT-1000"
    mrmt_images = sorted(list(mrmt_dir.glob("*.jpg")))

    mrmt_records = []
    for idx, img_p in enumerate(mrmt_images):
        mrmt_records.append({
            "index": idx,
            "image_id": img_p.stem,
            "filename": img_p.name,
            "relative_image_path": img_p.as_posix(),
            "relative_mask_path": None,
            "width": 512,
            "height": 512,
            "channels": 3,
            "format": "JPEG",
            "is_labelled": False,
            "intended_role": "self_supervised_pretraining / ood_rejection",
            "source_dataset": "MrMT-1000"
        })

    df_mrmt = pd.DataFrame(mrmt_records)
    df_mrmt.to_csv(SPLITS_DIR / "mrmt1000_unlabelled.csv", index=False)
    print(f"  mrmt1000_unlabelled.csv: {len(df_mrmt)} unlabelled images (No ground truth assigned)")

    return {"total_unlabelled": len(df_mrmt)}


# -----------------------------------------------------------------------------
# Main Execution & Verification
# -----------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Corn Plant Phenotyping - Phase 3A: Leakage-Proof Split Generation")
    print("=" * 70)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    openear_stats = process_openear()
    tassel_stats = process_tassel()
    disease_stats = process_disease()
    mrmt_stats = process_mrmt()

    summary_path = SPLITS_DIR / "splits_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "phase": "3A",
            "date": "2026-11-19",
            "random_seed": RANDOM_SEED,
            "openear": openear_stats,
            "tassel": tassel_stats,
            "disease": disease_stats,
            "mrmt1000": mrmt_stats
        }, f, indent=2)

    print(f"\nSaved split summary: {summary_path}")
    print("=" * 70)
    print("Phase 3A manifest generation completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
