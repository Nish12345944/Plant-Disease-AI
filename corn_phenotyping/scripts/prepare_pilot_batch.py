#!/usr/bin/env python3
"""
Corn Plant Phenotyping - Phase 3C: Prepare Manual Disease Annotation Pilot
Selects a balanced, diverse 200-image pilot (50 per class) from maize_disease_train.csv
and copies images to batch_001 for manual polygon lesion annotation.
"""

import shutil
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image

TRAIN_SPLIT_CSV = Path("corn_phenotyping/datasets/splits/maize_disease_train.csv")
BATCH_DIR = Path("corn_phenotyping/datasets/annotations/manual/maize_disease_lesions/batch_001")
BATCH_IMAGES_DIR = BATCH_DIR / "images"
MANIFEST_OUTPUT = BATCH_DIR / "annotation_manifest.csv"

KNOWN_DUPLICATE_HASHES = {
    "43ba8a87d9053032195c7c59bc01f1fc",
    "a5c506de47aa579eb224f2c2c398fb7f"
}

CLASSES = [
    "Corn_Blight",
    "Corn_Common_Rust",
    "Corn_Gray_Spot",
    "Corn_Health"
]

TARGET_PER_CLASS = 50


def compute_image_stats(img_path: Path):
    with Image.open(img_path) as img:
        w, h = img.size
        fmt = img.format
        gray = np.array(img.convert("L"), dtype=np.float32)
        mean_brightness = float(gray.mean())
        std_contrast = float(gray.std())
    return w, h, fmt, mean_brightness, std_contrast


def select_diverse_samples(df_class: pd.DataFrame, target_count: int = 50) -> pd.DataFrame:
    """
    Selects target_count diverse samples across resolution, brightness, and contrast.
    """
    df = df_class.copy()

    # Distinguish variable resolution vs canonical 256x256
    variable_res = df[(df["width"] != 256) | (df["height"] != 256)]
    canonical_res = df[(df["width"] == 256) & (df["height"] == 256)]

    # Take up to 10 variable resolution images to ensure sensor/field diversity
    n_var = min(10, len(variable_res))
    selected_var = variable_res.sample(n=n_var, random_state=42) if n_var > 0 else pd.DataFrame()

    n_canon = target_count - len(selected_var)

    # Sort canonical by composite diversity score (brightness and contrast)
    canonical_res = canonical_res.sort_values(by=["mean_brightness", "std_contrast"]).reset_index(drop=True)

    # Systematic decile sampling across the brightness/contrast distribution
    indices = np.linspace(0, len(canonical_res) - 1, n_canon, dtype=int)
    selected_canon = canonical_res.iloc[indices]

    selected = pd.concat([selected_var, selected_canon]).reset_index(drop=True)
    assert len(selected) == target_count
    return selected


def main():
    print("=" * 70)
    print("Corn Plant Phenotyping - Phase 3C: Prepare Manual Annotation Pilot")
    print("=" * 70)

    if not TRAIN_SPLIT_CSV.exists():
        raise FileNotFoundError(f"Missing train split: {TRAIN_SPLIT_CSV}")

    df_train = pd.read_csv(TRAIN_SPLIT_CSV)
    print(f"Loaded train split: {len(df_train)} records")

    # Exclude duplicate clusters
    df_clean = df_train[~df_train["md5_hash"].isin(KNOWN_DUPLICATE_HASHES)].copy()
    print(f"Clean candidate pool after duplicate exclusion: {len(df_clean)} records")

    # Extract image brightness and contrast for diversity ranking
    print("Computing image metrics for diversity selection...")
    stats = []
    for _, row in df_clean.iterrows():
        p = Path(row["relative_image_path"])
        w, h, fmt, mean_b, std_c = compute_image_stats(p)
        stats.append({
            "calc_width": w,
            "calc_height": h,
            "calc_format": fmt,
            "mean_brightness": mean_b,
            "std_contrast": std_c
        })
    df_stats = pd.DataFrame(stats)
    df_clean = pd.concat([df_clean.reset_index(drop=True), df_stats], axis=1)

    # Select 50 samples per class
    pilot_dfs = []
    for cls_name in CLASSES:
        df_cls = df_clean[df_clean["label_name"] == cls_name]
        selected = select_diverse_samples(df_cls, target_count=TARGET_PER_CLASS)
        print(f"Selected {len(selected)} diverse images for {cls_name}")
        pilot_dfs.append(selected)

    pilot_df = pd.concat(pilot_dfs).reset_index(drop=True)
    assert len(pilot_df) == 200, f"Expected 200 samples, got {len(pilot_df)}"
    assert pilot_df["filename"].nunique() == 200, "Duplicate filenames in selection!"
    assert pilot_df["md5_hash"].nunique() == 200, "Duplicate image hashes in selection!"

    # Create destination directories
    BATCH_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Copy images to batch_001/images/
    print(f"\nCopying 200 images to {BATCH_IMAGES_DIR}...")
    manifest_rows = []

    for idx, row in pilot_df.iterrows():
        src_path = Path(row["relative_image_path"])
        dst_path = BATCH_IMAGES_DIR / row["filename"]

        shutil.copy2(src_path, dst_path)

        manifest_rows.append({
            "pilot_id": f"PILOT_BATCH001_{idx + 1:04d}",
            "filename": row["filename"],
            "original_relative_path": row["relative_image_path"],
            "image_hash": row["md5_hash"],
            "disease_class": row["label_name"],
            "disease_common_name": row["disease_common_name"],
            "scientific_name": row["scientific_name"],
            "original_split": "train",
            "width": int(row["calc_width"]),
            "height": int(row["calc_height"]),
            "image_format": row["calc_format"],
            "mean_brightness": round(row["mean_brightness"], 2),
            "std_contrast": round(row["std_contrast"], 2),
            "annotation_status": "pending"
        })

    # Save annotation_manifest.csv
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(MANIFEST_OUTPUT, index=False)
    print(f"Saved pilot manifest: {MANIFEST_OUTPUT} ({len(manifest_df)} rows)")

    print("\nPilot Batch Summary:")
    print(f"- Total images copied: {len(manifest_df)}")
    print(f"- Destination: {BATCH_IMAGES_DIR}")
    print(f"- Class breakdown:")
    for cls_name, count in Counter(manifest_df["disease_class"]).items():
        print(f"    {cls_name}: {count}")
    print(f"- Resolutions: {dict(Counter(f'{r.width}x{r.height}' for _, r in manifest_df.iterrows()).most_common(5))}")
    print(f"- Formats: {dict(Counter(manifest_df['image_format']))}")
    print("=" * 70)


if __name__ == "__main__":
    main()
