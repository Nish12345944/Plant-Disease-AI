#!/usr/bin/env python3
"""
Corn Plant Phenotyping - Phase 2C
Maize Disease Classification Dataset Extraction

Extracts the maize disease classification dataset from:
  corn_phenotyping/datasets/raw/train-00000-of-00001.parquet
into:
  corn_phenotyping/datasets/raw/maize_disease_classification/
    images/
    annotations/
    manifest.csv
    metadata.json
"""

import os
import io
import re
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

# -----------------------------------------------------------------------------
# Configuration & Class Mappings
# -----------------------------------------------------------------------------
RAW_DIR = Path("corn_phenotyping/datasets/raw")
PARQUET_PATH = RAW_DIR / "train-00000-of-00001.parquet"
OUTPUT_DIR = RAW_DIR / "maize_disease_classification"
IMAGES_DIR = OUTPUT_DIR / "images"
ANNOTATIONS_DIR = OUTPUT_DIR / "annotations"

LABEL_MAPPING = {
    0: {
        "label_name": "Corn_Blight",
        "common_name": "Northern Leaf Blight",
        "scientific_name": "Exserohilum turcicum",
        "category": "fungal_disease"
    },
    1: {
        "label_name": "Corn_Common_Rust",
        "common_name": "Common Rust",
        "scientific_name": "Puccinia sorghi",
        "category": "fungal_disease"
    },
    2: {
        "label_name": "Corn_Gray_Spot",
        "common_name": "Gray Leaf Spot",
        "scientific_name": "Cercospora zeae-maydis",
        "category": "fungal_disease"
    },
    3: {
        "label_name": "Corn_Health",
        "common_name": "Healthy",
        "scientific_name": "N/A",
        "category": "healthy"
    }
}


def sanitize_filename(original_path: str, detected_format: str) -> tuple[str, str]:
    """
    Deterministically transforms original paths like 'Corn_Health (684).jpg'
    into clean alphanumeric filenames like 'Corn_Health_000684.jpg'.
    Handles the unique variant 'Corn_Blight (1).jpeg' vs 'Corn_Blight (1).jpg'
    by giving the .jpeg record the distinct ID 'Corn_Blight_000001_jpeg'.
    Returns (clean_filename, image_id).
    """
    orig_ext = Path(original_path).suffix.lstrip(".").lower()
    m = re.match(r"^([A-Za-z_]+)\s*\((\d+)\)\.([a-zA-Z]+)$", original_path.strip())
    
    if m:
        cls_prefix, num_str, _ = m.groups()
        base_id = f"{cls_prefix}_{int(num_str):06d}"
        
        # Disambiguate the specific collision in source paths
        if original_path.strip() == "Corn_Blight (1).jpeg":
            image_id = f"{base_id}_jpeg"
            ext = "jpeg"
        elif detected_format == "PNG" or orig_ext == "png":
            image_id = base_id
            ext = "png"
        else:
            image_id = base_id
            ext = "jpg"
            
        filename = f"{image_id}.{ext}"
        return filename, image_id
    
    # Fallback for arbitrary path patterns
    clean_stem = re.sub(r"[^A-Za-z0-9_]+", "_", Path(original_path).stem).strip("_")
    ext = "png" if detected_format == "PNG" else "jpg"
    image_id = clean_stem
    filename = f"{clean_stem}.{ext}"
    return filename, image_id


def extract_maize_disease():
    print("=" * 70)
    print("Corn Plant Phenotyping - Phase 2C: Maize Disease Dataset Extraction")
    print("=" * 70)

    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Source Parquet file not found: {PARQUET_PATH}")

    # Compute Parquet file checksum and size
    file_size_bytes = PARQUET_PATH.stat().st_size
    print(f"Reading Parquet: {PARQUET_PATH} ({file_size_bytes / (1024 * 1024):.2f} MB)...")
    
    with open(PARQUET_PATH, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    table = pq.read_table(PARQUET_PATH)
    num_rows = table.num_rows
    print(f"Total records in Parquet: {num_rows}")
    print(f"Schema columns: {table.column_names}")

    img_col = table.column("image")
    label_col = table.column("label")

    # Create directories
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    manifest_records = []
    class_counts = Counter()
    dimension_counts = Counter()
    format_counts = Counter()
    mode_counts = Counter()
    byte_hash_map = defaultdict(list)

    print("Extracting images and compiling metadata...")
    for idx in range(num_rows):
        raw_bytes = img_col[idx]["bytes"].as_py()
        orig_path = img_col[idx]["path"].as_py()
        lbl_id = label_col[idx].as_py()

        if raw_bytes is None:
            raise ValueError(f"Null image bytes encountered at row {idx}")

        # Compute MD5 of image payload
        img_md5 = hashlib.md5(raw_bytes).hexdigest()

        # Inspect image header with PIL
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            width, height = pil_img.size
            img_format = pil_img.format
            img_mode = pil_img.mode
            channels = len(pil_img.getbands())

        # Determine clean deterministic filename
        clean_name, image_id = sanitize_filename(orig_path, img_format)
        out_image_path = IMAGES_DIR / clean_name
        out_ann_path = ANNOTATIONS_DIR / f"{image_id}.json"

        # Write exact original bytes to disk
        with open(out_image_path, "wb") as f_img:
            f_img.write(raw_bytes)

        # Build annotation dictionary
        lbl_meta = LABEL_MAPPING.get(lbl_id, {
            "label_name": f"class_{lbl_id}",
            "common_name": f"Class {lbl_id}",
            "scientific_name": "N/A",
            "category": "unknown"
        })

        ann_data = {
            "image_id": image_id,
            "filename": clean_name,
            "original_filename": orig_path,
            "label_id": int(lbl_id),
            "label_name": lbl_meta["label_name"],
            "disease_common_name": lbl_meta["common_name"],
            "scientific_name": lbl_meta["scientific_name"],
            "disease_category": lbl_meta["category"],
            "task": "image_classification",
            "annotation_type": "categorical_label",
            "source_split": "train",
            "width": width,
            "height": height,
            "channels": channels,
            "color_mode": img_mode,
            "image_format": img_format,
            "file_size_bytes": len(raw_bytes),
            "md5_hash": img_md5,
            "is_augmented": False
        }

        with open(out_ann_path, "w", encoding="utf-8") as f_ann:
            json.dump(ann_data, f_ann, indent=2)

        # Update stats
        class_counts[lbl_meta["label_name"]] += 1
        dimension_counts[f"{width}x{height}"] += 1
        format_counts[img_format] += 1
        mode_counts[img_mode] += 1
        byte_hash_map[img_md5].append(clean_name)

        manifest_records.append({
            "index": idx,
            "image_id": image_id,
            "filename": clean_name,
            "original_filename": orig_path,
            "label_id": int(lbl_id),
            "label_name": lbl_meta["label_name"],
            "disease_common_name": lbl_meta["common_name"],
            "scientific_name": lbl_meta["scientific_name"],
            "width": width,
            "height": height,
            "channels": channels,
            "color_mode": img_mode,
            "image_format": img_format,
            "file_size_bytes": len(raw_bytes),
            "md5_hash": img_md5,
            "source_split": "train",
            "is_augmented": False,
            "relative_image_path": str(out_image_path.as_posix()),
            "relative_annotation_path": str(out_ann_path.as_posix())
        })

        if (idx + 1) % 1000 == 0 or (idx + 1) == num_rows:
            print(f"  Processed {idx + 1}/{num_rows} records...")

    # Save manifest.csv
    manifest_df = pd.DataFrame(manifest_records)
    manifest_path = OUTPUT_DIR / "manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    print(f"Saved manifest: {manifest_path} ({len(manifest_df)} rows)")

    # Save master class_mapping.json in annotations
    class_mapping_path = ANNOTATIONS_DIR / "class_mapping.json"
    with open(class_mapping_path, "w", encoding="utf-8") as f_map:
        json.dump(LABEL_MAPPING, f_map, indent=2)

    # Check for duplicate byte hashes
    duplicate_clusters = {h: names for h, names in byte_hash_map.items() if len(names) > 1}

    # Save metadata.json
    metadata = {
        "dataset_name": "Maize Disease Classification Dataset (PlantVillage Corn)",
        "source_parquet_filename": PARQUET_PATH.name,
        "source_parquet_sha256": file_hash,
        "source_parquet_size_bytes": file_size_bytes,
        "extraction_date": "2026-11-19",
        "total_extracted_images": len(manifest_records),
        "total_extracted_annotations": len(manifest_records),
        "task": "image_classification",
        "annotation_type": "categorical_label",
        "disease_classes": {
            k: {
                **v,
                "count": class_counts[v["label_name"]]
            }
            for k, v in LABEL_MAPPING.items()
        },
        "class_distribution": dict(class_counts),
        "format_distribution": dict(format_counts),
        "color_mode_distribution": dict(mode_counts),
        "top_dimensions": dict(dimension_counts.most_common(10)),
        "unique_images_by_hash": len(byte_hash_map),
        "exact_duplicate_clusters_count": len(duplicate_clusters),
        "exact_duplicate_clusters": duplicate_clusters,
        "is_augmented": False,
        "source_split": "train",
        "ready_for_training": True
    }

    metadata_path = OUTPUT_DIR / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f_meta:
        json.dump(metadata, f_meta, indent=2)
    print(f"Saved metadata: {metadata_path}")

    print("\nExtraction Summary:")
    print(f"- Total images extracted: {len(manifest_records)}")
    print(f"- Destination: {OUTPUT_DIR}")
    print(f"- Class counts: {dict(class_counts)}")
    print(f"- Formats: {dict(format_counts)}")
    print(f"- Top dimensions: {dict(dimension_counts.most_common(5))}")
    print("=" * 70)


if __name__ == "__main__":
    extract_maize_disease()
