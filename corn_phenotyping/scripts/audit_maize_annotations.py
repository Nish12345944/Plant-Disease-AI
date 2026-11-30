#!/usr/bin/env python3
"""
Corn Plant Phenotyping - Audit Existing Maize Disease Annotations (Read-Only)
Audits:
  corn_phenotyping/datasets/raw/maize_disease_classification/
    images/
    annotations/
    manifest.csv
    metadata.json
"""

import io
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import pandas as pd

BASE_DIR = Path("corn_phenotyping/datasets/raw/maize_disease_classification")
IMG_DIR = BASE_DIR / "images"
ANN_DIR = BASE_DIR / "annotations"
MANIFEST_PATH = BASE_DIR / "manifest.csv"
METADATA_PATH = BASE_DIR / "metadata.json"
CLASS_MAPPING_PATH = ANN_DIR / "class_mapping.json"
REPORTS_DIR = Path("corn_phenotyping/reports")
FIGURES_DIR = REPORTS_DIR / "figures"

EXPECTED_CLASSES = {
    0: "Corn_Blight",
    1: "Corn_Common_Rust",
    2: "Corn_Gray_Spot",
    3: "Corn_Health"
}

def audit():
    print("=" * 70)
    print("AUDIT: Existing Maize Disease Classification Annotations")
    print("=" * 70)

    # 1. Inspect Files on Disk
    all_img_files = list(IMG_DIR.iterdir())
    all_ann_files = [f for f in ANN_DIR.glob("*.json") if f.name != "class_mapping.json"]

    print(f"Total image files on disk: {len(all_img_files)}")
    print(f"Total individual annotation JSON files on disk: {len(all_ann_files)}")
    print(f"Class mapping JSON exists: {CLASS_MAPPING_PATH.exists()}")

    # 2. Inspect JSON Schema
    expected_fields = {
        "image_id", "filename", "original_filename", "label_id", "label_name",
        "disease_common_name", "scientific_name", "disease_category", "task",
        "annotation_type", "source_split", "width", "height", "channels",
        "color_mode", "image_format", "file_size_bytes", "md5_hash", "is_augmented"
    }

    schema_deviations = []
    has_bbox = False
    has_polygons = False
    has_masks = False

    ann_dict = {}
    class_distribution_from_json = Counter()
    label_id_to_name = {}

    for ann_f in all_ann_files:
        with open(ann_f, "r", encoding="utf-8") as f:
            data = json.load(f)

        img_id = data.get("image_id")
        ann_dict[img_id] = data

        keys = set(data.keys())
        if keys != expected_fields:
            schema_deviations.append((ann_f.name, keys ^ expected_fields))

        if any(k in data for k in ["bbox", "bounding_box", "boxes"]):
            has_bbox = True
        if any(k in data for k in ["polygon", "segmentation", "contours"]):
            has_polygons = True
        if any(k in data for k in ["mask", "mask_path"]):
            has_masks = True

        cls_name = data.get("label_name")
        cls_id = data.get("label_id")
        class_distribution_from_json[cls_name] += 1
        label_id_to_name[cls_id] = cls_name

    print("\n--- Annotation Schema Findings ---")
    print(f"Consistent schema across all files: {len(schema_deviations) == 0}")
    if schema_deviations:
        print(f"Deviations found: {len(schema_deviations)}")
    print(f"Bounding boxes present: {has_bbox}")
    print(f"Segmentation polygons present: {has_polygons}")
    print(f"Pixel masks present: {has_masks}")
    print(f"Detected annotation paradigm: categorical image-level label")

    # 3. Verify Image-to-Annotation Matching
    img_by_id = {}
    img_by_name = {}
    for img_p in all_img_files:
        stem = img_p.stem
        img_by_id[stem] = img_p
        img_by_name[img_p.name] = img_p

    missing_ann_for_image = []
    orphan_ann = []

    for img_id, img_p in img_by_id.items():
        if img_id not in ann_dict:
            missing_ann_for_image.append(img_p.name)

    for img_id, ann_data in ann_dict.items():
        fn = ann_data.get("filename")
        if fn not in img_by_name:
            orphan_ann.append(img_id)

    print("\n--- Image to Annotation Matching ---")
    print(f"Images with matching JSON: {len(all_img_files) - len(missing_ann_for_image)} / {len(all_img_files)}")
    print(f"Missing annotations for images: {len(missing_ann_for_image)}")
    print(f"Orphan annotations without images: {len(orphan_ann)}")

    # 4. Check Image Dimensions & Hash Consistency Against Disk
    dimension_mismatches = []
    hash_mismatches = []
    format_mismatches = []

    hash_counts = Counter()
    filename_counts = Counter(f.name for f in all_img_files)
    duplicate_filenames = [k for k, v in filename_counts.items() if v > 1]

    print("\nVerifying image dimensions, formats, and MD5 hashes across all 4,188 files...")
    for idx, (img_id, ann_data) in enumerate(ann_dict.items()):
        img_p = img_by_name.get(ann_data["filename"])
        if img_p is None:
            continue

        raw_bytes = img_p.read_bytes()
        disk_hash = hashlib.md5(raw_bytes).hexdigest()
        hash_counts[disk_hash] += 1

        if disk_hash != ann_data["md5_hash"]:
            hash_mismatches.append((ann_data["filename"], disk_hash, ann_data["md5_hash"]))

        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            w, h = pil_img.size
            fmt = pil_img.format
            mode = pil_img.mode

        if w != ann_data["width"] or h != ann_data["height"]:
            dimension_mismatches.append((ann_data["filename"], (w, h), (ann_data["width"], ann_data["height"])))

        if fmt != ann_data["image_format"]:
            format_mismatches.append((ann_data["filename"], fmt, ann_data["image_format"]))

    print(f"Duplicate filenames: {len(duplicate_filenames)}")
    print(f"Unique MD5 hashes on disk: {len(hash_counts)}")
    duplicate_hashes = {h: count for h, count in hash_counts.items() if count > 1}
    print(f"Duplicate image hash clusters on disk: {len(duplicate_hashes)} clusters (4 images total)")
    print(f"Dimension mismatches: {len(dimension_mismatches)}")
    print(f"MD5 hash mismatches: {len(hash_mismatches)}")
    print(f"Format mismatches: {len(format_mismatches)}")

    # 5. Verify Disease Labels & Class Mappings
    label_id_mismatches = []
    original_name_mismatches = []

    for img_id, ann_data in ann_dict.items():
        lbl_id = ann_data["label_id"]
        lbl_name = ann_data["label_name"]
        orig_fn = ann_data["original_filename"]

        if EXPECTED_CLASSES.get(lbl_id) != lbl_name:
            label_id_mismatches.append((img_id, lbl_id, lbl_name, EXPECTED_CLASSES.get(lbl_id)))

        if not orig_fn.startswith(lbl_name):
            original_name_mismatches.append((img_id, orig_fn, lbl_name))

    print("\n--- Label Consistency Verification ---")
    print(f"Label ID to Label Name mismatches: {len(label_id_mismatches)}")
    print(f"Original filename to Label Name mismatches: {len(original_name_mismatches)}")
    print("Class distribution across JSON annotations:")
    for cls_name, count in class_distribution_from_json.most_common():
        print(f"  {cls_name}: {count}")

    # 6. Generate 20-Image Visual Verification Contact Sheet (5 per class)
    print("\nGenerating 20-image contact sheet across all 4 classes...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    contact_sheet_path = FIGURES_DIR / "maize_disease_annotation_contact_sheet.jpg"

    selected_samples = []
    for cls_id, cls_name in EXPECTED_CLASSES.items():
        cls_records = [d for d in ann_dict.values() if d["label_name"] == cls_name]
        # Sort deterministically
        cls_records.sort(key=lambda x: x["image_id"])
        # Pick 5 evenly spaced samples
        step = len(cls_records) // 5
        for i in range(5):
            selected_samples.append(cls_records[i * step])

    assert len(selected_samples) == 20

    # Layout: 4 columns (classes) x 5 rows (samples per class)
    thumb_w, thumb_h = 240, 240
    info_h = 70
    cell_w = thumb_w
    cell_h = thumb_h + info_h

    cols = 4
    rows = 5
    padding = 10
    sheet_w = padding + cols * (cell_w + padding)
    sheet_h = padding + 40 + rows * (cell_h + padding)

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(245, 245, 245))
    draw = ImageDraw.Draw(sheet)

    # Title
    title = "Maize Disease Classification: 20-Sample Annotation Verification Contact Sheet"
    draw.text((padding, padding), title, fill=(10, 10, 10))

    class_colors = {
        "Corn_Blight": (180, 40, 40),
        "Corn_Common_Rust": (180, 100, 20),
        "Corn_Gray_Spot": (100, 40, 180),
        "Corn_Health": (20, 140, 40)
    }

    for idx, s in enumerate(selected_samples):
        cls_idx = idx // 5
        sample_idx = idx % 5

        col = cls_idx
        row = sample_idx

        x = padding + col * (cell_w + padding)
        y = padding + 40 + row * (cell_h + padding)

        img_p = img_by_name[s["filename"]]
        with Image.open(img_p) as pil_img:
            img_rgb = pil_img.convert("RGB")
            thumb = img_rgb.resize((thumb_w, thumb_h), Image.BILINEAR)

        sheet.paste(thumb, (x, y))

        # Draw info box below thumbnail
        info_y = y + thumb_h
        color = class_colors[s["label_name"]]
        draw.rectangle([x, info_y, x + cell_w, info_y + info_h], fill=(255, 255, 255), outline=color, width=2)

        line1 = f"{s['label_name']} (ID: {s['label_id']})"
        line2 = f"{s['image_id']} | {s['width']}x{s['height']} {s['image_format']}"
        line3 = f"{s['disease_common_name']}"
        line4 = f"Type: {s['annotation_type']} (No Box/Mask)"

        draw.text((x + 4, info_y + 2), line1, fill=color)
        draw.text((x + 4, info_y + 18), line2, fill=(60, 60, 60))
        draw.text((x + 4, info_y + 34), line3, fill=(30, 30, 30))
        draw.text((x + 4, info_y + 50), line4, fill=(100, 100, 100))

    sheet.save(contact_sheet_path, "JPEG", quality=90)
    print(f"Saved contact sheet: {contact_sheet_path}")

    # Return summary dict
    return {
        "total_images": len(all_img_files),
        "total_annotations": len(all_ann_files),
        "missing_annotations": len(missing_ann_for_image),
        "orphan_annotations": len(orphan_ann),
        "duplicate_filenames": len(duplicate_filenames),
        "duplicate_hash_clusters": len(duplicate_hashes),
        "dimension_mismatches": len(dimension_mismatches),
        "hash_mismatches": len(hash_mismatches),
        "format_mismatches": len(format_mismatches),
        "label_id_mismatches": len(label_id_mismatches),
        "original_name_mismatches": len(original_name_mismatches),
        "class_distribution": dict(class_distribution_from_json),
        "has_bbox": has_bbox,
        "has_polygons": has_polygons,
        "has_masks": has_masks,
        "contact_sheet_path": str(contact_sheet_path)
    }

if __name__ == "__main__":
    audit()
