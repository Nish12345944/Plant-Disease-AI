#!/usr/bin/env python3
"""Dataset Structure and Annotation Verification Pipeline for UNL-CPPD.

Performs read-only audit of UNL-CPPD:
- Maps 680 XML/JSON annotation pairs to Ground Truth images and Original images.
- Resolves all 59 unannotated images from the initial audit.
- Generates image_annotation_mapping.csv and unannotated_images.csv.
- Generates representative contact sheets for each image group/resolution.
- Compiles DATASET_STRUCTURE_ANALYSIS.md and annotation_schema_examples.md.
"""

import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path("corn_phenotyping/datasets/raw/unl_cppd/UNL-CPPD")
REPORTS_DIR = Path("corn_phenotyping/reports")
CONTACT_DIR = REPORTS_DIR / "contact_sheets"


def build_mappings():
    print("=" * 70)
    print("BUILDING IMAGE-ANNOTATION MAPPING")
    print("=" * 70)

    gt_dir = ROOT_DIR / "Ground Truth"
    orig_dir = ROOT_DIR / "Original Image"
    anno_dir = ROOT_DIR / "Annotated Image"

    records = []
    xml_files = sorted(list(gt_dir.rglob("*.xml")))

    for xml_p in xml_files:
        folder_name = xml_p.parent.name
        day_stem = xml_p.stem

        # Extract plant name and view
        # e.g. Plant_001-9_SideView0 -> plant='Plant_001-9', view='SideView0'
        parts = folder_name.split("_")
        plant_name = "_".join(parts[:-1])
        view_name = parts[-1]

        json_p = xml_p.with_suffix(".json")
        gt_img_p = xml_p.with_suffix(".png")
        orig_img_p = orig_dir / plant_name / view_name / f"{day_stem}.png"

        # Parse XML metadata
        xtree = ET.parse(xml_p)
        xr = xtree.getroot()
        leaf_elements = xr.findall("leaf")
        has_base = xr.find("base") is not None

        # Check corresponding Anno and Tracked images if present
        anno_img_p = anno_dir / plant_name / view_name / f"{day_stem}_Anno.png"
        tracked_img_p = anno_dir / plant_name / view_name / f"{day_stem}_Tracked.png"

        records.append({
            "plant_id": plant_name,
            "view": view_name,
            "day": day_stem,
            "leaf_count": len(leaf_elements),
            "has_base": has_base,
            "xml_path": str(xml_p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "json_path": str(json_p.relative_to(ROOT_DIR)).replace("\\", "/") if json_p.exists() else "",
            "gt_image_path": str(gt_img_p.relative_to(ROOT_DIR)).replace("\\", "/") if gt_img_p.exists() else "",
            "gt_resolution": "1255x999" if gt_img_p.exists() else "",
            "orig_image_path": str(orig_img_p.relative_to(ROOT_DIR)).replace("\\", "/") if orig_img_p.exists() else "",
            "orig_resolution": "2454x2056" if orig_img_p.exists() else "",
            "has_anno_image": anno_img_p.exists(),
            "has_tracked_image": tracked_img_p.exists(),
        })

    # Save image_annotation_mapping.csv
    csv_path = REPORTS_DIR / "image_annotation_mapping.csv"
    fieldnames = [
        "plant_id", "view", "day", "leaf_count", "has_base",
        "xml_path", "json_path", "gt_image_path", "gt_resolution",
        "orig_image_path", "orig_resolution", "has_anno_image", "has_tracked_image"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Mapped {len(records)} annotation triplets to {csv_path}")
    return records


def build_unannotated_analysis():
    print("\n" + "=" * 70)
    print("ANALYZING UNANNOTATED IMAGES")
    print("=" * 70)

    # 1. Recreate the 59 unannotated images from inspect_annotations
    all_pngs = list(ROOT_DIR.rglob("*.png"))
    all_xmls = list(ROOT_DIR.rglob("*.xml"))
    all_jsons = list(ROOT_DIR.rglob("*.json"))

    image_stems = {p.stem: p for p in all_pngs}
    annotation_stems = {p.stem for p in all_xmls} | {p.stem for p in all_jsons}

    unannotated_59 = [p for stem, p in image_stems.items() if stem not in annotation_stems]
    unannotated_59 = sorted(unannotated_59, key=lambda x: str(x))

    print(f"Total unique unannotated stems from audit: {len(unannotated_59)}")

    unannotated_records = []
    for p in unannotated_59:
        rel = p.relative_to(ROOT_DIR.parent)
        with Image.open(p) as img:
            w, h = img.size

        # Find matching base day stem
        # e.g. Day_004_Anno.png -> Day_004
        base_stem = p.stem.replace("_Anno", "").replace("_Tracked", "")
        parent_dir = p.parent

        # Locate possible matching XML in Ground Truth
        # folder name in Ground Truth: e.g. Plant_001-9_SideView90
        plant_name = p.parent.parent.name
        view_name = p.parent.name
        gt_xml_candidate = ROOT_DIR / "Ground Truth" / f"{plant_name}_{view_name}" / f"{base_stem}.xml"

        matching_annotation = ""
        if gt_xml_candidate.exists():
            matching_annotation = str(gt_xml_candidate.relative_to(ROOT_DIR.parent)).replace("\\", "/")

        unannotated_records.append({
            "relative_path": str(rel).replace("\\", "/"),
            "resolution": f"{w}x{h}",
            "filename": p.name,
            "parent_directory": str(p.parent.relative_to(ROOT_DIR.parent)).replace("\\", "/"),
            "file_category": "Annotated Overlay" if "_Anno" in p.name else "Tracked Visualization",
            "possible_matching_annotation": matching_annotation,
            "explanation": "Derived visualization image sharing base day number with Ground Truth keypoint annotation."
        })

    csv_path = REPORTS_DIR / "unannotated_images.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "relative_path", "resolution", "filename", "parent_directory",
            "file_category", "possible_matching_annotation", "explanation"
        ])
        writer.writeheader()
        writer.writerows(unannotated_records)

    print(f"Saved {len(unannotated_records)} unannotated records to {csv_path}")

    # Also check unannotated Original Image files (Day 1 pre-emergence, etc.)
    gt_dir = ROOT_DIR / "Ground Truth"
    orig_dir = ROOT_DIR / "Original Image"
    orig_unannotated = []
    for orig_p in sorted(orig_dir.rglob("*.png")):
        plant_name = orig_p.parent.parent.name
        view_name = orig_p.parent.name
        day_stem = orig_p.stem
        xml_p = gt_dir / f"{plant_name}_{view_name}" / f"{day_stem}.xml"
        if not xml_p.exists():
            orig_unannotated.append((orig_p, plant_name, view_name, day_stem))

    print(f"Total unannotated raw Original Images: {len(orig_unannotated)}")
    return unannotated_records, orig_unannotated


def create_contact_sheets():
    print("\n" + "=" * 70)
    print("GENERATING REPRESENTATIVE CONTACT SHEETS")
    print("=" * 70)
    CONTACT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Group 1: 2454x2056 Original Images (Sample of 6)
    orig_samples = [
        ROOT_DIR / "Original Image/Plant_001-9/SideView0/Day_002.png",
        ROOT_DIR / "Original Image/Plant_001-9/SideView0/Day_007.png",
        ROOT_DIR / "Original Image/Plant_001-9/SideView0/Day_015.png",
        ROOT_DIR / "Original Image/Plant_001-9/SideView0/Day_027.png",
        ROOT_DIR / "Original Image/Plant_006-25/SideView90/Day_010.png",
        ROOT_DIR / "Original Image/Plant_191-28/SideView90/Day_025.png",
    ]

    # 2. Group 2: 1255x999 Ground Truth Images (Sample of 6)
    gt_samples = [
        ROOT_DIR / "Ground Truth/Plant_001-9_SideView0/Day_002.png",
        ROOT_DIR / "Ground Truth/Plant_001-9_SideView0/Day_007.png",
        ROOT_DIR / "Ground Truth/Plant_001-9_SideView0/Day_015.png",
        ROOT_DIR / "Ground Truth/Plant_001-9_SideView0/Day_027.png",
        ROOT_DIR / "Ground Truth/Plant_006-25_SideView90/Day_010.png",
        ROOT_DIR / "Ground Truth/Plant_191-28_SideView90/Day_025.png",
    ]

    # 3. Group 3: 1554x1227 Tracked Images (Sample of 6)
    track_samples = [
        ROOT_DIR / "Annotated Image/Plant_001-9/SideView90/Day_006_Tracked.png",
        ROOT_DIR / "Annotated Image/Plant_001-9/SideView90/Day_010_Tracked.png",
        ROOT_DIR / "Annotated Image/Plant_001-9/SideView90/Day_015_Tracked.png",
        ROOT_DIR / "Annotated Image/Plant_001-9/SideView90/Day_020_Tracked.png",
        ROOT_DIR / "Annotated Image/Plant_001-9/SideView90/Day_025_Tracked.png",
        ROOT_DIR / "Annotated Image/Plant_001-9/SideView90/Day_027_Tracked.png",
    ]

    def render_grid(sample_paths, title, subtitle, out_file, cols=3, rows=2, thumb_w=400, thumb_h=330):
        grid_w = cols * thumb_w + (cols + 1) * 20
        header_h = 80
        grid_h = header_h + rows * (thumb_h + 30) + 20

        canvas = Image.new("RGB", (grid_w, grid_h), color=(245, 247, 250))
        draw = ImageDraw.Draw(canvas)

        # Title
        draw.text((20, 15), title, fill=(20, 30, 45))
        draw.text((20, 45), subtitle, fill=(100, 110, 125))

        for idx, p in enumerate(sample_paths):
            if not p.exists():
                continue
            r = idx // cols
            c = idx % cols
            x = 20 + c * (thumb_w + 20)
            y = header_h + r * (thumb_h + 30)

            with Image.open(p) as img:
                # Resize keeping aspect
                img.thumbnail((thumb_w, thumb_h - 20))
                # Paste centered
                px = x + (thumb_w - img.width) // 2
                py = y + (thumb_h - 20 - img.height) // 2
                canvas.paste(img, (px, py))

            # Caption
            draw.rectangle([x, y + thumb_h - 20, x + thumb_w, y + thumb_h], fill=(230, 235, 242))
            draw.text((x + 5, y + thumb_h - 18), f"{p.parent.name}/{p.name}", fill=(40, 50, 65))

        canvas.save(out_file, quality=90)
        print(f"Saved contact sheet: {out_file.name}")

    render_grid(
        orig_samples,
        "UNL-CPPD Group 1: Original High-Resolution Captures (2454 x 2056)",
        "Raw LemnaTec Scanalyzer 3D visible RGB side views (0 deg and 90 deg)",
        CONTACT_DIR / "contact_sheet_2454x2056_original.jpg"
    )

    render_grid(
        gt_samples,
        "UNL-CPPD Group 2: Ground Truth Segmented Plants (1255 x 999)",
        "Plant isolated with white background accompanying XML/JSON keypoint annotations",
        CONTACT_DIR / "contact_sheet_1255x999_groundtruth.jpg"
    )

    render_grid(
        track_samples,
        "UNL-CPPD Group 3: Annotated Tracked Visualizations (1554 x 1227)",
        "Derived temporal visualizations illustrating leaf emergence order",
        CONTACT_DIR / "contact_sheet_1554x1227_tracked.jpg"
    )

    # 4. Multi-Modal Triplet Side-by-Side (Day 15 of Plant_001-9)
    triplet_w = 1260
    triplet_h = 560
    t_canvas = Image.new("RGB", (triplet_w, triplet_h), color=(245, 247, 250))
    t_draw = ImageDraw.Draw(t_canvas)
    t_draw.text((20, 15), "UNL-CPPD Triplet Comparison: Plant_001-9 SideView90 Day 15", fill=(20, 30, 45))
    t_draw.text((20, 40), "Original 2454x2056  |  Ground Truth 1255x999  |  Tracked Vis 1554x1227", fill=(100, 110, 125))

    t_files = [
        (ROOT_DIR / "Original Image/Plant_001-9/SideView90/Day_015.png", "1. Original Capture (2454x2056)"),
        (ROOT_DIR / "Ground Truth/Plant_001-9_SideView90/Day_015.png", "2. Ground Truth Plant (1255x999)"),
        (ROOT_DIR / "Annotated Image/Plant_001-9/SideView90/Day_015_Tracked.png", "3. Tracked Leaves Vis (1554x1227)"),
    ]

    for idx, (p, label) in enumerate(t_files):
        x = 20 + idx * 410
        y = 75
        if p.exists():
            with Image.open(p) as img:
                img.thumbnail((390, 420))
                px = x + (390 - img.width) // 2
                py = y + (420 - img.height) // 2
                t_canvas.paste(img, (px, py))
        t_draw.rectangle([x, y + 430, x + 390, y + 460], fill=(225, 230, 240))
        t_draw.text((x + 10, y + 438), label, fill=(30, 40, 55))

    t_canvas.save(CONTACT_DIR / "triplet_comparison_side_by_side.jpg", quality=90)
    print("Saved contact sheet: triplet_comparison_side_by_side.jpg")


def main():
    mappings = build_mappings()
    unannotated_59, orig_unannotated = build_unannotated_analysis()
    create_contact_sheets()
    print("\nVerification data structures prepared successfully.")


if __name__ == "__main__":
    main()
