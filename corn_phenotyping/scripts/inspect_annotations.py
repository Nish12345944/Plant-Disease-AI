#!/usr/bin/env python3
"""Annotation Inspection Script for Corn Plant Phenotyping.

Scans dataset annotation directories for standard and custom annotation formats:
- Pascal VOC / Custom XML (such as UNL-CPPD component XML files)
- COCO / LabelMe JSON
- YOLO format TXT bounding boxes
- CSV tabular annotations

Extracts category names, instance counts, bounding box / polygon stats,
detects corrupted/malformed annotation files, and identifies image-annotation
alignment discrepancies (missing annotations or orphan annotations) without
modifying any source files.

Usage:
    python corn_phenotyping/scripts/inspect_annotations.py --data-dir corn_phenotyping/datasets/raw
"""

import argparse
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ANNOTATION_EXTENSIONS = {".xml", ".json", ".txt", ".csv"}


def inspect_xml_file(xml_path: Path) -> Dict[str, Any]:
    """Parse XML annotation and extract labels, counts, and schema."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as exc:
        return {"valid": False, "format": "xml", "error": f"XML parse error: {str(exc)}"}

    label_counts = Counter()
    has_boxes = False
    has_polygons = False
    schema_type = "unknown_xml"

    # 1. Standard Pascal VOC: <annotation><object><name>leaf</name><bndbox>...
    if root.tag.lower() in ("annotation", "annotations"):
        schema_type = "pascal_voc"
        for obj in root.findall(".//object"):
            name_elem = obj.find("name")
            name = name_elem.text.strip() if name_elem is not None and name_elem.text else "unnamed"
            label_counts[name] += 1
            if obj.find("bndbox") is not None:
                has_boxes = True
            if obj.find("polygon") is not None or obj.find("points") is not None:
                has_polygons = True

    # 2. UNL-CPPD / Hierarchical plant component XML
    # E.g. <plant id="..."><component type="leaf"> or <leaf id="...">
    elif "plant" in root.tag.lower() or "component" in root.tag.lower() or root.findall(".//component") or root.findall(".//leaf"):
        schema_type = "unl_cppd_component_xml"
        # Search for component tags or elements with 'type', 'name', or 'id'
        for comp in root.findall(".//component"):
            ctype = comp.get("type") or comp.get("name") or comp.tag
            label_counts[ctype] += 1
        for leaf in root.findall(".//leaf"):
            label_counts["leaf"] += 1
        for stem in root.findall(".//stem"):
            label_counts["stem"] += 1
        for tassel in root.findall(".//tassel"):
            label_counts["tassel"] += 1
        for ear in root.findall(".//ear"):
            label_counts["ear"] += 1

    # 3. Generic XML fallback
    else:
        schema_type = f"custom_xml_{root.tag}"
        for elem in root.iter():
            if elem.tag.lower() in ("object", "item", "part", "component", "annotation"):
                lbl = elem.get("name") or elem.get("label") or elem.get("class") or elem.tag
                label_counts[lbl] += 1

    return {
        "valid": True,
        "format": "xml",
        "schema_type": schema_type,
        "label_counts": dict(label_counts),
        "total_instances": sum(label_counts.values()),
        "has_boxes": has_boxes,
        "has_polygons": has_polygons,
    }


def inspect_json_file(json_path: Path) -> Dict[str, Any]:
    """Parse JSON annotation and detect COCO, LabelMe, or custom structures."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        return {"valid": False, "format": "json", "error": f"JSON parse error: {str(exc)}"}

    label_counts = Counter()
    schema_type = "custom_json"
    has_boxes = False
    has_polygons = False

    if isinstance(data, dict):
        # 1. COCO format: {"images": [...], "annotations": [...], "categories": [...]}
        if "categories" in data and "annotations" in data:
            schema_type = "coco"
            cat_id_to_name = {c["id"]: c.get("name", str(c["id"])) for c in data.get("categories", [])}
            for ann in data.get("annotations", []):
                cid = ann.get("category_id")
                name = cat_id_to_name.get(cid, f"category_{cid}")
                label_counts[name] += 1
                if "bbox" in ann:
                    has_boxes = True
                if "segmentation" in ann and ann["segmentation"]:
                    has_polygons = True

        # 2. LabelMe format: {"shapes": [{"label": ..., "points": ...}]}
        elif "shapes" in data:
            schema_type = "labelme"
            for shape in data.get("shapes", []):
                lbl = shape.get("label", "unnamed")
                label_counts[lbl] += 1
                shape_type = shape.get("shape_type", "")
                if shape_type in ("rectangle",):
                    has_boxes = True
                elif shape_type in ("polygon", "linestrip"):
                    has_polygons = True

        # 3. Via VIA (VGG Image Annotator)
        elif "_via_settings" in data or "_via_img_metadata" in data:
            schema_type = "via"
            for _, img_meta in data.get("_via_img_metadata", {}).items():
                for reg in img_meta.get("regions", []):
                    attr = reg.get("region_attributes", {})
                    lbl = attr.get("name") or attr.get("type") or attr.get("label") or "region"
                    label_counts[lbl] += 1

    return {
        "valid": True,
        "format": "json",
        "schema_type": schema_type,
        "label_counts": dict(label_counts),
        "total_instances": sum(label_counts.values()),
        "has_boxes": has_boxes,
        "has_polygons": has_polygons,
    }


def inspect_txt_file(txt_path: Path) -> Dict[str, Any]:
    """Parse TXT files to identify YOLO-style or list-style annotations."""
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
    except Exception as exc:
        return {"valid": False, "format": "txt", "error": f"TXT read error: {str(exc)}"}

    label_counts = Counter()
    schema_type = "unknown_txt"
    has_boxes = False
    has_polygons = False

    # Check for YOLO bounding box format: <class_id> <x_center> <y_center> <w> <h>
    is_yolo = True
    for line in lines:
        parts = line.split()
        if len(parts) == 5:
            try:
                cid = parts[0]
                vals = [float(v) for v in parts[1:]]
                # Check normalized values (0 to 1)
                if all(0.0 <= v <= 1.05 for v in vals):
                    label_counts[f"class_{cid}"] += 1
                    has_boxes = True
                else:
                    is_yolo = False
                    break
            except ValueError:
                is_yolo = False
                break
        elif len(parts) > 5 and len(parts) % 2 == 1:
            # YOLO segmentation format: <class_id> x1 y1 x2 y2 ...
            try:
                cid = parts[0]
                vals = [float(v) for v in parts[1:]]
                if all(0.0 <= v <= 1.05 for v in vals):
                    label_counts[f"class_{cid}"] += 1
                    has_polygons = True
                else:
                    is_yolo = False
                    break
            except ValueError:
                is_yolo = False
                break
        else:
            is_yolo = False
            break

    if is_yolo and lines:
        schema_type = "yolo_segmentation" if has_polygons else "yolo_bbox"

    return {
        "valid": True,
        "format": "txt",
        "schema_type": schema_type,
        "label_counts": dict(label_counts),
        "total_instances": sum(label_counts.values()),
        "has_boxes": has_boxes,
        "has_polygons": has_polygons,
    }


def inspect_annotations(
    data_dir: Path,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Inspect all annotations inside data_dir and check alignment with images."""
    data_dir = Path(data_dir).resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    print("=" * 70)
    print(f"ANNOTATION INSPECTION & ALIGNMENT AUDIT")
    print(f"Target Directory: {data_dir}")
    print("=" * 70)

    # Gather images and annotation files
    image_paths: List[Path] = []
    annotation_paths: List[Path] = []

    for p in data_dir.rglob("*"):
        if p.is_file() and not p.name.startswith("."):
            ext = p.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                image_paths.append(p)
            elif ext in ANNOTATION_EXTENSIONS:
                annotation_paths.append(p)

    image_stems = {p.stem: p for p in image_paths}
    annotation_stems = {p.stem: p for p in annotation_paths}

    print(f"Total image files found: {len(image_paths)}")
    print(f"Total annotation files found: {len(annotation_paths)}")

    format_distribution = Counter()
    schema_distribution = Counter()
    aggregate_labels = Counter()
    malformed_files: List[Dict[str, str]] = []
    annotated_image_count = 0
    total_instances = 0

    for ann_path in annotation_paths:
        ext = ann_path.suffix.lower()
        format_distribution[ext] += 1
        rel_str = str(ann_path.relative_to(data_dir)).replace("\\", "/")

        if ext == ".xml":
            res = inspect_xml_file(ann_path)
        elif ext == ".json":
            res = inspect_json_file(ann_path)
        elif ext == ".txt":
            res = inspect_txt_file(ann_path)
        elif ext == ".csv":
            res = {"valid": True, "format": "csv", "schema_type": "tabular_csv", "label_counts": {}}
        else:
            res = {"valid": False, "format": ext, "error": "Unsupported annotation format"}

        if not res.get("valid"):
            malformed_files.append({"path": rel_str, "error": res.get("error", "Invalid format")})
            continue

        schema_type = res.get("schema_type", "unknown")
        schema_distribution[schema_type] += 1
        label_counts = res.get("label_counts", {})
        for lbl, count in label_counts.items():
            aggregate_labels[lbl] += count

        inst_count = res.get("total_instances", 0)
        total_instances += inst_count
        if inst_count > 0:
            annotated_image_count += 1

    # Check Stem Alignment (images without annotation, annotations without images)
    images_without_annotation = [str(p.relative_to(data_dir)).replace("\\", "/") for stem, p in image_stems.items() if stem not in annotation_stems]
    annotations_without_image = [str(p.relative_to(data_dir)).replace("\\", "/") for stem, p in annotation_stems.items() if stem not in image_stems]

    summary: Dict[str, Any] = {
        "dataset_root": str(data_dir),
        "total_images": len(image_paths),
        "total_annotation_files": len(annotation_paths),
        "format_distribution": dict(format_distribution),
        "schema_distribution": dict(schema_distribution),
        "aggregate_labels": dict(aggregate_labels),
        "total_annotated_instances": total_instances,
        "malformed_annotations_count": len(malformed_files),
        "malformed_annotations": malformed_files,
        "images_without_annotations_count": len(images_without_annotation),
        "annotations_without_images_count": len(annotations_without_image),
        "sample_unannotated_images": images_without_annotation[:10],
        "sample_orphan_annotations": annotations_without_image[:10],
    }

    # Save summary
    if output_json is None:
        output_json = Path(__file__).resolve().parent.parent / "reports" / "annotation_inspection.json"

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("-" * 70)
    print("ANNOTATION INSPECTION SUMMARY:")
    print(f"  Annotation Formats Detected: {dict(format_distribution)}")
    print(f"  Schemas: {dict(schema_distribution)}")
    print(f"  Total Annotated Instances: {total_instances}")
    print(f"  Detected Labels & Counts: {dict(aggregate_labels)}")
    print(f"  Malformed Annotations: {len(malformed_files)}")
    print(f"  Images without Annotation: {len(images_without_annotation)}")
    print(f"  Orphan Annotations without Image: {len(annotations_without_image)}")
    print(f"  Summary saved to: {output_json}")
    print("-" * 70)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Inspect dataset annotations, schemas, labels, and alignment.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets" / "raw",
        help="Dataset root directory (default: corn_phenotyping/datasets/raw)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path for saving inspection results JSON",
    )
    args = parser.parse_args()

    try:
        inspect_annotations(args.data_dir, args.output_json)
    except Exception as exc:
        print(f"Error inspecting annotations: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
