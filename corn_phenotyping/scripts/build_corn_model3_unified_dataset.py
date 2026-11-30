#!/usr/bin/env python3
"""
Unified Corn Phenotyping Model 3 Dataset Builder.

Builds an isolated, leakage-free, source-aware dataset at:
    corn_phenotyping/datasets/processed/corn_model3_unified_v1/

Ingests all five raw datasets without altering original files:
  1. corn seed 1.yolov8
  2. corn seed 2.yolov8
  3. corn stem.yolov8
  4. corn with leave.yolov8
  5. full corn.v1i.coco-segmentation (1)

Features:
  - Maps classes strictly by normalized class name (never by original numeric ID).
  - Keeps generic `kernel` separate from `filled_region`.
  - Decodes COCO compressed RLE masks & polygons without pycocotools dependency.
  - Preserves exact bounding boxes & polygon segmentations without fabricating missing shapes.
  - Records per-image source-aware annotation availability (13-class availability vector)
    so unannotated classes are never treated as background negatives during training.
  - Detects exact SHA-256 duplicates across all sources and guarantees zero cross-split leakage.
  - Creates deterministic 70/15/15 stratified train/val/test splits (seed=42).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent  # corn_phenotyping/
RAW_BASE = ROOT / "datasets" / "raw" / "corn_kajal" / "corn_"
DEST = ROOT / "datasets" / "processed" / "corn_model3_unified_v1"
SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

UNIFIED_CLASSES: List[str] = [
    "plant",                  # 0
    "ear",                    # 1
    "filled_region",          # 2
    "empty_region",           # 3
    "underdeveloped_region",  # 4
    "kernel",                 # 5
    "damaged_region",         # 6
    "disease_region",         # 7
    "leaf",                   # 8
    "stem",                   # 9
    "silk",                   # 10
    "tassel",                 # 11
    "husk",                   # 12
]
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(UNIFIED_CLASSES)}

# Strict name-based normalization mapping (never by numeric ID)
NORMALIZED_NAME_MAP: Dict[str, str] = {
    "plant": "plant",
    "full_corn": "plant",
    "whole_plant": "plant",
    "corn_plant": "plant",
    "ear": "ear",
    "corn_ear": "ear",
    "cob": "ear",
    "filled_kernel_region": "filled_region",
    "filled_region": "filled_region",
    "filled_kernel": "filled_region",
    "empty_kernel": "empty_region",
    "empty_cob_region": "empty_region",
    "empty_kernel_space": "empty_region",
    "empty_region": "empty_region",
    "underdeveloped_kernel_region": "underdeveloped_region",
    "underdeveloped_region": "underdeveloped_region",
    "underdeveloped_kernel": "underdeveloped_region",
    "kernel": "kernel",
    "kernels": "kernel",
    "damaged_kernel_region": "damaged_region",
    "damage_part": "damaged_region",
    "damage_area": "damaged_region",
    "damaged_region": "damaged_region",
    "disease_part": "disease_region",
    "disease_area": "disease_region",
    "disease_region": "disease_region",
    "leave": "leaf",
    "leaves": "leaf",
    "leaf": "leaf",
    "stem": "stem",
    "stalk": "stem",
    "silk": "silk",
    "silks": "silk",
    "sliks": "silk",
    "slik": "silk",
    "tessel": "tassel",
    "tassel": "tassel",
    "tassels": "tassel",
    "husk": "husk",
    "husks": "husk",
}

SOURCES = [
    {"name": "corn seed 1.yolov8", "format": "yolov8"},
    {"name": "corn seed 2.yolov8", "format": "yolov8"},
    {"name": "corn stem.yolov8", "format": "yolov8"},
    {"name": "corn with leave.yolov8", "format": "yolov8"},
    {"name": "full corn.v1i.coco-segmentation (1)", "format": "coco"},
]


def normalize_raw_name(name: str) -> str:
    s = str(name).strip().lower().rstrip(".")
    s = s.replace("-", "_").replace(" ", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def map_class_name(raw_name: str) -> Optional[str]:
    norm = normalize_raw_name(raw_name)
    return NORMALIZED_NAME_MAP.get(norm)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_coco_rle(rle: Dict[str, Any]) -> np.ndarray:
    """Exact pure-Python COCO compressed RLE string decoder."""
    counts = rle["counts"]
    h, w = int(rle["size"][0]), int(rle["size"][1])
    if isinstance(counts, list):
        cnts = [int(c) for c in counts]
    else:
        s = str(counts)
        cnts = []
        p = 0
        n = len(s)
        while p < n:
            x = 0
            k = 0
            more = True
            while more:
                c = ord(s[p]) - 48
                x |= (c & 0x1F) << (5 * k)
                more = bool(c & 0x20)
                p += 1
                k += 1
                if not more and (c & 0x10):
                    x |= -1 << (5 * k)
            if len(cnts) > 2:
                x += cnts[-2]
            cnts.append(x)

    flat = np.zeros(h * w, dtype=np.uint8)
    idx = 0
    val = 0
    for c in cnts:
        if val == 1 and c > 0:
            flat[idx : idx + c] = 1
        idx += c
        val = 1 - val
    return flat.reshape((h, w), order="F")


def mask_to_normalized_polygons(mask: np.ndarray, width: int, height: int) -> List[List[float]]:
    """Extracts external normalized polygon coordinates from a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: List[List[float]] = []
    # Sort largest area first
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours:
        if len(cnt) < 3:
            continue
        area = cv2.contourArea(cnt)
        if area < 4.0 and len(polygons) > 0:
            continue
        peri = cv2.arcLength(cnt, True)
        if len(cnt) > 16 and peri > 0:
            cnt = cv2.approxPolyDP(cnt, 0.0015 * peri, True)
        if len(cnt) < 3:
            continue
        pts = cnt.reshape(-1, 2)
        flat: List[float] = []
        for x, y in pts:
            nx = min(1.0, max(0.0, float(x) / float(width)))
            ny = min(1.0, max(0.0, float(y) / float(height)))
            flat.extend([round(nx, 6), round(ny, 6)])
        if len(flat) >= 6:
            polygons.append(flat)
    return polygons


def polygon_to_bbox_norm(coords: List[float]) -> List[float]:
    xs = coords[0::2]
    ys = coords[1::2]
    return [
        round(min(1.0, max(0.0, min(xs))), 6),
        round(min(1.0, max(0.0, min(ys))), 6),
        round(min(1.0, max(0.0, max(xs))), 6),
        round(min(1.0, max(0.0, max(ys))), 6),
    ]


def yolo_bbox_to_xyxy_norm(xc: float, yc: float, w: float, h: float) -> List[float]:
    x1 = min(1.0, max(0.0, xc - w / 2.0))
    y1 = min(1.0, max(0.0, yc - h / 2.0))
    x2 = min(1.0, max(0.0, xc + w / 2.0))
    y2 = min(1.0, max(0.0, yc + h / 2.0))
    return [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]


def parse_yolov8_source(source_dir: Path, source_name: str, stats: Counter) -> List[Dict[str, Any]]:
    yaml_path = source_dir / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing data.yaml in {source_dir}")
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw_names = cfg.get("names", [])
    if isinstance(raw_names, list):
        id_to_raw = {i: str(n) for i, n in enumerate(raw_names)}
    else:
        id_to_raw = {int(k): str(v) for k, v in raw_names.items()}

    source_annotated_classes: Set[str] = set()
    id_to_unified: Dict[int, str] = {}
    for raw_id, raw_name in id_to_raw.items():
        mapped = map_class_name(raw_name)
        if mapped is not None:
            id_to_unified[raw_id] = mapped
            source_annotated_classes.add(mapped)
        else:
            stats[f"excluded_schema_class:{raw_name}"] += 1

    records: List[Dict[str, Any]] = []
    for split_sub in ("train", "valid", "val", "test"):
        img_dir = source_dir / split_sub / "images"
        lbl_dir = source_dir / split_sub / "labels"
        if not img_dir.exists():
            continue

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                with Image.open(img_path) as im:
                    width, height = im.size
            except Exception:
                stats["unreadable_image"] += 1
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                stats["missing_label_file"] += 1
                continue

            instances: List[Dict[str, Any]] = []
            orig_classes_seen: Set[str] = set()
            norm_classes_seen: Set[str] = set()

            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    raw_cid = int(float(parts[0]))
                except ValueError:
                    stats["malformed_line"] += 1
                    continue

                raw_cls_name = id_to_raw.get(raw_cid, str(raw_cid))
                mapped_name = id_to_unified.get(raw_cid)
                if mapped_name is None:
                    stats["skipped_unmapped_annotation"] += 1
                    continue

                try:
                    coords = [float(v) for v in parts[1:]]
                except ValueError:
                    stats["malformed_line"] += 1
                    continue

                coords = [min(1.0, max(0.0, c)) for c in coords]
                mapped_id = CLASS_TO_ID[mapped_name]
                orig_classes_seen.add(raw_cls_name.strip())
                norm_classes_seen.add(mapped_name)

                if len(coords) == 4:
                    bbox_xyxy = yolo_bbox_to_xyxy_norm(coords[0], coords[1], coords[2], coords[3])
                    if bbox_xyxy[2] <= bbox_xyxy[0] or bbox_xyxy[3] <= bbox_xyxy[1]:
                        stats["degenerate_bbox"] += 1
                        continue
                    instances.append({
                        "class_id": mapped_id,
                        "class_name": mapped_name,
                        "original_class_name": raw_cls_name.strip(),
                        "bbox_xyxy_norm": bbox_xyxy,
                        "polygons_norm": [],
                        "has_polygon": False,
                    })
                    stats["bbox_only_annotations"] += 1
                elif len(coords) >= 6 and len(coords) % 2 == 0:
                    poly = [round(c, 6) for c in coords]
                    bbox_xyxy = polygon_to_bbox_norm(poly)
                    if bbox_xyxy[2] <= bbox_xyxy[0] or bbox_xyxy[3] <= bbox_xyxy[1]:
                        stats["degenerate_polygon"] += 1
                        continue
                    instances.append({
                        "class_id": mapped_id,
                        "class_name": mapped_name,
                        "original_class_name": raw_cls_name.strip(),
                        "bbox_xyxy_norm": bbox_xyxy,
                        "polygons_norm": [poly],
                        "has_polygon": True,
                    })
                    stats["polygon_annotations"] += 1
                else:
                    stats["malformed_coords"] += 1

            if not instances:
                stats["empty_usable_annotations"] += 1
                continue

            digest = sha256_file(img_path)
            records.append({
                "source_dataset": source_name,
                "source_format": "yolov8",
                "source_filename": img_path.name,
                "image_path": img_path,
                "sha256": digest,
                "width": width,
                "height": height,
                "source_annotated_classes": sorted(source_annotated_classes | norm_classes_seen),
                "original_classes_present": sorted(orig_classes_seen),
                "normalized_classes_present": sorted(norm_classes_seen),
                "instances": instances,
            })

    return records


def parse_coco_source(source_dir: Path, source_name: str, stats: Counter) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for split_sub in ("train", "valid", "val", "test"):
        split_dir = source_dir / split_sub
        coco_path = split_dir / "_annotations.coco.json"
        if not coco_path.exists():
            continue

        coco = json.loads(coco_path.read_text(encoding="utf-8"))
        cats = coco.get("categories", [])
        id_to_raw: Dict[int, str] = {}
        id_to_unified: Dict[int, str] = {}
        source_annotated_classes: Set[str] = set()

        # In Roboflow COCO exports, root supercategory='none' is the project container (0 annotations).
        used_cat_ids = {int(a["category_id"]) for a in coco.get("annotations", [])}
        for c in cats:
            cid = int(c["id"])
            cname = str(c["name"])
            supercat = str(c.get("supercategory", "")).lower()
            id_to_raw[cid] = cname
            if supercat == "none" and cid not in used_cat_ids:
                continue
            mapped = map_class_name(cname)
            if mapped is not None:
                id_to_unified[cid] = mapped
                source_annotated_classes.add(mapped)
            else:
                stats[f"excluded_schema_class:{cname}"] += 1

        anns_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            anns_by_img[int(ann["image_id"])].append(ann)

        for img_info in coco.get("images", []):
            img_id = int(img_info["id"])
            fname = img_info["file_name"]
            img_path = split_dir / fname
            if not img_path.exists():
                stats["missing_coco_image"] += 1
                continue
            try:
                with Image.open(img_path) as im:
                    width, height = im.size
            except Exception:
                stats["unreadable_image"] += 1
                continue

            instances: List[Dict[str, Any]] = []
            orig_classes_seen: Set[str] = set()
            norm_classes_seen: Set[str] = set()

            for ann in anns_by_img.get(img_id, []):
                cid = int(ann["category_id"])
                raw_cls_name = id_to_raw.get(cid, str(cid))
                mapped_name = id_to_unified.get(cid)
                if mapped_name is None:
                    stats["skipped_unmapped_annotation"] += 1
                    continue

                mapped_id = CLASS_TO_ID[mapped_name]
                seg = ann.get("segmentation")
                polygons_norm: List[List[float]] = []
                has_polygon = False

                if isinstance(seg, dict) and "counts" in seg and "size" in seg:
                    mask = decode_coco_rle(seg)
                    polygons_norm = mask_to_normalized_polygons(mask, width, height)
                    has_polygon = len(polygons_norm) > 0
                    if has_polygon:
                        stats["coco_rle_decoded_to_poly"] += 1
                elif isinstance(seg, list):
                    for part in seg:
                        if isinstance(part, list) and len(part) >= 6 and len(part) % 2 == 0:
                            poly = []
                            for idx in range(0, len(part), 2):
                                nx = min(1.0, max(0.0, float(part[idx]) / float(width)))
                                ny = min(1.0, max(0.0, float(part[idx + 1]) / float(height)))
                                poly.extend([round(nx, 6), round(ny, 6)])
                            polygons_norm.append(poly)
                    has_polygon = len(polygons_norm) > 0
                    if has_polygon:
                        stats["coco_poly_annotations"] += 1

                # Always extract bbox safely
                bbox_coco = ann.get("bbox", [])
                if len(bbox_coco) == 4:
                    bx, by, bw, bh = [float(v) for v in bbox_coco]
                    bbox_xyxy = [
                        round(min(1.0, max(0.0, bx / float(width))), 6),
                        round(min(1.0, max(0.0, by / float(height))), 6),
                        round(min(1.0, max(0.0, (bx + bw) / float(width))), 6),
                        round(min(1.0, max(0.0, (by + bh) / float(height))), 6),
                    ]
                elif polygons_norm:
                    bbox_xyxy = polygon_to_bbox_norm(polygons_norm[0])
                else:
                    stats["missing_geometry"] += 1
                    continue

                if bbox_xyxy[2] <= bbox_xyxy[0] or bbox_xyxy[3] <= bbox_xyxy[1]:
                    stats["degenerate_coco_bbox"] += 1
                    continue

                orig_classes_seen.add(raw_cls_name.strip())
                norm_classes_seen.add(mapped_name)
                instances.append({
                    "class_id": mapped_id,
                    "class_name": mapped_name,
                    "original_class_name": raw_cls_name.strip(),
                    "bbox_xyxy_norm": bbox_xyxy,
                    "polygons_norm": polygons_norm,
                    "has_polygon": has_polygon,
                })

            if not instances:
                stats["empty_usable_annotations"] += 1
                continue

            digest = sha256_file(img_path)
            records.append({
                "source_dataset": source_name,
                "source_format": "coco-segmentation",
                "source_filename": fname,
                "image_path": img_path,
                "sha256": digest,
                "width": width,
                "height": height,
                "source_annotated_classes": sorted(source_annotated_classes | norm_classes_seen),
                "original_classes_present": sorted(orig_classes_seen),
                "normalized_classes_present": sorted(norm_classes_seen),
                "instances": instances,
            })

    return records


def deduplicate_records(all_records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """
    Deduplicates exact SHA-256 matches so duplicates never cross splits.
    Keeps the copy with the highest number of valid instances (and merges source availability
    only if same source domain; otherwise retains the selected source's clean annotation set).
    """
    by_hash: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in all_records:
        by_hash[rec["sha256"]].append(rec)

    unique_records: List[Dict[str, Any]] = []
    duplicate_log: List[Dict[str, str]] = []

    for digest, group in by_hash.items():
        if len(group) == 1:
            rec = group[0]
            rec["duplicate_sources"] = ""
            unique_records.append(rec)
            continue

        # Deterministic selection: richest instance count, then polygon count, then source name
        group_sorted = sorted(
            group,
            key=lambda r: (
                -len(r["instances"]),
                -sum(1 for inst in r["instances"] if inst["has_polygon"]),
                r["source_dataset"],
                r["source_filename"],
            ),
        )
        kept = group_sorted[0]
        dropped = group_sorted[1:]
        kept["duplicate_sources"] = "; ".join(
            f"{d['source_dataset']}/{d['source_filename']}" for d in dropped
        )
        unique_records.append(kept)
        for d in dropped:
            duplicate_log.append({
                "sha256": digest,
                "kept": f"{kept['source_dataset']}/{kept['source_filename']}",
                "dropped": f"{d['source_dataset']}/{d['source_filename']}",
            })

    return unique_records, duplicate_log


def stratified_split(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministic 70/15/15 split stratified by (source_dataset, dominant_class)."""
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        cls_counts = Counter(inst["class_name"] for inst in rec["instances"])
        dom_cls = sorted(cls_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        groups[(rec["source_dataset"], dom_cls)].append(rec)

    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    rng = random.Random(SEED)

    for key in sorted(groups.keys()):
        grp = sorted(groups[key], key=lambda r: (r["sha256"], r["source_filename"]))
        rng.shuffle(grp)
        n = len(grp)
        if n >= 5:
            n_val = max(1, round(n * 0.15))
            n_test = max(1, round(n * 0.15))
            n_train = n - n_val - n_test
        elif n == 4:
            n_train, n_val, n_test = 2, 1, 1
        elif n == 3:
            n_train, n_val, n_test = 1, 1, 1
        elif n == 2:
            n_train, n_val, n_test = 1, 1, 0
        else:
            n_train, n_val, n_test = 1, 0, 0

        splits["train"].extend(grp[:n_train])
        splits["val"].extend(grp[n_train : n_train + n_val])
        splits["test"].extend(grp[n_train + n_val :])

    for sp in splits.values():
        rng.shuffle(sp)
    return splits


def build_dataset(dest_dir: Path = DEST) -> Dict[str, Any]:
    if not RAW_BASE.exists():
        raise FileNotFoundError(f"Raw base directory not found: {RAW_BASE}")

    if dest_dir.exists():
        raise FileExistsError(
            f"Destination {dest_dir} already exists! Refusing to overwrite existing output directory."
        )

    stats: Counter = Counter()
    all_records: List[Dict[str, Any]] = []

    for src in SOURCES:
        sdir = RAW_BASE / src["name"]
        if not sdir.exists():
            raise FileNotFoundError(f"Source dataset missing: {sdir}")
        if src["format"] == "yolov8":
            recs = parse_yolov8_source(sdir, src["name"], stats)
        elif src["format"] == "coco":
            recs = parse_coco_source(sdir, src["name"], stats)
        else:
            raise ValueError(f"Unknown format: {src['format']}")
        stats[f"source_images:{src['name']}"] = len(recs)
        all_records.extend(recs)

    unique_records, duplicate_log = deduplicate_records(all_records)
    splits = stratified_split(unique_records)

    dest_dir.mkdir(parents=True, exist_ok=False)
    manifest_rows: List[Dict[str, Any]] = []
    class_counts_overall: Counter = Counter()
    class_counts_by_split: Dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    source_counts_by_split: Dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}

    for split_name in ("train", "val", "test"):
        split_recs = splits[split_name]
        img_out = dest_dir / split_name / "images"
        lbl_out = dest_dir / split_name / "labels"
        ann_out = dest_dir / split_name / "annotations"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        ann_out.mkdir(parents=True, exist_ok=True)

        for idx, rec in enumerate(split_recs):
            stem = f"{split_name}_{idx:05d}"
            ext = rec["image_path"].suffix.lower()
            out_img_name = f"{stem}{ext}"
            shutil.copy2(rec["image_path"], img_out / out_img_name)

            # Write standard YOLO polygon labels for instances with polygons
            yolo_lines: List[str] = []
            per_cls_counts: Counter = Counter()
            for inst in rec["instances"]:
                cid = inst["class_id"]
                cname = inst["class_name"]
                per_cls_counts[cname] += 1
                class_counts_overall[cname] += 1
                class_counts_by_split[split_name][cname] += 1

                if inst["has_polygon"]:
                    for poly in inst["polygons_norm"]:
                        yolo_lines.append(
                            f"{cid} " + " ".join(f"{v:.6f}" for v in poly)
                        )

            (lbl_out / f"{stem}.txt").write_text(
                ("\n".join(yolo_lines) + "\n") if yolo_lines else "",
                encoding="utf-8",
            )

            # Availability mask vector [13] for source-aware masked loss
            avail_set = set(rec["source_annotated_classes"])
            availability_mask = {c: (1 if c in avail_set else 0) for c in UNIFIED_CLASSES}

            ann_payload = {
                "split": split_name,
                "output_image": out_img_name,
                "source_dataset": rec["source_dataset"],
                "source_format": rec["source_format"],
                "source_filename": rec["source_filename"],
                "sha256": rec["sha256"],
                "width": rec["width"],
                "height": rec["height"],
                "original_classes_present": rec["original_classes_present"],
                "normalized_classes_present": rec["normalized_classes_present"],
                "annotated_classes_availability": availability_mask,
                "instances": rec["instances"],
            }
            (ann_out / f"{stem}.json").write_text(
                json.dumps(ann_payload, indent=2),
                encoding="utf-8",
            )

            source_counts_by_split[split_name][rec["source_dataset"]] += 1

            row: Dict[str, Any] = {
                "split": split_name,
                "output_image": out_img_name,
                "source_dataset": rec["source_dataset"],
                "source_format": rec["source_format"],
                "source_filename": rec["source_filename"],
                "sha256": rec["sha256"],
                "width": rec["width"],
                "height": rec["height"],
                "original_classes": ";".join(rec["original_classes_present"]),
                "normalized_classes": ";".join(rec["normalized_classes_present"]),
                "annotated_classes_available": ";".join(rec["source_annotated_classes"]),
                "total_instances": len(rec["instances"]),
                "duplicate_sources_merged": rec["duplicate_sources"],
            }
            for cname in UNIFIED_CLASSES:
                row[f"avail_{cname}"] = availability_mask[cname]
                row[f"count_{cname}"] = per_cls_counts[cname]
            manifest_rows.append(row)

    # Write data.yaml
    data_yaml = {
        "path": str(dest_dir.resolve()).replace("\\", "/"),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(UNIFIED_CLASSES),
        "names": UNIFIED_CLASSES,
        "schema_version": "corn_model3_unified_v1",
        "seed": SEED,
        "partial_annotation_masking": True,
    }
    (dest_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False),
        encoding="utf-8",
    )

    # Write manifest.csv
    if manifest_rows:
        with (dest_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

    # Write build_report.txt
    total_source_imgs = len(all_records)
    total_unique = len(unique_records)
    lines = [
        "CORN PHENOTYPING MODEL 3 UNIFIED DATASET BUILD REPORT",
        "=" * 64,
        f"Output Directory: {dest_dir}",
        f"Seed: {SEED}",
        f"Total Source Images Loaded: {total_source_imgs}",
        f"Exact SHA-256 Duplicates Removed: {len(duplicate_log)}",
        f"Final Unique Images: {total_unique}",
        "",
        "Split Counts:",
        f"  train: {len(splits['train'])} ({len(splits['train']) / max(1, total_unique) * 100:.1f}%)",
        f"  val:   {len(splits['val'])} ({len(splits['val']) / max(1, total_unique) * 100:.1f}%)",
        f"  test:  {len(splits['test'])} ({len(splits['test']) / max(1, total_unique) * 100:.1f}%)",
        "",
        "Source Dataset Counts (Raw -> Split Breakdown):",
    ]
    for src in SOURCES:
        sname = src["name"]
        tr_c = source_counts_by_split["train"][sname]
        va_c = source_counts_by_split["val"][sname]
        te_c = source_counts_by_split["test"][sname]
        lines.append(
            f"  {sname}: raw={stats[f'source_images:{sname}']}, kept={tr_c + va_c + te_c} "
            f"(train={tr_c}, val={va_c}, test={te_c})"
        )

    lines.extend(["", "Annotation Instance Counts per Normalized Class (Overall | Train / Val / Test):"])
    for cid, cname in enumerate(UNIFIED_CLASSES):
        ov = class_counts_overall[cname]
        tr_k = class_counts_by_split["train"][cname]
        va_k = class_counts_by_split["val"][cname]
        te_k = class_counts_by_split["test"][cname]
        lines.append(f"  {cid:2d}. {cname:22s}: {ov:5d}  (train={tr_k:4d}, val={va_k:4d}, test={te_k:4d})")

    lines.extend(["", "Processing & Geometry Diagnostics:"])
    for k, v in sorted(stats.items()):
        if not k.startswith("source_images:"):
            lines.append(f"  {k}: {v}")

    if duplicate_log:
        lines.extend(["", f"Exact SHA-256 Duplicates Deduped ({len(duplicate_log)}):"])
        for d in duplicate_log:
            lines.append(f"  [{d['sha256'][:12]}] kept={d['kept']} | dropped={d['dropped']}")

    (dest_dir / "build_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "dest_dir": str(dest_dir),
        "total_source_images": total_source_imgs,
        "duplicates_removed": len(duplicate_log),
        "unique_images": total_unique,
        "splits": {k: len(v) for k, v in splits.items()},
        "class_counts_overall": {c: class_counts_overall[c] for c in UNIFIED_CLASSES},
    }


if __name__ == "__main__":
    summary = build_dataset()
    print(json.dumps(summary, indent=2))
