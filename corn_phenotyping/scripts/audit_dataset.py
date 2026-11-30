#!/usr/bin/env python3
"""Dataset Audit Script for Corn Plant Phenotyping.

Recursively scans a dataset directory, validates image integrity, extracts
dimensions and channel metadata, detects corrupted/unreadable files, and
generates a comprehensive CSV manifest and JSON summary.

Usage:
    python corn_phenotyping/scripts/audit_dataset.py --data-dir corn_phenotyping/datasets/raw
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def check_image_file(file_path: Path) -> Tuple[bool, Optional[int], Optional[int], Optional[int], Optional[str], Optional[str]]:
    """Validate image file integrity and extract dimensions.

    Returns:
        (is_valid, width, height, channels, format_detected, error_message)
    """
    if not file_path.exists():
        return False, None, None, None, None, "File does not exist"

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        return False, None, None, None, None, "Zero-byte empty file"

    if Image is None:
        return False, None, None, None, None, "Pillow library not available"

    try:
        with Image.open(file_path) as img:
            # Verify file integrity without loading full raster
            img.verify()

        # Reopen to read dimensions and mode safely after verify()
        with Image.open(file_path) as img:
            width, height = img.size
            img_format = img.format or file_path.suffix.lstrip(".").upper()
            mode = img.mode

            if mode in ("RGB", "BGR"):
                channels = 3
            elif mode in ("RGBA", "BGRA", "CMYK"):
                channels = 4
            elif mode in ("L", "1", "P"):
                channels = 1
            else:
                channels = len(mode)

            # Check for invalid dimensions
            if width <= 0 or height <= 0:
                return False, width, height, channels, img_format, f"Invalid dimensions ({width}x{height})"

            return True, width, height, channels, img_format, None

    except Exception as exc:
        return False, None, None, None, None, f"Corrupted or unreadable image: {str(exc)}"


def audit_dataset(
    data_dir: Path,
    output_csv: Optional[Path] = None,
    output_summary: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audit the target dataset directory and output manifest and summary."""
    data_dir = Path(data_dir).resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    print("=" * 70)
    print(f"CORN PHENOTYPING DATASET AUDIT")
    print(f"Target Directory: {data_dir}")
    print("=" * 70)

    records: List[Dict[str, Any]] = []
    extension_counts = Counter()
    dir_counts = Counter()
    dimension_counts = Counter()
    channels_counts = Counter()
    corrupted_files: List[Dict[str, str]] = []

    # Recursively find all files
    all_files = [p for p in data_dir.rglob("*") if p.is_file() and not p.name.startswith(".")]

    image_files = [p for p in all_files if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    non_image_files = [p for p in all_files if p.suffix.lower() not in SUPPORTED_EXTENSIONS]

    print(f"Total files located: {len(all_files)}")
    print(f"Candidate image files: {len(image_files)}")
    print(f"Non-image files (annotations, metadata, etc.): {len(non_image_files)}")
    print("\nAuditing image integrity and dimensions...")

    for idx, img_path in enumerate(image_files, start=1):
        rel_path = img_path.relative_to(data_dir)
        ext = img_path.suffix.lower()
        file_size_kb = round(img_path.stat().st_size / 1024.0, 2)
        parent_dir = str(rel_path.parent) if str(rel_path.parent) != "." else "root"

        is_valid, width, height, channels, fmt, err_msg = check_image_file(img_path)

        extension_counts[ext] += 1
        dir_counts[parent_dir] += 1

        if is_valid:
            dimension_counts[f"{width}x{height}"] += 1
            channels_counts[channels] += 1
        else:
            corrupted_files.append({"path": str(rel_path), "error": err_msg or "Unknown error"})

        records.append({
            "filename": img_path.name,
            "relative_path": str(rel_path).replace("\\", "/"),
            "absolute_path": str(img_path),
            "directory": parent_dir,
            "extension": ext,
            "format": fmt or ext.lstrip(".").upper(),
            "file_size_kb": file_size_kb,
            "width": width if width is not None else "",
            "height": height if height is not None else "",
            "channels": channels if channels is not None else "",
            "is_valid": is_valid,
            "error": err_msg or "",
        })

    # Write CSV Manifest
    if output_csv is None:
        output_csv = Path(__file__).resolve().parent.parent / "reports" / "dataset_manifest.csv"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_fields = [
        "filename", "relative_path", "absolute_path", "directory",
        "extension", "format", "file_size_kb", "width", "height",
        "channels", "is_valid", "error"
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nManifest successfully written to: {output_csv}")

    # Build Summary
    valid_count = sum(1 for r in records if r["is_valid"])
    invalid_count = len(records) - valid_count

    summary: Dict[str, Any] = {
        "dataset_root": str(data_dir),
        "total_files_scanned": len(all_files),
        "candidate_images": len(image_files),
        "valid_images": valid_count,
        "corrupted_or_invalid_images": invalid_count,
        "non_image_files": len(non_image_files),
        "extension_distribution": dict(extension_counts),
        "directory_distribution": dict(dir_counts),
        "resolution_distribution": dict(dimension_counts.most_common(10)),
        "channel_distribution": dict(channels_counts),
        "corrupted_files": corrupted_files,
        "manifest_path": str(output_csv),
    }

    if output_summary is None:
        output_summary = Path(__file__).resolve().parent.parent / "reports" / "audit_summary.json"

    output_summary.parent.mkdir(parents=True, exist_ok=True)
    with open(output_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print summary to console
    print("-" * 70)
    print("AUDIT SUMMARY:")
    print(f"  Valid Images: {valid_count} / {len(image_files)}")
    print(f"  Invalid/Corrupted: {invalid_count}")
    print(f"  Extensions: {dict(extension_counts)}")
    print(f"  Top Resolutions: {dict(dimension_counts.most_common(5))}")
    print(f"  Channels: {dict(channels_counts)}")
    if corrupted_files:
        print(f"\n[WARNING] {len(corrupted_files)} corrupted files detected:")
        for cf in corrupted_files[:5]:
            print(f"  - {cf['path']}: {cf['error']}")
        if len(corrupted_files) > 5:
            print(f"  ... and {len(corrupted_files) - 5} more.")
    print("-" * 70)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Audit dataset images, validate integrity, and build manifest.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets" / "raw",
        help="Path to dataset directory (default: corn_phenotyping/datasets/raw)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Path to save the generated CSV manifest",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=None,
        help="Path to save the JSON audit summary",
    )
    args = parser.parse_args()

    try:
        audit_dataset(args.data_dir, args.output_csv, args.output_summary)
    except Exception as exc:
        print(f"Error during audit: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
