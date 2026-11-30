#!/usr/bin/env python3
"""Duplicate Detection Script for Corn Plant Phenotyping Dataset.

Detects exact duplicate image files using cryptographic hashing (SHA-256)
with chunked stream reading to ensure minimal memory overhead.
Reports all duplicate clusters without deleting or modifying any files.

Usage:
    python corn_phenotyping/scripts/detect_duplicates.py --data-dir corn_phenotyping/datasets/raw
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CHUNK_SIZE = 65536  # 64 KB chunks for low-memory hash streaming


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a file efficiently using streaming chunks."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            sha256.update(chunk)
    return sha256.hexdigest()


def detect_duplicates(
    data_dir: Path,
    output_json: Optional[Path] = None,
    output_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """Scan directory for exact duplicate images and produce report."""
    data_dir = Path(data_dir).resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    print("=" * 70)
    print(f"EXACT DUPLICATE DETECTION (SHA-256)")
    print(f"Target Directory: {data_dir}")
    print("=" * 70)

    # 1. Quick size-based filtering before hashing (optimization for large datasets)
    size_map: Dict[int, List[Path]] = defaultdict(list)
    total_images = 0

    for path in data_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.name.startswith("."):
            total_images += 1
            try:
                size_map[path.stat().st_size].append(path)
            except OSError:
                continue

    print(f"Found {total_images} total image files.")
    potential_dup_files = sum(len(paths) for paths in size_map.values() if len(paths) > 1)
    print(f"Candidates sharing identical file sizes: {potential_dup_files} across {sum(1 for paths in size_map.values() if len(paths) > 1)} size groups.")

    # 2. Hash only files that share sizes with other files (plus compute hash for single files if verifying all)
    hash_map: Dict[str, List[Path]] = defaultdict(list)
    hashed_count = 0

    for size, paths in size_map.items():
        if len(paths) > 1:
            for p in paths:
                try:
                    f_hash = compute_file_hash(p)
                    hash_map[f_hash].append(p)
                    hashed_count += 1
                except Exception as exc:
                    print(f"Warning: could not read {p}: {exc}", file=sys.stderr)

    # 3. Extract duplicate clusters
    duplicate_clusters: List[Dict[str, Any]] = []
    total_duplicate_files = 0
    wasted_bytes = 0

    for f_hash, paths in hash_map.items():
        if len(paths) > 1:
            size_bytes = paths[0].stat().st_size
            cluster_wasted = size_bytes * (len(paths) - 1)
            wasted_bytes += cluster_wasted
            total_duplicate_files += len(paths)

            duplicate_clusters.append({
                "sha256": f_hash,
                "file_count": len(paths),
                "file_size_bytes": size_bytes,
                "file_size_kb": round(size_bytes / 1024.0, 2),
                "potential_space_savings_kb": round(cluster_wasted / 1024.0, 2),
                "primary_instance": str(paths[0].relative_to(data_dir)).replace("\\", "/"),
                "all_instances": [str(p.relative_to(data_dir)).replace("\\", "/") for p in paths],
            })

    duplicate_clusters.sort(key=lambda x: x["file_count"], reverse=True)

    summary: Dict[str, Any] = {
        "dataset_root": str(data_dir),
        "total_images_scanned": total_images,
        "unique_images_estimated": total_images - (total_duplicate_files - len(duplicate_clusters)),
        "duplicate_clusters_count": len(duplicate_clusters),
        "total_duplicate_files_involved": total_duplicate_files,
        "redundant_file_count": total_duplicate_files - len(duplicate_clusters),
        "wasted_storage_kb": round(wasted_bytes / 1024.0, 2),
        "duplicate_clusters": duplicate_clusters,
    }

    # 4. Save outputs
    reports_dir = Path(__file__).resolve().parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if output_json is None:
        output_json = reports_dir / "duplicate_report.json"
    if output_csv is None:
        output_csv = reports_dir / "duplicate_report.csv"

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Flatten clusters for CSV
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_rows = []
    for c_idx, c in enumerate(duplicate_clusters, start=1):
        for role_idx, f_rel in enumerate(c["all_instances"]):
            csv_rows.append({
                "cluster_id": c_idx,
                "sha256": c["sha256"],
                "role": "primary" if role_idx == 0 else "duplicate_copy",
                "relative_path": f_rel,
                "file_size_kb": c["file_size_kb"],
            })

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["cluster_id", "sha256", "role", "relative_path", "file_size_kb"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print("-" * 70)
    print("DUPLICATE DETECTION SUMMARY:")
    print(f"  Total Images Scanned: {total_images}")
    print(f"  Duplicate Clusters Found: {len(duplicate_clusters)}")
    print(f"  Total Redundant Files: {summary['redundant_file_count']}")
    print(f"  Wasted Space: {summary['wasted_storage_kb']} KB")
    print(f"  Reports Saved: {output_json} & {output_csv}")
    print("-" * 70)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Detect exact duplicate images using SHA-256 hashes.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "datasets" / "raw",
        help="Target dataset directory (default: corn_phenotyping/datasets/raw)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path for duplicate JSON report",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Path for duplicate CSV report",
    )
    args = parser.parse_args()

    try:
        detect_duplicates(args.data_dir, args.output_json, args.output_csv)
    except Exception as exc:
        print(f"Error during duplicate detection: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
