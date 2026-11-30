#!/usr/bin/env python3
"""Unified Dataset Report Generator for Corn Plant Phenotyping.

Orchestrates the dataset audit pipeline:
1. Runs audit_dataset (images, extensions, resolutions, integrity).
2. Runs detect_duplicates (SHA-256 exact duplicates).
3. Runs inspect_annotations (schemas, classes, counts, alignment).
4. Synthesizes a clean Markdown and JSON executive audit report.

Usage:
    python corn_phenotyping/scripts/generate_dataset_report.py --data-dir corn_phenotyping/datasets/raw
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

# Ensure package scripts can be imported cleanly
SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))

from corn_phenotyping.scripts.audit_dataset import audit_dataset
from corn_phenotyping.scripts.detect_duplicates import detect_duplicates
from corn_phenotyping.scripts.inspect_annotations import inspect_annotations


def generate_unified_report(
    data_dir: Path,
    output_md: Optional[Path] = None,
    output_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full audit pipeline and generate unified Markdown + JSON reports."""
    data_dir = Path(data_dir).resolve()
    reports_dir = output_md.parent if output_md is not None else (PROJECT_ROOT / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    if output_md is None:
        output_md = reports_dir / "DATASET_AUDIT_REPORT.md"
    if output_json is None:
        output_json = reports_dir / "dataset_audit_report.json"

    print("=" * 70)
    print("STARTING COMPLETE DATASET AUDIT WORKFLOW")
    print(f"Target: {data_dir}")
    print("=" * 70)

    # 1. Run Image Audit
    audit_res = audit_dataset(
        data_dir=data_dir,
        output_csv=reports_dir / "dataset_manifest.csv",
        output_summary=reports_dir / "audit_summary.json",
    )

    # 2. Run Duplicate Detection
    dup_res = detect_duplicates(
        data_dir=data_dir,
        output_json=reports_dir / "duplicate_report.json",
        output_csv=reports_dir / "duplicate_report.csv",
    )

    # 3. Run Annotation Inspection
    ann_res = inspect_annotations(
        data_dir=data_dir,
        output_json=reports_dir / "annotation_inspection.json",
    )

    # 4. Synthesize Combined Metrics
    report_data: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "dataset_root": str(data_dir),
        "image_audit": audit_res,
        "duplicate_audit": dup_res,
        "annotation_audit": ann_res,
    }

    # Write JSON report
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    # Write Markdown Report
    total_imgs = audit_res.get("candidate_images", 0)
    valid_imgs = audit_res.get("valid_images", 0)
    corrupted_imgs = audit_res.get("corrupted_or_invalid_images", 0)
    dup_clusters = dup_res.get("duplicate_clusters_count", 0)
    redundant_files = dup_res.get("redundant_file_count", 0)
    wasted_kb = dup_res.get("wasted_storage_kb", 0.0)

    total_ann = ann_res.get("total_annotation_files", 0)
    total_instances = ann_res.get("total_annotated_instances", 0)
    labels = ann_res.get("aggregate_labels", {})
    missing_ann = ann_res.get("images_without_annotations_count", 0)
    orphan_ann = ann_res.get("annotations_without_images_count", 0)

    # Format Markdown
    md_content = f"""# Corn Plant Phenotyping - Dataset Audit & Quality Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Target Directory:** `{data_dir}`  
**Manifest Path:** [`dataset_manifest.csv`](./dataset_manifest.csv)  
**Duplicate Report:** [`duplicate_report.json`](./duplicate_report.json)  
**Annotation Report:** [`annotation_inspection.json`](./annotation_inspection.json)

---

## 1. Executive Summary

| Metric | Measured Value | Health Status |
| :--- | :--- | :--- |
| **Total Scanned Files** | {audit_res.get("total_files_scanned", 0)} | INFO |
| **Candidate Images** | {total_imgs} | {"OK" if total_imgs > 0 else "WARNING (Empty)"} |
| **Valid Images** | {valid_imgs} | {"PASS" if valid_imgs == total_imgs and total_imgs > 0 else "REVIEW"} |
| **Corrupted / Unreadable Images** | {corrupted_imgs} | {"PASS (0)" if corrupted_imgs == 0 else "FAIL (>0)"} |
| **Duplicate Clusters (SHA-256)** | {dup_clusters} ({redundant_files} redundant files) | {"PASS (None)" if dup_clusters == 0 else "ADVISORY"} |
| **Wasted Storage from Duplicates** | {wasted_kb:.2f} KB | {"PASS" if wasted_kb == 0 else "ADVISORY"} |
| **Annotation Files Detected** | {total_ann} | INFO |
| **Total Labeled Instances** | {total_instances} | INFO |
| **Images Lacking Annotations** | {missing_ann} | {"INFO" if missing_ann == 0 else "PENDING ANNOTATION"} |
| **Orphan Annotations** | {orphan_ann} | {"PASS" if orphan_ann == 0 else "WARNING"} |

---

## 2. Image Distribution & Integrity

### Extensions Detected
```json
{json.dumps(audit_res.get("extension_distribution", {}), indent=2)}
```

### Top Image Dimensions
```json
{json.dumps(audit_res.get("resolution_distribution", {}), indent=2)}
```

### Color Channels
```json
{json.dumps(audit_res.get("channel_distribution", {}), indent=2)}
```

### Corrupted Files ({len(audit_res.get("corrupted_files", []))})
"""
    if audit_res.get("corrupted_files"):
        for cf in audit_res["corrupted_files"]:
            md_content += f"- `{cf['path']}`: {cf['error']}\n"
    else:
        md_content += "No corrupted or truncated images detected.\n"

    md_content += f"""
---

## 3. Duplicate Analysis

- **Total Clusters:** {dup_clusters}
- **Redundant Images:** {redundant_files}
- **Potential Storage Reclaim:** {wasted_kb:.2f} KB
"""
    if dup_res.get("duplicate_clusters"):
        md_content += "\n### Top Duplicate Groups\n"
        for idx, c in enumerate(dup_res["duplicate_clusters"][:5], start=1):
            md_content += f"- **Group {idx}** (Hash: `{c['sha256'][:12]}...`, Size: {c['file_size_kb']} KB, Count: {c['file_count']}):\n"
            for inst in c["all_instances"]:
                md_content += f"  - `{inst}`\n"
    else:
        md_content += "\nNo duplicate images detected.\n"

    md_content += f"""
---

## 4. Annotation & Class Taxonomy Audit

- **Detected Annotation Formats:** `{list(ann_res.get("format_distribution", {}).keys())}`
- **Parsed Annotation Schemas:** `{list(ann_res.get("schema_distribution", {}).keys())}`
- **Total Annotated Instances:** {total_instances}

### Detected Classes & Counts
"""
    if labels:
        md_content += "| Class Name | Annotated Count |\n| :--- | :--- |\n"
        for lbl, count in labels.items():
            md_content += f"| `{lbl}` | {count} |\n"
    else:
        md_content += "No class labels found in examined annotation files.\n"

    md_content += f"""
### Missing / Alignment Discrepancies
- **Images without annotations:** {missing_ann}
- **Annotations without images:** {orphan_ann}
- **Malformed annotation files:** {len(ann_res.get("malformed_annotations", []))}

---

## 5. Next Steps & Recommendations

1. **For UNL-CPPD:** Run script against unzipped download directory once manually obtained.
2. **For Missing Annotations:** If raw images lack ground truth, prepare semi-automated pseudo-labeling or bounding-box tools.
3. **Class Mapping Alignment:** Reconcile UNL-CPPD XML tags (`leaf`, `component`) with `corn_phenotyping/configs/annotation_classes.yaml`.
"""

    with open(output_md, "w", encoding="utf-8") as f:
        f.write(md_content)

    print("\n" + "=" * 70)
    print("UNIFIED AUDIT REPORT COMPLETED")
    print(f"Markdown Report: {output_md}")
    print(f"JSON Report:     {output_json}")
    print("=" * 70)

    return report_data


def main():
    parser = argparse.ArgumentParser(description="Generate complete dataset quality and audit report.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "raw",
        help="Path to dataset directory (default: corn_phenotyping/datasets/raw)",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Path for generated Markdown report",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path for generated JSON report",
    )
    args = parser.parse_args()

    try:
        generate_unified_report(args.data_dir, args.output_md, args.output_json)
    except Exception as exc:
        print(f"Error generating dataset report: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
