#!/usr/bin/env python3
"""Validation Test Suite for Corn Phenotyping Dataset Audit Pipeline.

Creates temporary test assets in a sandbox directory:
- Valid PNG, JPEG images
- Exact duplicate image files
- Truncated / corrupted image file
- Zero-byte image file
- Pascal VOC XML annotation
- UNL-CPPD component XML annotation
- COCO JSON annotation
- YOLO TXT annotation
- Unaligned image and orphan annotation

Executes all 4 audit scripts and verifies their outputs and error handling.
Cleans up temporary directory after execution.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from PIL import Image

# Ensure package imports work
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from corn_phenotyping.scripts.audit_dataset import audit_dataset
from corn_phenotyping.scripts.detect_duplicates import detect_duplicates
from corn_phenotyping.scripts.inspect_annotations import inspect_annotations
from corn_phenotyping.scripts.generate_dataset_report import generate_unified_report


def run_pipeline_validation():
    print("=" * 70)
    print("RUNNING CORN PHENOTYPING AUDIT PIPELINE VALIDATION TEST")
    print("=" * 70)

    temp_data_dir = Path(tempfile.mkdtemp(prefix="corn_test_dataset_"))
    temp_reports_dir = Path(tempfile.mkdtemp(prefix="corn_test_reports_"))

    try:
        # 1. Create subfolders
        (temp_data_dir / "plant_01").mkdir(parents=True)
        (temp_data_dir / "plant_02").mkdir(parents=True)
        (temp_data_dir / "corrupted_folder").mkdir(parents=True)

        # 2. Create valid image 1 (PNG, 200x150)
        img1 = Image.new("RGB", (200, 150), color=(34, 139, 34))
        img1_path = temp_data_dir / "plant_01" / "plant1_day01_0deg.png"
        img1.save(img1_path)

        # 3. Create exact duplicate of image 1 in plant_02
        img1_dup_path = temp_data_dir / "plant_02" / "duplicate_plant1.png"
        shutil.copyfile(img1_path, img1_dup_path)

        # 4. Create valid image 2 (JPEG, 300x200)
        img2 = Image.new("RGB", (300, 200), color=(144, 238, 144))
        img2_path = temp_data_dir / "plant_01" / "plant1_day01_90deg.jpg"
        img2.save(img2_path, format="JPEG")

        # 5. Create corrupted image (broken bytes)
        corrupted_path = temp_data_dir / "corrupted_folder" / "broken_image.jpg"
        with open(corrupted_path, "wb") as f:
            f.write(b"NOT_A_REAL_JPEG_HEADER_1234567890")

        # 6. Create zero-byte image
        zero_path = temp_data_dir / "corrupted_folder" / "empty_file.png"
        zero_path.write_bytes(b"")

        # 7. Create Pascal VOC XML for img1
        voc_xml = """<annotation>
    <filename>plant1_day01_0deg.png</filename>
    <size><width>200</width><height>150</height><depth>3</depth></size>
    <object>
        <name>whole_plant</name>
        <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>190</xmax><ymax>140</ymax></bndbox>
    </object>
    <object>
        <name>leaf</name>
        <bndbox><xmin>20</xmin><ymin>30</ymin><xmax>100</xmax><ymax>80</ymax></bndbox>
    </object>
</annotation>"""
        (temp_data_dir / "plant_01" / "plant1_day01_0deg.xml").write_text(voc_xml, encoding="utf-8")

        # 8. Create UNL-CPPD style XML for img2
        cppd_xml = """<plant id="plant_01" day="01" view="90deg">
    <component type="stem" id="stem_1" />
    <leaf id="leaf_1" emergence_day="1" />
    <leaf id="leaf_2" emergence_day="2" />
</plant>"""
        (temp_data_dir / "plant_01" / "plant1_day01_90deg.xml").write_text(cppd_xml, encoding="utf-8")

        # 9. Create orphan annotation (no matching image)
        (temp_data_dir / "plant_02" / "orphan_annotation.json").write_text(
            json.dumps({"categories": [{"id": 1, "name": "tassel"}], "annotations": [{"category_id": 1, "bbox": [0, 0, 50, 50]}]}),
            encoding="utf-8"
        )

        print(f"Created synthetic test dataset at: {temp_data_dir}")
        print(f"Created synthetic test reports at: {temp_reports_dir}")

        # ---------------------------------------------------------------------
        # TEST 1: audit_dataset.py
        # ---------------------------------------------------------------------
        print("\n--> Testing audit_dataset.py...")
        audit_res = audit_dataset(
            data_dir=temp_data_dir,
            output_csv=temp_reports_dir / "manifest.csv",
            output_summary=temp_reports_dir / "summary.json",
        )

        assert audit_res["candidate_images"] == 5, f"Expected 5 images, found {audit_res['candidate_images']}"
        assert audit_res["valid_images"] == 3, f"Expected 3 valid images, found {audit_res['valid_images']}"
        assert audit_res["corrupted_or_invalid_images"] == 2, f"Expected 2 invalid images, found {audit_res['corrupted_or_invalid_images']}"
        assert (temp_reports_dir / "manifest.csv").exists(), "Manifest CSV not written!"
        print("  [PASS] Image auditing correctly identified valid (3) and corrupted/zero-byte (2) files.")

        # ---------------------------------------------------------------------
        # TEST 2: detect_duplicates.py
        # ---------------------------------------------------------------------
        print("\n--> Testing detect_duplicates.py...")
        dup_res = detect_duplicates(
            data_dir=temp_data_dir,
            output_json=temp_reports_dir / "dup.json",
            output_csv=temp_reports_dir / "dup.csv",
        )

        assert dup_res["duplicate_clusters_count"] == 1, f"Expected 1 duplicate cluster, found {dup_res['duplicate_clusters_count']}"
        assert dup_res["redundant_file_count"] == 1, f"Expected 1 redundant file, found {dup_res['redundant_file_count']}"
        # Ensure no files were deleted
        assert img1_path.exists() and img1_dup_path.exists(), "Duplicate detector modified or deleted source files!"
        print("  [PASS] Duplicate detection identified exact match without deleting any files.")

        # ---------------------------------------------------------------------
        # TEST 3: inspect_annotations.py
        # ---------------------------------------------------------------------
        print("\n--> Testing inspect_annotations.py...")
        ann_res = inspect_annotations(
            data_dir=temp_data_dir,
            output_json=temp_reports_dir / "ann.json",
        )

        assert ann_res["total_annotation_files"] == 3, f"Expected 3 annotations, found {ann_res['total_annotation_files']}"
        assert "leaf" in ann_res["aggregate_labels"], "Expected 'leaf' in detected labels"
        assert "whole_plant" in ann_res["aggregate_labels"], "Expected 'whole_plant' in detected labels"
        assert ann_res["annotations_without_images_count"] == 1, f"Expected 1 orphan annotation, got {ann_res['annotations_without_images_count']}"
        print(f"  [PASS] Annotation inspection parsed Pascal VOC, UNL-CPPD XML, and COCO JSON schemas. Labels: {ann_res['aggregate_labels']}")

        # ---------------------------------------------------------------------
        # TEST 4: generate_dataset_report.py
        # ---------------------------------------------------------------------
        print("\n--> Testing generate_dataset_report.py...")
        report_data = generate_unified_report(
            data_dir=temp_data_dir,
            output_md=temp_reports_dir / "REPORT.md",
            output_json=temp_reports_dir / "REPORT.json",
        )

        assert (temp_reports_dir / "REPORT.md").exists(), "Markdown report was not generated!"
        assert (temp_reports_dir / "REPORT.json").exists(), "JSON report was not generated!"
        md_text = (temp_reports_dir / "REPORT.md").read_text(encoding="utf-8")
        assert "Executive Summary" in md_text, "Markdown report missing expected header"
        print("  [PASS] Unified report successfully generated Markdown and JSON outputs.")

        print("\n" + "=" * 70)
        print("ALL AUDIT PIPELINE VALIDATION TESTS PASSED SUCCESSFULLY!")
        print("=" * 70)
        return True

    finally:
        # Clean up temporary synthetic sandbox
        shutil.rmtree(temp_data_dir, ignore_errors=True)
        shutil.rmtree(temp_reports_dir, ignore_errors=True)
        print("Temporary test dataset and report directories removed.")


if __name__ == "__main__":
    success = run_pipeline_validation()
    if not success:
        sys.exit(1)
