"""
Tests for trait and structural measurements in Model 3 (Plant Phenotyping).
"""

import numpy as np
import pytest

from corn_phenotyping.phenotyping.measurements import (
    calculate_structural_ratios,
    extract_connected_components,
    measure_structure_mask,
)
from corn_phenotyping.phenotyping.schemas import StructureMeasurement


def test_connected_components_single_object():
    """Verify connected component correctly measures a single synthetic bounding box."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    # Draw a 20x30 rectangle at (10, 10) -> (30, 40)
    mask[10:40, 10:30] = 1

    count, boxes, details = extract_connected_components(mask, min_area_pixels=50, class_name="tassel")
    assert count == 1
    assert len(boxes) == 1
    b = boxes[0]
    assert b.xmin == 10.0
    assert b.ymin == 10.0
    assert b.xmax == 30.0
    assert b.ymax == 40.0
    assert b.area == 600.0
    assert b.class_name == "tassel"


def test_connected_components_noise_filtering():
    """Verify components below min_area_pixels are filtered out."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    # Large object (area = 200)
    mask[10:20, 10:30] = 1
    # Tiny noise speck (area = 4)
    mask[80:82, 80:82] = 1

    count, boxes, _ = extract_connected_components(mask, min_area_pixels=50, class_name="leaf")
    assert count == 1
    assert len(boxes) == 1
    assert boxes[0].area == 200.0


def test_measure_structure_mask_available():
    """Verify measurement calculation on an available mask."""
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[20:60, 20:60] = 1  # 40x40 = 1600 pixels

    meas = measure_structure_mask(mask, class_name="tassel", status="available", confidence=0.88)
    assert meas.status == "available"
    assert meas.mask_area_pixels == 1600
    assert meas.total_image_pixels == 40000
    assert pytest.approx(meas.area_ratio, 0.0001) == 1600 / 40000
    assert meas.component_count == 1
    assert meas.mean_confidence == 0.88


def test_measure_structure_mask_not_available():
    """Verify handling when capability is not ready."""
    dummy_mask = np.zeros((100, 100), dtype=np.uint8)
    meas = measure_structure_mask(dummy_mask, class_name="ear", status="not_available")
    assert meas.status == "not_available"
    assert meas.mask_area_pixels == 0
    assert meas.component_count == 0
    assert "not ready" in meas.notes.lower()


def test_calculate_structural_ratios():
    """Verify ratio calculations and graceful handling of missing capabilities."""
    leaf_m = StructureMeasurement(
        class_name="leaf", status="available", mask_area_pixels=10000, total_image_pixels=40000, component_count=5
    )
    damage_m = StructureMeasurement(
        class_name="damaged_region", status="available", mask_area_pixels=2000, total_image_pixels=40000, component_count=3
    )
    ear_m = StructureMeasurement(
        class_name="ear", status="not_available", mask_area_pixels=0, total_image_pixels=40000, component_count=0
    )

    measurements = {"leaf": leaf_m, "damaged_region": damage_m, "ear": ear_m}
    ratios = calculate_structural_ratios(measurements)

    assert pytest.approx(ratios["damage_to_foliage_ratio"], 0.001) == 0.20
    assert ratios["ear_to_tassel_ratio"] is None
    assert ratios["weed_to_crop_ratio"] is None
