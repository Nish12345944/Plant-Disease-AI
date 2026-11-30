"""
Trait and structural measurement engine for Model 3.
Calculates mask area, object dimensions, component counts, and structural ratios.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from corn_phenotyping.phenotyping.schemas import BoundingBox, StructureMeasurement

logger = logging.getLogger(__name__)


def extract_connected_components(
    binary_mask: np.ndarray,
    min_area_pixels: int = 50,
    class_name: str = "structure",
    confidence: float = 1.0,
) -> Tuple[int, List[BoundingBox], List[Dict[str, Any]]]:
    """
    Performs connected component analysis on a 2D binary mask.

    Args:
        binary_mask: 2D uint8 numpy array with values in {0, 1} or {0, 255}.
        min_area_pixels: Minimum pixel size to filter out noise artifacts.
        class_name: Class label for generated bounding boxes.
        confidence: Confidence score assigned to extracted components.

    Returns:
        valid_count: Number of distinct components exceeding min_area_pixels.
        boxes: List of BoundingBox objects.
        component_details: List of metadata dictionaries (centroid, area, aspect_ratio).
    """
    if binary_mask.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {binary_mask.shape}")

    # Standardize to {0, 1}
    mask_norm = (binary_mask > 0).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask_norm, connectivity=8
    )

    valid_boxes: List[BoundingBox] = []
    component_details: List[Dict[str, Any]] = []

    # Label 0 is background; iterate through foreground labels 1..num_labels-1
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area_pixels:
            continue

        x = float(stats[label_idx, cv2.CC_STAT_LEFT])
        y = float(stats[label_idx, cv2.CC_STAT_TOP])
        w = float(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = float(stats[label_idx, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[label_idx]

        bbox = BoundingBox(
            xmin=x,
            ymin=y,
            xmax=x + w,
            ymax=y + h,
            confidence=confidence,
            class_name=class_name,
        )
        valid_boxes.append(bbox)
        component_details.append({
            "label_id": label_idx,
            "area_pixels": area,
            "centroid": (float(cx), float(cy)),
            "width": w,
            "height": h,
            "aspect_ratio": float(w / max(1e-5, h)),
        })

    return len(valid_boxes), valid_boxes, component_details


def measure_structure_mask(
    binary_mask: np.ndarray,
    class_name: str,
    status: str = "available",
    confidence: float = 1.0,
    min_area_pixels: int = 50,
    notes: Optional[str] = None,
) -> StructureMeasurement:
    """
    Computes standard measurements for a single segmented structural trait.

    Args:
        binary_mask: 2D uint8 numpy array.
        class_name: Name of structural class (e.g. 'tassel', 'leaf').
        status: 'available', 'not_available', or 'insufficient_evidence'.
        confidence: Model prediction confidence.
        min_area_pixels: Component size threshold.
        notes: Contextual notes or explanations.

    Returns:
        StructureMeasurement data structure.
    """
    if status != "available":
        return StructureMeasurement(
            class_name=class_name,
            status=status,
            mask_area_pixels=0,
            total_image_pixels=binary_mask.size if binary_mask is not None else 0,
            area_ratio=0.0,
            component_count=0,
            bounding_boxes=[],
            mean_confidence=0.0,
            notes=notes or f"Capability for '{class_name}' is not ready (missing annotations/checkpoint).",
        )

    mask_norm = (binary_mask > 0).astype(np.uint8)
    area_pixels = int(np.sum(mask_norm))
    total_pixels = int(binary_mask.size)
    area_ratio = float(area_pixels / max(1, total_pixels))

    count, boxes, _ = extract_connected_components(
        mask_norm,
        min_area_pixels=min_area_pixels,
        class_name=class_name,
        confidence=confidence,
    )

    return StructureMeasurement(
        class_name=class_name,
        status="available",
        mask_area_pixels=area_pixels,
        total_image_pixels=total_pixels,
        area_ratio=area_ratio,
        component_count=count,
        bounding_boxes=boxes,
        mean_confidence=confidence,
        notes=notes,
    )


def calculate_structural_ratios(
    measurements: Dict[str, StructureMeasurement],
) -> Dict[str, Optional[float]]:
    """
    Computes key agronomic structural ratios from available organ measurements.
    Returns None for ratios whose dependent classes are not available.
    """
    ratios: Dict[str, Optional[float]] = {}

    leaf_m = measurements.get("leaf")
    damage_m = measurements.get("damaged_region")
    tassel_m = measurements.get("tassel")
    ear_m = measurements.get("ear")
    weed_m = measurements.get("weed")

    # Damage-to-foliage ratio (Critical for severity index)
    if (
        leaf_m
        and leaf_m.status == "available"
        and damage_m
        and damage_m.status == "available"
        and leaf_m.mask_area_pixels > 0
    ):
        ratios["damage_to_foliage_ratio"] = float(damage_m.mask_area_pixels / leaf_m.mask_area_pixels)
    else:
        ratios["damage_to_foliage_ratio"] = None

    # Ear-to-tassel ratio (Indicator of reproductive sync / nicking)
    if (
        tassel_m
        and tassel_m.status == "available"
        and ear_m
        and ear_m.status == "available"
        and tassel_m.component_count > 0
    ):
        ratios["ear_to_tassel_ratio"] = float(ear_m.component_count / tassel_m.component_count)
    else:
        ratios["ear_to_tassel_ratio"] = None

    # Weed canopy pressure ratio
    if (
        leaf_m
        and leaf_m.status == "available"
        and weed_m
        and weed_m.status == "available"
        and leaf_m.mask_area_pixels > 0
    ):
        ratios["weed_to_crop_ratio"] = float(weed_m.mask_area_pixels / leaf_m.mask_area_pixels)
    else:
        ratios["weed_to_crop_ratio"] = None

    return ratios
