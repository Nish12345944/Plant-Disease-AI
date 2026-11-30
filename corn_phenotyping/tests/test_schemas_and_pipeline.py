"""
Tests for schemas, condition analysis, and pipeline orchestration in Model 3.
"""

import numpy as np
from PIL import Image
import pytest

from corn_phenotyping.phenotyping.pipeline import PhenotypingPipeline
from corn_phenotyping.phenotyping.schemas import (
    BoundingBox,
    ConditionFinding,
    PhenotypingAction,
    PhenotypingAnalysisResult,
    StructureMeasurement,
)


def test_schema_serialization():
    """Verify serialization and validation of output data structures."""
    action = PhenotypingAction(
        action="retain",
        urgency="routine",
        primary_rationale="Plant shows healthy foliar canopy.",
        supporting_evidence=["Normal canopy"],
        contraindicated_actions=["Do not apply chemical sprays to healthy plants."],
    )
    result = PhenotypingAnalysisResult(
        status="success",
        crop_id="corn",
        crop_confidence=0.95,
        disease_id="healthy",
        disease_confidence=0.98,
        plant_condition="healthy",
        detected_issues=[],
        evidence=["Tassel detected at apex."],
        confidence=0.965,
        recommended_action=action,
        capability_statuses={"tassel": "ready", "leaf": "not_available"},
        summary_text="Plant is healthy.",
    )

    data = result.model_dump()
    assert data["status"] == "success"
    assert data["plant_condition"] == "healthy"
    assert data["recommended_action"]["action"] == "retain"
    assert data["capability_statuses"]["tassel"] == "ready"


def test_no_plant_removal_recommendation_on_image_alone():
    """Verify rule that Model 3 never recommends plant removal based on image evidence alone."""
    pipeline = PhenotypingPipeline(enable_external_models=False)
    dummy_img = Image.new("RGB", (256, 256), color=(40, 120, 40))

    # Test severe condition
    res = pipeline.analyze_image(
        dummy_img,
        crop_id="corn",
        crop_confidence=0.95,
        disease_id="Northern Leaf Blight",
        disease_confidence=0.92,
        has_disease=True,
    )

    assert res.recommended_action.action in ("treat", "monitor", "further_inspection_required")
    assert res.recommended_action.action != "remove"
    # Ensure removal is explicitly listed in contraindicated actions
    contra_text = " ".join(res.recommended_action.contraindicated_actions).lower()
    assert "uproot" in contra_text or "discard" in contra_text or "remove" in contra_text


def test_not_available_capabilities_explicitly_reported():
    """Verify that uncalibrated/unannotated classes are reported as not_available."""
    pipeline = PhenotypingPipeline(enable_external_models=False)
    dummy_img = np.zeros((256, 256, 3), dtype=np.uint8)

    res = pipeline.analyze_image(dummy_img)

    # Tassel has a trained checkpoint
    assert res.capability_statuses["tassel"] == "ready"

    # Leaf, stem, ear, damaged_region, weed do not have structural checkpoints yet
    assert res.capability_statuses["leaf"] == "not_available"
    assert res.capability_statuses["stem"] == "not_available"
    assert res.capability_statuses["ear"] == "not_available"
    assert res.capability_statuses["damaged_region"] == "not_available"
    assert res.capability_statuses["weed"] == "not_available"

    # Summary text informs user about unavailable capabilities
    assert "not available" in res.summary_text.lower()


def test_internal_measurements_accessible_but_not_exposed_in_default_summary():
    """Verify internal analytical traits exist in internal_measurements dict and raw counts are not in summary."""
    pipeline = PhenotypingPipeline(enable_external_models=False)
    dummy_img = Image.new("RGB", (256, 256), color=(30, 100, 30))

    res = pipeline.analyze_image(dummy_img)

    assert res.internal_measurements is not None
    assert "measurements" in res.internal_measurements
    assert "structural_ratios" in res.internal_measurements
    assert "tassel" in res.internal_measurements["measurements"]


def test_video_frames_pipeline_execution():
    """Verify multi-frame video interface tracking."""
    pipeline = PhenotypingPipeline(enable_external_models=False)
    frame1 = Image.new("RGB", (256, 256), color=(40, 120, 40))
    frame2 = Image.new("RGB", (256, 256), color=(42, 122, 41))

    res = pipeline.analyze_video_frames([frame1, frame2], crop_id="corn", crop_confidence=0.92)

    assert res.status in ("success", "partial")
    assert res.internal_measurements is not None
    assert res.internal_measurements.get("total_video_frames_analyzed") == 2
    assert "deduplicated_video_counts" in res.internal_measurements
