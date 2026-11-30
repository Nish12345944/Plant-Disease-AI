"""
Phase 1 Comprehensive Test Suite: Unified Multimodal Plant Analysis System
Validates:
1. Intent & Capability Routing (Single and Combined requests)
2. Unified Schema Contracts (Pydantic serialization & defaults)
3. Advanced Multi-Frame Tracking & Deduplication (Persistent IDs, occlusion recovery)
4. Unified Endpoint Contract (POST /api/analyze/unified)
5. Existing API Backward Compatibility
"""

import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend.main import app
from corn_phenotyping.phenotyping.schemas import (
    BoundingBox,
    FruitCountResult,
    FruitDetection,
    KernelFillAssessment,
    TrackingSummary,
    UnifiedMultimodalAnalysisResult,
)
from corn_phenotyping.phenotyping.tracking import MultiFrameTracker
from router.query_router import route_multimodal_query
from router.taxonomy import Intent


@pytest.fixture
def client():
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Router Tests: Single and Combined Instructions
# ---------------------------------------------------------------------------

def test_routing_fruit_counting_request():
    """Verify fruit counting instruction activates needs_fruit_counting."""
    res = route_multimodal_query(text="Count the visible fruits on this tomato plant.")
    assert res.needs_fruit_counting is True
    assert res.needs_kernel_fill is False
    assert res.visible_cards.get("fruit_count") is True


def test_routing_kernel_fill_request():
    """Verify corn kernel-fill query activates needs_kernel_fill."""
    res = route_multimodal_query(text="Assess the kernel fill and ear development of this corn cob.")
    assert res.needs_kernel_fill is True
    assert res.needs_fruit_counting is False
    assert res.visible_cards.get("kernel_fill") is True


def test_routing_combined_plant_disease_fruit_request():
    """
    Test the key composite query:
    'Identify this plant, check whether it has a disease, and count the visible fruits.'
    Must activate Model 1, Model 2, and Fruit Counting simultaneously!
    """
    query = "Identify this plant, check whether it has a disease, and count the visible fruits."
    res = route_multimodal_query(text=query, image_path="test_media.jpg")
    assert res.needs_model1 is True
    assert res.needs_model2 is True
    assert res.needs_fruit_counting is True
    assert res.needs_kernel_fill is False
    assert res.visible_cards.get("crop") is True
    assert res.visible_cards.get("disease") is True
    assert res.visible_cards.get("fruit_count") is True


# ---------------------------------------------------------------------------
# 2. Unified Schema Validation
# ---------------------------------------------------------------------------

def test_unified_multimodal_schema_serialization():
    """Verify UnifiedMultimodalAnalysisResult validates and serializes cleanly."""
    res = UnifiedMultimodalAnalysisResult(
        media_type="video",
        instruction_text="Identify crop and count fruits",
        requested_capabilities={"crop_identification": True, "fruit_counting": True},
        crop_identification={"crop": "tomato", "confidence": 0.94},
        disease_identification={"disease": "healthy", "is_healthy": True},
        fruit_count=FruitCountResult(
            status="foundation_ready",
            total_unique_count=12,
            visible_fruits=[FruitDetection(bbox=[10, 10, 50, 50], confidence=0.88)],
            is_video=True,
            total_frames_analyzed=15,
        ),
        tracking_summary=TrackingSummary(
            total_tracks_confirmed=12,
            total_frames_processed=15,
            re_identified_after_occlusion=2,
            historical_track_ids=list(range(1, 13)),
        ),
        kernel_fill=KernelFillAssessment(status="not_requested"),
        recommendations=["Monitor crop condition periodically."],
        latency_ms={"total_pipeline_ms": 120.5},
    )

    data = res.model_dump()
    assert data["media_type"] == "video"
    assert data["fruit_count"]["total_unique_count"] == 12
    assert data["tracking_summary"]["re_identified_after_occlusion"] == 2
    assert data["kernel_fill"]["status"] == "not_requested"
    assert len(data["fruit_count"]["visible_fruits"]) == 1


# ---------------------------------------------------------------------------
# 3. Tracking Foundation: Persistent IDs & Occlusion Recovery
# ---------------------------------------------------------------------------

def test_tracker_preserves_unique_ids_and_handles_temporary_occlusion():
    """
    Multi-frame simulation:
    - Fruit A and Fruit B detected in frame 0.
    - Fruit A temporarily occluded in frame 1 (covered by leaf).
    - Fruit A re-emerges in frame 2.
    - Result: Exactly 2 unique tracks confirmed, Fruit A re-identified with original ID.
    """
    tracker = MultiFrameTracker(min_hits_to_confirm=1, max_lost_frames=4, enable_occlusion_reid=True)

    # Frame 0: Both fruits visible
    box_a0 = BoundingBox(xmin=20, ymin=20, xmax=60, ymax=60, class_name="fruit", confidence=0.9)
    box_b0 = BoundingBox(xmin=150, ymin=150, xmax=200, ymax=200, class_name="fruit", confidence=0.88)
    t0 = tracker.update([box_a0, box_b0], frame_idx=0)
    assert len(t0) == 2
    id_a = t0[0].track_id
    id_b = t0[1].track_id

    # Frame 1: Fruit A occluded, Fruit B visible
    box_b1 = BoundingBox(xmin=152, ymin=151, xmax=201, ymax=202, class_name="fruit", confidence=0.91)
    t1 = tracker.update([box_b1], frame_idx=1)
    # Fruit B is visible (lost_frames == 0), Fruit A is staged as temporarily lost (lost_frames == 1)
    visible_f1 = [t for t in t1 if t.lost_frames == 0]
    assert len(visible_f1) == 1
    assert visible_f1[0].track_id == id_b

    # Frame 2: Fruit A re-emerges at (22, 21, 62, 61)
    box_a2 = BoundingBox(xmin=22, ymin=21, xmax=62, ymax=61, class_name="fruit", confidence=0.93)
    t2 = tracker.update([box_a2, box_b1], frame_idx=2)
    assert len(t2) == 2

    # Verify Fruit A retained its original ID (id_a)
    matched_a = [t for t in t2 if t.bbox[0] < 100]
    assert len(matched_a) == 1
    assert matched_a[0].track_id == id_a
    assert tracker.re_identifications == 1

    # Total confirmed count must be 2, NOT 3
    counts = tracker.get_unique_counts(confirmed_only=True)
    assert counts.get("fruit") == 2


# ---------------------------------------------------------------------------
# 4. Unified Backend Endpoint Contract Test
# ---------------------------------------------------------------------------

def test_unified_endpoint_image_combined_request(client):
    """
    Send an image with a combined text instruction to POST /api/analyze/unified.
    Verifies that the endpoint returns the UnifiedMultimodalAnalysisResult structure.
    """
    # Create small valid test JPEG in memory
    img = Image.new("RGB", (64, 64), color=(73, 109, 137))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    instruction = "Identify this plant, check whether it has a disease, and count the visible fruits."
    response = client.post(
        "/api/analyze/unified",
        files={"file": ("leaf.jpg", buf, "image/jpeg")},
        data={"text": instruction},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["media_type"] == "image"
    assert data["instruction_text"] == instruction
    assert data["requested_capabilities"]["crop_identification"] is True
    assert data["requested_capabilities"]["disease_identification"] is True
    assert data["requested_capabilities"]["fruit_counting"] is True
    assert "fruit_count" in data
    assert data["fruit_count"]["status"] in ("foundation_ready", "success")
    assert "latency_ms" in data


def test_unified_endpoint_unsupported_media_error(client):
    """Verify endpoint rejects non-media files cleanly with HTTP 400."""
    fake_txt = io.BytesIO(b"Hello text file")
    response = client.post(
        "/api/analyze/unified",
        files={"file": ("document.txt", fake_txt, "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported visual media format" in response.json()["detail"]


# ---------------------------------------------------------------------------
# 5. Existing API Backward Compatibility
# ---------------------------------------------------------------------------

def test_existing_health_and_query_route_endpoints(client):
    """Confirm existing routes continue functioning without regression."""
    # 1. Healthcheck
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"

    # 2. Query Route API
    route_resp = client.post("/api/query/route", json={"query": "What disease does this plant have?"})
    assert route_resp.status_code == 200
    route_data = route_resp.json()
    assert "intent" in route_data
    assert "routing_metadata" in route_data
    assert route_data["needs_model2"] is True
