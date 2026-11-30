"""End-to-End Integration & Regression Tests for Corn Phenotyping Model 3."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend.main import app, _RATE_LIMIT_BUCKET
from app.backend.model_manager import model_manager
from router.query_router import route_multimodal_query


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_CORN_IMG_DIR = PROJECT_ROOT / "tests" / "fixtures" / "corn_model3_unified_v1" / "test" / "images"
BANANA_DISEASE_IMG = (
    PROJECT_ROOT
    / "tests"
    / "fixtures"
    / "model2_banana"
    / "anthracnose"
    / "imgi_381_1_anthracnose1.jpg"
)


@pytest.fixture
def client():
    _RATE_LIMIT_BUCKET.clear()
    return TestClient(app)


def _find_test_img(stem: str) -> Path:
    matches = list(TEST_CORN_IMG_DIR.glob(f"{stem}.*"))
    assert matches, f"Missing test image for stem {stem}"
    return matches[0]


def test_router_separates_model1_model2_model3_and_composite():
    r1 = route_multimodal_query(text="What crop is this?", image_path="a.jpg")
    assert r1.needs_model1 is True
    assert r1.needs_model2 is False
    assert r1.needs_model3 is False

    r2 = route_multimodal_query(text="What disease is this?", image_path="a.jpg")
    assert r2.needs_model1 is True
    assert r2.needs_model2 is True
    assert r2.needs_model3 is False

    for q in (
        "How many corn ears are visible?",
        "Count the visible corn leaves.",
        "Identify the stems and tassels.",
        "Show the damaged regions.",
        "Identify the filled and empty seed regions.",
        "Analyze this corn image.",
        "What plant parts can you identify?",
    ):
        r3 = route_multimodal_query(text=q, image_path="corn.jpg")
        assert r3.needs_model3 is True, f"Expected needs_model3=True for {q!r}"
        assert r3.needs_model1 is False, f"Expected needs_model1=False for pure Model 3 query {q!r}"
        assert r3.needs_model2 is False, f"Expected needs_model2=False for pure Model 3 query {q!r}"

    r_vid = route_multimodal_query(text="Analyze this video and count the visible ears.", video_path="corn.mp4")
    assert r_vid.needs_model3 is True
    assert r_vid.needs_model1 is False

    r_multi = route_multimodal_query(
        text="What disease does this corn have and identify the plant parts?",
        image_path="corn.jpg",
    )
    assert r_multi.needs_model1 is True
    assert r_multi.needs_model2 is True
    assert r_multi.needs_model3 is True


def test_health_endpoint_reports_model3_epoch20_checkpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    m3 = data["models"]["model3"]
    assert "run_v1_retrain_20261125" in m3["checkpoint"]
    assert m3["checkpoint"].endswith("corn_model3_unified_best.pt")
    assert m3["available"] is True


def test_chat_model3_image_ear_count_and_cleanup(client):
    img_path = _find_test_img("test_00016")
    resp = client.post(
        "/api/chat",
        data={"text": "How many corn ears are visible?"},
        files={"file": (img_path.name, img_path.read_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "Model 3 (Corn Phenotyping)" in body["router"]["selected_models"]
    m3 = body["model3"]
    assert m3["status"] in ("success", "partial_warning")
    assert m3["ear_count"] >= 1
    assert m3["plant_detection_status"] == "disabled_no_annotations"
    assert m3["per_ear_seed_fill_status"] == "per_ear_fill_not_assessable"
    assert m3["annotated_preview_url"].startswith("data:image/jpeg;base64,")
    assert str(m3["ear_count"]) in body["message"]
    if model_manager.is_sequential_swapping_enabled:
        assert model_manager.is_model3_loaded is False


def test_chat_model3_seed_regions_damage_and_unsupported_bud(client):
    img_path = _find_test_img("test_00003")
    resp = client.post(
        "/api/chat",
        data={"text": "Identify the filled and empty seed regions and show the damaged regions."},
        files={"file": (img_path.name, img_path.read_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    m3 = body["model3"]
    assert m3["status"] in ("success", "partial_warning")
    assert "filled_region" in m3["seed_regions"]
    assert "empty_region" in m3["seed_regions"]
    assert m3["pathology"]["damaged_region"]["reliability"] == "domain_limited"
    assert m3["seed_regions"]["underdeveloped_region"]["reliability"] == "experimental_unreliable"
    assert "per_ear_fill_not_assessable" in body["message"] or "cob-surface" in body["message"].lower()

    _RATE_LIMIT_BUCKET.clear()
    part_path = _find_test_img("test_00046")
    resp2 = client.post(
        "/api/chat",
        data={"text": "What plant parts can you identify? Are any buds present?"},
        files={"file": (part_path.name, part_path.read_bytes(), "image/jpeg")},
    )
    assert resp2.status_code == 200
    b2 = resp2.json()
    assert b2["model3"]["plant_parts"]["leaf"]["count_type"] == "estimated_connected_components"
    assert b2["model3"]["plant_parts"]["leaf"]["count_confidence"] is None
    assert "bud" in b2["message"].lower()
    assert "not an established supported class" in b2["message"].lower()


def test_chat_model3_rejects_non_corn_and_non_plant_suitably(client):
    # 1. Non-corn crop image (Banana) with corn phenotyping question
    resp = client.post(
        "/api/chat",
        data={"text": "How many corn ears are visible?"},
        files={"file": (BANANA_DISEASE_IMG.name, BANANA_DISEASE_IMG.read_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model3"]["status"] == "not_suitable_for_corn_phenotyping"
    assert body["model3"]["ear_count"] == 0
    assert "Banana" in body["message"] or "not suitable" in body["message"].lower()

    # 2. Non-plant flat gray wall image
    _RATE_LIMIT_BUCKET.clear()
    wall = Image.new("RGB", (256, 256), color=(140, 140, 140))
    buf = io.BytesIO()
    wall.save(buf, format="JPEG")
    resp2 = client.post(
        "/api/chat",
        data={"text": "Count the visible corn leaves."},
        files={"file": ("wall.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert resp2.status_code == 200
    b2 = resp2.json()
    assert b2["model3"]["status"] == "not_suitable_for_corn_phenotyping"
    assert b2["model3"]["ear_count"] == 0


def test_chat_model1_and_model2_regression(client):
    resp1 = client.post(
        "/api/chat",
        data={"text": "What crop is this?"},
        files={"file": (BANANA_DISEASE_IMG.name, BANANA_DISEASE_IMG.read_bytes(), "image/jpeg")},
    )
    assert resp1.status_code == 200
    b1 = resp1.json()
    assert b1["model1"]["predicted_crop"] == "Banana"
    assert b1["model3"] is None

    _RATE_LIMIT_BUCKET.clear()
    resp2 = client.post(
        "/api/chat",
        data={"text": "What disease does this plant have?"},
        files={"file": (BANANA_DISEASE_IMG.name, BANANA_DISEASE_IMG.read_bytes(), "image/jpeg")},
    )
    assert resp2.status_code == 200
    b2 = resp2.json()
    assert b2["model2"]["has_disease"] is True
    assert "Anthracnose" in b2["model2"]["primary_disease"]
    assert b2["model3"] is None


def test_chat_and_unified_model3_video_tracking(client, tmp_path):
    img_path = _find_test_img("test_00016")
    frame_rgb = cv2.imread(str(img_path))
    assert frame_rgb is not None
    h, w = 256, 256
    frame_resized = cv2.resize(frame_rgb, (w, h))

    vid_path = tmp_path / "corn_sample.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (w, h))
    # Slight smooth pan across 20 frames so frames aren't flagged duplicate
    for i in range(20):
        shifted = np.roll(frame_resized, shift=i * 2, axis=1)
        writer.write(shifted)
    writer.release()

    vid_bytes = vid_path.read_bytes()
    resp = client.post(
        "/api/chat",
        data={"text": "Analyze this video and count the visible ears.", "sample_fps": "2.0"},
        files={"file": ("corn_sample.mp4", vid_bytes, "video/mp4")},
    )
    assert resp.status_code == 200
    body = resp.json()
    m3 = body["model3"]
    assert m3["status"] in ("success", "partial_warning")
    assert m3["unique_ear_count"] >= 1
    assert len(m3["frame_results"]) >= 2
    assert any(f.get("annotated_image_url", "").startswith("data:image/jpeg;base64,") for f in m3["frame_results"])
    assert "sampled frames" in body["message"].lower()

    _RATE_LIMIT_BUCKET.clear()
    resp_u = client.post(
        "/api/analyze/unified",
        data={"text": "Analyze this video and count the visible ears."},
        files={"file": ("corn_sample.mp4", vid_bytes, "video/mp4")},
    )
    assert resp_u.status_code == 200
    u_body = resp_u.json()
    assert u_body["fruit_count"]["status"] == "success"
    assert u_body["fruit_count"]["total_unique_count"] == m3["unique_ear_count"]
    assert u_body["tracking_summary"]["total_tracks_confirmed"] == m3["unique_ear_count"]


def test_chat_audio_stt_with_model3_image(client):
    img_path = _find_test_img("test_00023")
    with patch("app.backend.main.process_audio_file") as mock_stt:
        mock_stt.return_value = {
            "status": "success",
            "text": "How many corn ears are visible and identify the plant parts?",
            "language": "en",
            "language_probability": 0.99,
            "duration_sec": 2.0,
        }
        resp = client.post(
            "/api/chat",
            files=[
                ("file", (img_path.name, img_path.read_bytes(), "image/jpeg")),
                ("audio_file", ("voice.wav", b"RIFF0000WAVEfmt ", "audio/wav")),
            ],
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["original_transcription"] == "How many corn ears are visible and identify the plant parts?"
    assert body["model3"]["status"] in ("success", "partial_warning")
    assert body["model3"]["ear_count"] >= 1
    assert "Model 3 (Corn Phenotyping)" in body["router"]["selected_models"]
