"""Unit and GPU Integration Tests for Model 3 Cob-Fill v2 & Agronomic Advisor."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.backend.main import _RATE_LIMIT_BUCKET, app
from app.backend.model_manager import model_manager
from app.backend.services import process_cob_fill_v2_image_inference
from corn_phenotyping.advisory.cob_fill_advisor import advise_cob_and_plant_condition
from router.query_router import route_multimodal_query


PROJECT_ROOT = Path(__file__).resolve().parent.parent
COB_FILL_V2_DIR = PROJECT_ROOT / "tests" / "fixtures" / "cob_fill_v2"
COB_FILL_CKPT = PROJECT_ROOT / "models" / "model3_cob_fill_v2" / "best_model.pt"
COB_DET_TEST_IMG_DIR = PROJECT_ROOT / "tests" / "fixtures" / "corn_cob_detection_v1" / "images" / "test"
COB_DET_TEST_ANN = PROJECT_ROOT / "tests" / "fixtures" / "corn_cob_detection_v1" / "annotations_test.json"


def _pick_cob_fill_test_image(min_empty_px: int = 0) -> Path:
    manifest_csv = COB_FILL_V2_DIR / "manifest.csv"
    with manifest_csv.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    for row in rows:
        if int(row["empty_px"]) >= min_empty_px:
            return COB_FILL_V2_DIR / "images" / "test" / row["image_file"]
    return COB_FILL_V2_DIR / "images" / "test" / rows[0]["image_file"]


def _pick_det_test_image(domain: str, cob_count: int) -> Path:
    ann = json.loads(COB_DET_TEST_ANN.read_text(encoding="utf-8"))
    for im in ann["images"]:
        if im["domain"] == domain and int(im["cob_count"]) == cob_count:
            return COB_DET_TEST_IMG_DIR / im["file_name"]
    raise AssertionError(f"No held-out test image found for domain={domain}, cob_count={cob_count}")


def test_cob_fill_advisor_rule_buckets():
    # Healthy well-filled cob (>= 85%)
    adv_good = advise_cob_and_plant_condition(filled_pct=92.0, empty_pct=7.0, diseased_pct=1.0)
    assert adv_good["severity"] == "healthy"
    assert "Excellent" in adv_good["condition_label"]
    assert len(adv_good["immediate_actions"]) >= 1
    assert len(adv_good["next_season_prevention"]) >= 3

    # Severe pollination failure + diseased storage warning
    adv_poor = advise_cob_and_plant_condition(
        filled_pct=34.0,
        empty_pct=52.0,
        diseased_pct=14.0,
        query="Is bhutte ka kya ilaj karein?",
    )
    assert adv_poor["severity"] in ("high", "severe")
    assert "Diseased" in adv_poor["condition_label"]
    assert any("Sort out" in a for a in adv_poor["immediate_actions"])
    assert adv_poor["hinglish_summary"] is not None

    # Non-assessable cob guard
    adv_none = advise_cob_and_plant_condition(filled_pct=0.0, empty_pct=0.0, diseased_pct=0.0, assessable=False)
    assert adv_none["assessable"] is False


def test_cob_fill_strict_intent_gating():
    # POSITIVE: Explicit fill/empty & cob/plant condition prompts WITH image/video
    positive_queries = [
        "Check % filled and empty",
        "How much of this corn is filled?",
        "Empty kernel percentage",
        "Corn cob fill",
        "What's wrong with this plant?",
        "What to do with this half filled corn plant?",
        "Why is this cob half empty?",
        "Solution for this corn cob",
        "Bhutta kitna bhara hai?",
        "Is bhutte ka kya ilaj karein?",
    ]
    for q in positive_queries:
        r = route_multimodal_query(text=q, image_path="cob.jpg")
        assert r.needs_cob_fill_advisor is True, f"Expected needs_cob_fill_advisor=True for {q!r}"
        assert r.visible_cards.get("cob_fill_analysis") is True, f"Expected card visible for {q!r}"

    # Text-only (NO media) MUST NEVER activate cob fill segmentation
    for q in ("Check % filled and empty", "What's wrong with this plant?"):
        r_nomedia = route_multimodal_query(text=q)
        assert r_nomedia.needs_cob_fill_advisor is False, f"Text-only should not trigger cob_fill: {q!r}"

    # NEGATIVE: Pure counting, pure crop ID, and foliar/non-corn queries MUST NOT activate cob_fill_advisor
    negative_queries = [
        "How many corns are there?",
        "Count the corn.",
        "Identify this crop",
        "What plant is this?",
        "What disease is on this tomato leaf?",
        "Why are tomato leaves turning yellow?",
        "Leaf spot treatment for corn leaf",
        "Count the visible fruits on this tomato plant.",
    ]
    for q in negative_queries:
        r_neg = route_multimodal_query(text=q, image_path="sample.jpg")
        assert r_neg.needs_cob_fill_advisor is False, f"Expected needs_cob_fill_advisor=False for {q!r}"
        assert not r_neg.visible_cards.get("cob_fill_analysis", False), f"Unexpected cob_fill card for {q!r}"


def test_chat_endpoint_cob_fill_v2_positive_and_negative_gating():
    assert COB_FILL_CKPT.exists(), f"Missing trained checkpoint at {COB_FILL_CKPT}"
    _RATE_LIMIT_BUCKET.clear()
    client = TestClient(app)

    # 1. Health endpoint reports model3_cob_fill available
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["models"]["model3_cob_fill"]["available"] is True

    cob_img = _pick_cob_fill_test_image(min_empty_px=500)
    cob_bytes = cob_img.read_bytes()

    # 2. Explicit fill/empty request -> activates Model 3 Cob-Fill v2 & skips unrelated M1/M2/M3.1
    resp_fill = client.post(
        "/api/chat",
        data={"text": "Check % filled and empty"},
        files={"image_file": (cob_img.name, cob_bytes, "image/jpeg")},
    )
    assert resp_fill.status_code == 200, resp_fill.text
    b_fill = resp_fill.json()
    cfa = b_fill.get("cob_fill_analysis")
    assert cfa is not None, "Expected cob_fill_analysis in response"
    assert cfa["assessable"] is True
    total_pct = float(cfa["filled_pct"]) + float(cfa["empty_pct"]) + float(cfa["diseased_pct"])
    assert 99.5 <= total_pct <= 100.5
    assert cfa["peak_inference_vram_mb"] < 1500.0
    assert cfa["advisory"]["plant_diagnosis"]
    assert len(cfa["advisory"]["immediate_actions"]) >= 1
    assert len(cfa["advisory"]["next_season_prevention"]) >= 3
    assert b_fill["router"]["visible_cards"].get("cob_fill_analysis") is True
    assert b_fill.get("model3_1") is None

    # 3. Plant/cob solution prompt on half-filled cob -> returns structured Cob-Fill v2 + Advisor
    resp_sol = client.post(
        "/api/chat",
        data={"text": "What to do with this half filled corn plant?"},
        files={"image_file": (cob_img.name, cob_bytes, "image/jpeg")},
    )
    assert resp_sol.status_code == 200, resp_sol.text
    b_sol = resp_sol.json()
    assert b_sol.get("cob_fill_analysis") is not None
    assert b_sol["cob_fill_analysis"]["assessable"] is True

    # 4. Pure counting prompt -> Model 3.1 runs, cob_fill_analysis MUST remain None
    plate4 = COB_DET_TEST_IMG_DIR / "test_00036.jpg"
    assert plate4.exists(), f"Missing 4-cob test image at {plate4}"
    resp_cnt = client.post(
        "/api/chat",
        data={"text": "How many corns are there?"},
        files={"image_file": (plate4.name, plate4.read_bytes(), "image/jpeg")},
    )
    assert resp_cnt.status_code == 200, resp_cnt.text
    b_cnt = resp_cnt.json()
    assert b_cnt.get("cob_fill_analysis") is None
    assert b_cnt["model3_1"]["cob_count"] == 4

    # 5. Pure crop ID prompt -> Model 1 runs, cob_fill_analysis MUST remain None
    leaf_img = _pick_det_test_image(domain="negative_leaf", cob_count=0)
    resp_id = client.post(
        "/api/chat",
        data={"text": "Identify this crop"},
        files={"image_file": (leaf_img.name, leaf_img.read_bytes(), "image/jpeg")},
    )
    assert resp_id.status_code == 200, resp_id.text
    assert resp_id.json().get("cob_fill_analysis") is None

    # Sequential swapping keeps cob_fill unloaded after request completion
    assert model_manager.is_model3_cob_fill_loaded is False


def test_peeled_cob_carrot_misclassification_not_suppressed():
    """Regression: peeled cob misclassified as Carrot (0.489) must not suppress cob_fill_analysis or show Carrot warning."""
    # 1. Router skips leaf Model 1/2 for explicit cob-fill + remedy query
    r_half = route_multimodal_query(
        text="What's wrong with this plant and what should I do with this half-filled corn?",
        image_path="peeled_cob.jpg",
    )
    assert r_half.needs_cob_fill_advisor is True
    assert r_half.needs_model1 is False
    assert r_half.needs_model2 is False
    assert r_half.visible_cards.get("cob_fill_analysis") is True
    assert r_half.visible_cards.get("crop") is False
    assert r_half.visible_cards.get("disease") is False

    # Contrast: explicit crop ID alongside foliar disease keeps M1+M2 enabled
    r_id = route_multimodal_query(
        text="Identify this crop and what disease is on these leaves?",
        image_path="leaf.jpg",
    )
    assert r_id.needs_model1 is True
    assert r_id.needs_model2 is True
    assert r_id.needs_cob_fill_advisor is False

    cob_img = _pick_cob_fill_test_image(min_empty_px=500)
    cob_bytes = cob_img.read_bytes()

    # 2. Direct service check: simulated Model 1 Carrot @ 0.489 NEVER suppresses cob_fill_analysis
    carrot_m1_mock = {
        "status": "valid",
        "predicted_crop": "Carrot",
        "confidence": 0.489,
        "crop_guard": {
            "proceed_to_disease_detection": True,
            "predicted_crop": "Carrot",
            "confidence": 0.489,
        },
        "model2": {
            "status": "uncertain",
            "has_disease": False,
            "primary_disease": "Inconclusive",
            "primary_disease_slug": "inconclusive",
            "confidence": 0.31,
        },
    }
    res_with_cue = process_cob_fill_v2_image_inference(
        cob_bytes,
        query="What's wrong with this plant and what should I do with this half-filled corn?",
        existing_image_result=carrot_m1_mock,
        explicit_fill_requested=True,
    )
    assert res_with_cue is not None and res_with_cue["assessable"] is True

    # Even WITHOUT corn/fill cue in text, low Model 1 confidence (<0.80) must NOT suppress
    res_low_conf = process_cob_fill_v2_image_inference(
        cob_bytes,
        query="What's wrong with this plant?",
        existing_image_result=carrot_m1_mock,
        explicit_fill_requested=False,
    )
    assert res_low_conf is not None and res_low_conf["assessable"] is True

    # Contrast: high-confidence (>=0.80) non-corn leaf WITHOUT corn/fill cue still suppresses cob_fill
    tomato_m1_high = {
        "status": "valid",
        "predicted_crop": "Tomato",
        "confidence": 0.95,
        "crop_guard": {"proceed_to_disease_detection": True, "predicted_crop": "Tomato", "confidence": 0.95},
    }
    assert process_cob_fill_v2_image_inference(
        cob_bytes,
        query="What's wrong with this plant?",
        existing_image_result=tomato_m1_high,
        explicit_fill_requested=False,
    ) is None

    # 3. End-to-end /api/chat: exact user prompt returns Cob-Fill v2 without Carrot or Inconclusive leaf cards
    _RATE_LIMIT_BUCKET.clear()
    client = TestClient(app)
    resp = client.post(
        "/api/chat",
        data={"text": "What's wrong with this plant and what should I do with this half-filled corn?"},
        files={"image_file": (cob_img.name, cob_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body.get("cob_fill_analysis") is not None
    assert body["cob_fill_analysis"]["assessable"] is True
    assert body["router"]["visible_cards"].get("cob_fill_analysis") is True
    assert body["router"]["visible_cards"].get("crop") is False
    assert body["router"]["visible_cards"].get("disease") is False
    assert "carrot" not in (body.get("message") or "").lower()

    # 4. Simulated /api/chat where Model 1 returns Carrot @ 0.489 on generic "What's wrong with this plant?"
    _RATE_LIMIT_BUCKET.clear()
    with patch("app.backend.main.process_image_inference", return_value=carrot_m1_mock):
        resp_mocked = client.post(
            "/api/chat",
            data={"text": "What's wrong with this plant?"},
            files={"image_file": (cob_img.name, cob_bytes, "image/jpeg")},
        )
    assert resp_mocked.status_code == 200, resp_mocked.text
    bm = resp_mocked.json()
    assert bm.get("cob_fill_analysis") is not None
    assert bm["cob_fill_analysis"]["assessable"] is True
    assert bm.get("model1") is None
    assert bm["router"]["visible_cards"].get("crop") is False
    assert bm["router"]["visible_cards"].get("disease") is False
    assert "carrot" not in (bm.get("message") or "").lower()
    assert "incompatible" not in (bm.get("message") or "").lower()
    assert model_manager.is_model3_cob_fill_loaded is False


def test_per_cob_removal_trigger_and_multi_cob_e2e():
    """Verify per-cob breakdown triggers roguing/plant removal when any single cob is diseased even if field average is healthy."""
    import cv2
    import tempfile
    from corn_phenotyping.advisory.cob_fill_advisor import advise_per_cob_and_field, classify_cob_health

    # 1. Advisory unit test: 4 healthy cobs (~92% filled, 1% diseased) + 1 infected Cob #5 (28% diseased)
    per_cob = []
    for cid in (1, 2, 3, 4):
        cls_h = classify_cob_health(92.0, 7.0, 1.0)
        assert cls_h["remove_plant"] is False
        per_cob.append({
            "cob_id": cid,
            "label": f"Cob #{cid}",
            "filled_pct": 92.0,
            "empty_pct": 7.0,
            "diseased_pct": 1.0,
            **cls_h,
        })
    cls_bad = classify_cob_health(48.0, 24.0, 28.0)
    assert cls_bad["remove_plant"] is True
    assert cls_bad["action_tag"] == "REMOVE PLANT"
    per_cob.append({
        "cob_id": 5,
        "label": "Cob #5",
        "filled_pct": 48.0,
        "empty_pct": 24.0,
        "diseased_pct": 28.0,
        **cls_bad,
    })

    res_bundle = advise_per_cob_and_field(
        per_cob,
        {"filled_pct": 83.2, "empty_pct": 10.4, "diseased_pct": 6.4, "assessable": True},
        query="What should I do with these cobs?",
    )
    flagged = res_bundle["flagged_cobs_for_removal"]
    assert len(flagged) == 1
    assert flagged[0]["cob_id"] == 5
    adv = res_bundle["advisory"]
    assert adv["severity"] in ("high", "severe")
    assert "Cob #5" in adv["condition_label"]
    assert any("ROGUING" in a.upper() and "Cob #5" in a for a in adv["immediate_actions"])
    assert any("REMAINING HEALTHY COBS" in a.upper() for a in adv["immediate_actions"])

    # 2. End-to-end multi-cob image (/api/chat): sequentially runs Model 3.1 -> Cob-Fill v2 per cob
    plate4 = COB_DET_TEST_IMG_DIR / "test_00036.jpg"
    _RATE_LIMIT_BUCKET.clear()
    client = TestClient(app)
    r_img = client.post(
        "/api/chat",
        data={"text": "Check % filled and empty and tell me what to do with this corn crop"},
        files={"image_file": (plate4.name, plate4.read_bytes(), "image/jpeg")},
    )
    assert r_img.status_code == 200, r_img.text
    bi = r_img.json()
    cfa_i = bi["cob_fill_analysis"]
    assert cfa_i["assessable"] is True
    assert cfa_i["cob_count"] >= 3
    assert len(cfa_i["per_cob_results"]) >= 3
    assert cfa_i["peak_inference_vram_mb"] < 1500.0
    assert model_manager.is_model3_1_loaded is False
    assert model_manager.is_model3_cob_fill_loaded is False

    # 3. End-to-end multi-cob video (/api/chat): tracks cobs then segments per track_id
    frame_bgr = cv2.imread(str(plate4))
    assert frame_bgr is not None
    h, w = frame_bgr.shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmpv:
        vid_path = Path(tmpv.name)
    try:
        vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (w, h))
        for _ in range(6):
            vw.write(frame_bgr)
        vw.release()

        _RATE_LIMIT_BUCKET.clear()
        r_vid = client.post(
            "/api/chat",
            data={"text": "Check % filled and empty in this video"},
            files={"video_file": ("multi_cob.mp4", vid_path.read_bytes(), "video/mp4")},
        )
        assert r_vid.status_code == 200, r_vid.text
        bv = r_vid.json()
        cfa_v = bv["cob_fill_analysis"]
        assert cfa_v["assessable"] is True
        assert cfa_v["is_video"] is True
        assert cfa_v["cob_count"] >= 2
        assert len(cfa_v["per_cob_results"]) >= 2
        assert cfa_v["peak_inference_vram_mb"] < 1500.0
        assert model_manager.is_model3_1_loaded is False
        assert model_manager.is_model3_cob_fill_loaded is False
    finally:
        if vid_path.exists():
            vid_path.unlink(missing_ok=True)
