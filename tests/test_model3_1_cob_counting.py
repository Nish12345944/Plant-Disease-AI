"""Comprehensive End-to-End Verification & Regression Suite for Model 3.1 Corn Cob Counting."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.backend.main import _RATE_LIMIT_BUCKET, app
from app.backend.model_manager import model_manager
from router.query_router import route_multimodal_query

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COB_DS_DIR = PROJECT_ROOT / "tests" / "fixtures" / "corn_cob_detection_v1"
TEST_ANN_PATH = COB_DS_DIR / "annotations_test.json"
TEST_IMG_DIR = COB_DS_DIR / "images" / "test"
M31_CKPT = PROJECT_ROOT / "models" / "model3_1_corn_cob_detection" / "best_model.pt"


@pytest.fixture
def client():
    _RATE_LIMIT_BUCKET.clear()
    return TestClient(app)


def _pick_test_image_by_criteria(cob_count: int | None = None, domain: str | None = None, file_name: str | None = None) -> tuple[Path, dict]:
    data = json.loads(TEST_ANN_PATH.read_text(encoding="utf-8"))
    for im in data["images"]:
        if file_name and im["file_name"] != file_name:
            continue
        if cob_count is not None and int(im["cob_count"]) != cob_count:
            continue
        if domain and im["domain"] != domain:
            continue
        return TEST_IMG_DIR / im["file_name"], im
    raise AssertionError(f"No held-out test image matched cob_count={cob_count}, domain={domain}, file_name={file_name}")


def _write_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float = 4.0) -> Path:
    h, w = frames_bgr[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    assert vw.isOpened(), f"Failed to open VideoWriter at {out_path}"
    for f in frames_bgr:
        vw.write(cv2.resize(f, (w, h)) if f.shape[:2] != (h, w) else f)
    vw.release()
    return out_path


def test_router_model3_1_natural_language_and_hindi_hinglish():
    cob_queries = [
        "How many corns are there?",
        "How many corns are visible?",
        "Count the corn.",
        "Tell me the number of corns in this picture.",
        "How many pieces of corn can you see?",
        "Count the visible corn fruits.",
        "Can you count these corns?",
        "How many corn cobs are there?",
        "Please count all visible corn.",
        "Give me the total count.",
        "How many are there?",
        "Count them.",
        "Is image mein kitne bhutte hain?",
        "Kitne makke ke bhutte dikh rahe hain?",
        "In sabhi bhutton ko count karo.",
        "Corn ki total counting batao.",
        "Is photo mein kitne corn hain?",
        "Kitne corn hain?",
    ]
    for q in cob_queries:
        r = route_multimodal_query(text=q, image_path="cobs.jpg")
        assert r.needs_model3_1 is True, f"Expected needs_model3_1=True for {q!r}"
        assert r.needs_model1 is False, f"Pure count should not force M1 for {q!r}"
        assert r.needs_model2 is False, f"Pure count should not force M2 for {q!r}"

    # Composite plant ID + cob count
    comp = route_multimodal_query(
        text="Identify the plant and count how many corns are visible.",
        image_path="cobs.jpg",
    )
    assert comp.needs_model1 is True
    assert comp.needs_model3_1 is True

    # Non-corn queries must not trigger corn cob counting
    tom = route_multimodal_query(text="What disease does this tomato plant have?", image_path="tom.jpg")
    assert tom.needs_model3_1 is False
    assert tom.needs_model1 is True and tom.needs_model2 is True


def test_health_exposes_model3_1(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    models = resp.json()["models"]
    assert "model3_1" in models
    assert models["model3_1"]["available"] is M31_CKPT.exists()


@pytest.mark.skipif(not M31_CKPT.exists(), reason="Model 3.1 checkpoint not yet trained")
def test_chat_model3_1_real_heldout_images_and_4_cobs(client):
    # 1. Exact 4 side-by-side horizontal harvested cobs on plate (held-out test)
    four_plate_path, four_plate_meta = _pick_test_image_by_criteria(file_name="test_00036.jpg")
    assert four_plate_meta["cob_count"] == 4
    r4 = client.post(
        "/api/chat",
        data={"text": "How many corns are there?"},
        files={"file": (four_plate_path.name, four_plate_path.read_bytes(), "image/jpeg")},
    )
    assert r4.status_code == 200
    b4 = r4.json()
    assert "Model 3.1 (Corn Cob Detection)" in b4["router"]["selected_models"]
    assert b4["model3_1"]["cob_count"] == 4
    assert len(b4["model3_1"]["cob_detections"]) == 4
    assert b4["model3_1"]["annotated_preview_url"].startswith("data:image/jpeg;base64,")
    assert "4" in b4["message"]

    # 2. Held-out single harvested cob
    _RATE_LIMIT_BUCKET.clear()
    one_path, _ = _pick_test_image_by_criteria(cob_count=1, domain="harvested_single")
    r1 = client.post(
        "/api/chat",
        data={"text": "Is image mein kitne bhutte hain?"},
        files={"file": (one_path.name, one_path.read_bytes(), "image/jpeg")},
    )
    assert r1.status_code == 200
    assert r1.json()["model3_1"]["cob_count"] == 1
    assert "bhutte" in r1.json()["message"].lower()

    # 3. Held-out non-corn negative produce -> 0 cobs
    _RATE_LIMIT_BUCKET.clear()
    neg_path, _ = _pick_test_image_by_criteria(cob_count=0, domain="negative_produce")
    rn = client.post(
        "/api/chat",
        data={"text": "Count the corn."},
        files={"file": (neg_path.name, neg_path.read_bytes(), "image/jpeg")},
    )
    assert rn.status_code == 200
    assert rn.json()["model3_1"]["cob_count"] == 0

    # 4. Held-out pure leaf negative -> 0 cobs
    _RATE_LIMIT_BUCKET.clear()
    leaf_path, _ = _pick_test_image_by_criteria(cob_count=0, domain="negative_leaf")
    rl = client.post(
        "/api/chat",
        data={"text": "How many are there?"},
        files={"file": (leaf_path.name, leaf_path.read_bytes(), "image/jpeg")},
    )
    assert rl.status_code == 200
    assert rl.json()["model3_1"]["cob_count"] == 0

    # 5. Blank uniform gray image -> clean input notice, 0 count
    _RATE_LIMIT_BUCKET.clear()
    blank = Image.new("RGB", (256, 256), color=(128, 128, 128))
    buf = io.BytesIO()
    blank.save(buf, format="JPEG")
    rb = client.post(
        "/api/chat",
        data={"text": "Count them."},
        files={"file": ("blank.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert rb.status_code == 200
    assert rb.json()["model3_1"]["cob_count"] == 0
    assert rb.json()["model3_1"]["status"] == "not_suitable_for_corn_cob_counting"

    # Sequential VRAM cleanup check
    if model_manager.is_sequential_swapping_enabled:
        assert model_manager.is_model3_1_loaded is False


def _assert_unique_track_ids_per_frame(video_payload: dict) -> None:
    for fr in video_payload.get("frame_results", []):
        tids = [tc["track_id"] for tc in fr.get("tracked_cobs", [])]
        assert len(tids) == len(set(tids)), f"Duplicate track_ids in frame {fr.get('frame_idx')}: {tids}"


def test_tracker_no_duplicate_ids_and_panning_reid_suppression():
    from corn_phenotyping.phenotyping.schemas import BoundingBox
    from corn_phenotyping.phenotyping.tracking import MultiFrameTracker

    # 1. Strict 1-to-1 invariant: temporarily lost track + overlapping neighbor must never share track_id
    tracker = MultiFrameTracker(
        iou_threshold=0.20,
        max_lost_frames=4,
        min_hits_to_confirm=2,
        max_centroid_distance=90.0,
        enable_occlusion_reid=True,
        frame_dims=(640, 480),
    )
    f0 = [
        BoundingBox(xmin=100, ymin=100, xmax=180, ymax=260, confidence=0.85, class_name="corn_cob"),
        BoundingBox(xmin=240, ymin=100, xmax=320, ymax=260, confidence=0.88, class_name="corn_cob"),
    ]
    tracker.update(f0, frame_idx=0)
    assert len({b.track_id for b in f0}) == 2

    # Frame 1: first cob missing -> enters lost state
    f1 = [BoundingBox(xmin=242, ymin=100, xmax=322, ymax=260, confidence=0.89, class_name="corn_cob")]
    tracker.update(f1, frame_idx=1)

    # Frame 2: two adjacent cobs appear on the left side -> both must get DISTINCT track_ids
    f2 = [
        BoundingBox(xmin=102, ymin=102, xmax=182, ymax=262, confidence=0.79, class_name="corn_cob"),
        BoundingBox(xmin=148, ymin=110, xmax=218, ymax=268, confidence=0.77, class_name="corn_cob"),
        BoundingBox(xmin=241, ymin=101, xmax=321, ymax=261, confidence=0.90, class_name="corn_cob"),
    ]
    tracker.update(f2, frame_idx=2)
    ids_f2 = [b.track_id for b in f2]
    assert len(ids_f2) == 3 and len(set(ids_f2)) == 3
    assert tracker.get_unique_counts(confirmed_only=False).get("corn_cob") == 3

    # 2. Horizontal camera panning: newly entering cob near exited screen zone must get NEW track_id
    pan_tracker = MultiFrameTracker(
        iou_threshold=0.20,
        max_lost_frames=4,
        min_hits_to_confirm=2,
        max_centroid_distance=85.0,
        enable_occlusion_reid=True,
        frame_dims=(640, 480),
    )
    for fi, x1 in enumerate([260, 215, 170, 125]):
        b = [BoundingBox(xmin=x1, ymin=120, xmax=x1 + 80, ymax=320, confidence=0.82, class_name="corn_cob")]
        pan_tracker.update(b, frame_idx=fi, global_shift=(-45.0, 0.0) if fi > 0 else (0.0, 0.0))
    # Frames 4-5: empty gap during continued camera pan
    pan_tracker.update([], frame_idx=4, global_shift=(-45.0, 0.0))
    pan_tracker.update([], frame_idx=5, global_shift=(-45.0, 0.0))
    # Frames 6-8: a brand-new cob enters into [250..330] (overlap/near old cob's earlier screen area)
    new_ids = []
    for fi, x1 in [(6, 250), (7, 205), (8, 160)]:
        b = [BoundingBox(xmin=x1, ymin=125, xmax=x1 + 80, ymax=325, confidence=0.84, class_name="corn_cob")]
        pan_tracker.update(b, frame_idx=fi, global_shift=(-45.0, 0.0))
        new_ids.append(b[0].track_id)
    assert len(set(new_ids)) == 1 and new_ids[0] != 1
    assert pan_tracker.get_unique_counts(confirmed_only=True).get("corn_cob") == 2


def test_multiscale_merging_and_two_tier_negative_safety():
    from corn_phenotyping.detection.yolox_cob import merge_multiscale_detections
    from corn_phenotyping.phenotyping.cob_counter import _filter_two_tier_cob_detections

    # 1. Merge 640 foreground + 832 background boxes: overlapping foreground deduplicates, distant background stays
    res_640 = {"boxes": [[100.0, 80.0, 260.0, 380.0]], "scores": [0.78], "labels": [0]}
    res_832 = {
        "boxes": [[104.0, 82.0, 258.0, 376.0], [490.0, 120.0, 535.0, 240.0]],
        "scores": [0.72, 0.24],
        "labels": [0, 0],
    }
    merged = merge_multiscale_detections([res_640, res_832], merge_iou=0.45)
    assert len(merged["boxes"]) == 2
    assert abs(merged["scores"][0] - 0.78) < 1e-4

    # 2. Negative-image safety: secondary candidates (0.17..0.31) without a primary (>= 0.32) must be dropped!
    b_neg, s_neg, t_neg = _filter_two_tier_cob_detections(
        boxes=[[490.0, 120.0, 535.0, 240.0], [100.0, 100.0, 145.0, 220.0]],
        scores=[0.24, 0.29],
        img_hw=(640, 640),
        primary_thresh=0.32,
        secondary_floor=0.17,
        require_primary=True,
    )
    assert len(b_neg) == 0 and len(s_neg) == 0 and len(t_neg) == 0

    # 3. With a valid primary foreground cob, plausible secondary elongated background cob IS retained
    b_pos, s_pos, t_pos = _filter_two_tier_cob_detections(
        boxes=[[100.0, 80.0, 260.0, 380.0], [490.0, 120.0, 535.0, 240.0], [20.0, 20.0, 80.0, 80.0]],
        scores=[0.78, 0.24, 0.22],
        img_hw=(640, 640),
        primary_thresh=0.32,
        secondary_floor=0.17,
        require_primary=True,
    )
    # 1:1 round blob [20,20,80,80] at 0.22 rejected by aspect check; elongated background cob 0.24 retained!
    assert len(b_pos) == 2
    assert t_pos == ["primary", "background_secondary"]


def test_blurred_background_cob_temporal_confirmation():
    from corn_phenotyping.phenotyping.schemas import BoundingBox
    from corn_phenotyping.phenotyping.tracking import MultiFrameTracker

    tracker = MultiFrameTracker(
        iou_threshold=0.20,
        max_lost_frames=4,
        min_hits_to_confirm=2,
        max_centroid_distance=80.0,
        enable_occlusion_reid=True,
        frame_dims=(640, 480),
        high_conf_thresh=0.30,
        soft_conf_floor=0.17,
    )

    # Track 1: Sharp foreground cob dips from 0.44 -> 0.21 (motion blur) -> 0.43 -> must stay ID #1
    # Track 2: Blurred background cob appears at 0.22 -> 0.24 across frames 1..2 -> must confirm cleanly!
    # With scale-aware matching (wider radius 0.18 * frame_diag), the single-frame soft noise
    # on frame 0 gets rescued by matching the nearby bg detection on frame 1, so it confirms too.
    f0 = [
        BoundingBox(xmin=100, ymin=100, xmax=180, ymax=280, confidence=0.44, class_name="corn_cob"),
        BoundingBox(xmin=450, ymin=140, xmax=490, ymax=230, confidence=0.21, class_name="corn_cob"),
    ]
    tracker.update(f0, frame_idx=0)
    fg_id = f0[0].track_id
    noise_id = f0[1].track_id

    f1 = [
        BoundingBox(xmin=103, ymin=101, xmax=183, ymax=281, confidence=0.21, class_name="corn_cob"),
        BoundingBox(xmin=520, ymin=120, xmax=560, ymax=210, confidence=0.22, class_name="corn_cob"),
    ]
    tracker.update(f1, frame_idx=1)
    assert f1[0].track_id == fg_id
    # Scale-aware matching: noise track from frame 0 re-associates with the nearby bg detection
    assert f1[1].track_id == noise_id, f"Expected bg detection to adopt noise track id {noise_id}, got {f1[1].track_id}"

    f2 = [
        BoundingBox(xmin=104, ymin=100, xmax=184, ymax=280, confidence=0.43, class_name="corn_cob"),
        BoundingBox(xmin=522, ymin=121, xmax=562, ymax=211, confidence=0.24, class_name="corn_cob"),
    ]
    tracker.update(f2, frame_idx=2)
    assert f2[0].track_id == fg_id
    assert f2[1].track_id == noise_id
    assert f2[1].track_id != fg_id

    confirmed = tracker.get_unique_counts(confirmed_only=True).get("corn_cob", 0)
    total_incl_prov = tracker.get_unique_counts(confirmed_only=False).get("corn_cob", 0)
    assert confirmed == 2
    # No separate provisional track: noise was rescued by scale-aware re-association
    assert total_incl_prov == confirmed


@pytest.mark.skipif(not M31_CKPT.exists(), reason="Model 3.1 checkpoint not yet trained")
def test_sahi_tiled_landscape_distant_cobs_and_negative_safety():
    from app.backend.services import get_model3_1
    from corn_phenotyping.phenotyping.cob_counter import (
        _filter_two_tier_cob_detections,
        _generate_sahi_tiles,
    )

    # 1. Verify 25%-overlapping tile generation on wide landscape & high-res square images
    wide_tiles = _generate_sahi_tiles(1440, 720, overlap=0.25)
    assert 2 <= len(wide_tiles) <= 3
    assert all((x2 - x1) == 720 and (y2 - y1) == 720 for x1, y1, x2, y2 in wide_tiles)
    sq_tiles = _generate_sahi_tiles(1200, 1200, overlap=0.25)
    assert len(sq_tiles) == 4

    # 2. Verify relaxed distant-cob thresholds (w >= 8 px, h >= 14 px, 0.14..0.32) with primary gate
    b_ok, s_ok, t_ok = _filter_two_tier_cob_detections(
        boxes=[[80.0, 90.0, 220.0, 420.0], [980.0, 210.0, 990.0, 240.0]],
        scores=[0.68, 0.15],
        img_hw=(720, 1440),
        primary_thresh=0.32,
        secondary_floor=0.14,
        require_primary=True,
    )
    assert len(b_ok) == 2 and t_ok == ["primary", "background_secondary"]

    # Without primary cob (>= 0.32), distant 0.15 candidate is strictly rejected
    b_zero, _, _ = _filter_two_tier_cob_detections(
        boxes=[[980.0, 210.0, 990.0, 240.0]],
        scores=[0.15],
        img_hw=(720, 1440),
        primary_thresh=0.32,
        secondary_floor=0.14,
        require_primary=True,
    )
    assert len(b_zero) == 0

    # 3. Wide 16:9 composite with foreground cob + small distant cobs further down row
    fg_path, _ = _pick_test_image_by_criteria(file_name="test_00043.jpg")
    fg_bgr = cv2.imdecode(np.fromfile(str(fg_path), np.uint8), cv2.IMREAD_COLOR)
    cob_crop = fg_bgr[70:360, 180:645]
    wide_canvas = np.full((720, 1440, 3), 232, dtype=np.uint8)
    wide_canvas[140:500, 70:650] = cv2.resize(cob_crop, (580, 360))
    # Distant smaller row cobs placed down the right half (each <= 2% image area)
    small_1 = cv2.resize(cob_crop, (110, 68))
    small_2 = cv2.resize(cob_crop, (88, 54))
    wide_canvas[250:318, 920:1030] = small_1
    wide_canvas[390:444, 1210:1298] = small_2

    m31 = get_model3_1()
    r_ss = m31.analyze_image(wide_canvas, return_annotated=False, multi_scale=False, include_background_cobs=False)
    r_sahi = m31.analyze_image(wide_canvas, return_annotated=False, multi_scale=True, include_background_cobs=True)
    assert r_sahi["cob_count"] >= r_ss["cob_count"]
    assert r_sahi["cob_count"] >= 2
    assert r_sahi.get("peak_inference_vram_mb", 0.0) < 700.0

    # 4. Negative safety on wide 0_neg image: no primary cob -> skips tiles -> returns 0
    neg_path, _ = _pick_test_image_by_criteria(cob_count=0, domain="negative_produce")
    neg_bgr = cv2.resize(cv2.imdecode(np.fromfile(str(neg_path), np.uint8), cv2.IMREAD_COLOR), (1280, 720))
    r_neg = m31.analyze_image(neg_bgr, return_annotated=False, multi_scale=True, include_background_cobs=True)
    assert r_neg["cob_count"] == 0


@pytest.mark.skipif(not M31_CKPT.exists(), reason="Model 3.1 checkpoint not yet trained")
def test_video_model3_1_persistent_tracking_scenarios(client, tmp_path):
    four_path, _ = _pick_test_image_by_criteria(file_name="test_00036.jpg")
    orig_bgr = cv2.imdecode(np.fromfile(str(four_path), np.uint8), cv2.IMREAD_COLOR)
    oh, ow = orig_bgr.shape[:2]
    scale = 720.0 / max(oh, ow)
    vh = (int(round(oh * scale)) // 2) * 2
    vw = (int(round(ow * scale)) // 2) * 2
    four_bgr = cv2.resize(orig_bgr, (vw, vh), interpolation=cv2.INTER_AREA)

    # Scenario A: Stationary 4-cob video across 10 frames -> must track 4, NOT 40!
    clip_stationary = _write_mp4([four_bgr.copy() for _ in range(10)], tmp_path / "stationary_4.mp4", fps=4.0)
    _RATE_LIMIT_BUCKET.clear()
    rs = client.post(
        "/api/chat",
        data={"text": "Count unique corns in this video."},
        files={"file": ("stationary_4.mp4", clip_stationary.read_bytes(), "video/mp4")},
    )
    assert rs.status_code == 200
    vs = rs.json()["model3_1"]
    _assert_unique_track_ids_per_frame(vs)
    assert vs["unique_cob_count"] == 4
    assert "provisional_cob_count" in vs
    assert vs.get("peak_inference_vram_mb", 0.0) < 700.0
    assert vs["frames_processed"] >= 3
    if vs.get("annotated_video_url"):
        vid_dl = client.get(vs["annotated_video_url"])
        assert vid_dl.status_code == 200

    # Scenario B: Temporary occlusion recovery across mid-frames
    occ_frames = []
    for i in range(12):
        f = four_bgr.copy()
        if i in (4, 5):
            # Cover bottom-most cob temporarily with dark occluder
            cv2.rectangle(f, (10, int(0.60 * vh)), (vw - 10, int(0.95 * vh)), (20, 20, 20), -1)
        occ_frames.append(f)
    clip_occ = _write_mp4(occ_frames, tmp_path / "occlusion_4.mp4", fps=4.0)
    _RATE_LIMIT_BUCKET.clear()
    ro = client.post(
        "/api/chat",
        data={"text": "Analyze this video and detect all corn cobs.", "sample_fps": "4.0"},
        files={"file": ("occlusion_4.mp4", clip_occ.read_bytes(), "video/mp4")},
    )
    assert ro.status_code == 200
    vo = ro.json()["model3_1"]
    _assert_unique_track_ids_per_frame(vo)
    # Should recover tracks instead of doubling unique count from 4 to 6-8
    assert 3 <= vo["unique_cob_count"] <= 5

    # Scenario C: Non-corn negative video -> 0 unique cobs
    neg_path, _ = _pick_test_image_by_criteria(cob_count=0, domain="negative_produce")
    neg_bgr = cv2.resize(cv2.imdecode(np.fromfile(str(neg_path), np.uint8), cv2.IMREAD_COLOR), (480, 480))
    clip_neg = _write_mp4([neg_bgr.copy() for _ in range(8)], tmp_path / "non_corn.mp4", fps=4.0)
    _RATE_LIMIT_BUCKET.clear()
    rnv = client.post(
        "/api/chat",
        data={"text": "Count unique corns in this video."},
        files={"file": ("non_corn.mp4", clip_neg.read_bytes(), "video/mp4")},
    )
    assert rnv.status_code == 200
    assert rnv.json()["model3_1"]["unique_cob_count"] == 0

    # Scenario D: Slow camera panning across 4 cobs on a wider canvas -> bounded unique count
    pan_pad = 120
    canvas = np.full((vh, vw + pan_pad * 2, 3), 240, dtype=np.uint8)
    canvas[:, pan_pad:pan_pad + vw] = four_bgr
    pan_frames = []
    for step in range(10):
        x0 = pan_pad // 2 + int(step * 12)  # smooth 12px horizontal pan across 108px span
        crop = canvas[:, x0:x0 + vw].copy()
        pan_frames.append(crop)
    clip_pan = _write_mp4(pan_frames, tmp_path / "panning_4.mp4", fps=4.0)
    _RATE_LIMIT_BUCKET.clear()
    rp = client.post(
        "/api/chat",
        data={"text": "How many corn cobs appear across this panning video?", "sample_fps": "4.0"},
        files={"file": ("panning_4.mp4", clip_pan.read_bytes(), "video/mp4")},
    )
    assert rp.status_code == 200
    vp = rp.json()["model3_1"]
    _assert_unique_track_ids_per_frame(vp)
    assert 3 <= vp["unique_cob_count"] <= 6

    # Scenario E: Cob entry/exit test (top region visible first, then all 4 cobs visible)
    entry_frames = []
    half_bgr = four_bgr.copy()
    cv2.rectangle(half_bgr, (0, int(0.55 * vh)), (vw, vh), (240, 240, 240), -1)
    for i in range(10):
        entry_frames.append(half_bgr.copy() if i < 4 else four_bgr.copy())
    clip_entry = _write_mp4(entry_frames, tmp_path / "entry_2_to_4.mp4", fps=4.0)
    _RATE_LIMIT_BUCKET.clear()
    re_resp = client.post(
        "/api/chat",
        data={"text": "Track and count unique corn cobs entering the scene.", "sample_fps": "4.0"},
        files={"file": ("entry_2_to_4.mp4", clip_entry.read_bytes(), "video/mp4")},
    )
    assert re_resp.status_code == 200
    ve = re_resp.json()["model3_1"]
    _assert_unique_track_ids_per_frame(ve)
    assert 3 <= ve["unique_cob_count"] <= 5


@pytest.mark.skipif(not M31_CKPT.exists(), reason="Model 3.1 checkpoint not yet trained")
def test_unified_endpoint_model3_1_cob_counting(client):
    four_path, _ = _pick_test_image_by_criteria(file_name="test_00036.jpg")
    _RATE_LIMIT_BUCKET.clear()
    resp = client.post(
        "/api/analyze/unified",
        data={"text": "How many corns are there?"},
        files={"file": (four_path.name, four_path.read_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["requested_capabilities"]["corn_cob_counting"] is True
    assert body["model3_1"]["cob_count"] == 4
    assert body["fruit_count"]["total_unique_count"] == 4


def test_router_model3_1_tomato_and_mixed_counting():
    tomato_queries = [
        "How many tomatoes are in this image?",
        "Count the tomatoes in this video.",
        "Is video mein kitne tamatar hain?",
        "Count tamatar in this photo.",
    ]
    for q in tomato_queries:
        r = route_multimodal_query(text=q, image_path="tom.jpg")
        assert r.needs_model3_1 is True, f"Expected needs_model3_1=True for {q!r}"
        assert r.context.get("model3_1_target_class") == "tomato", f"Expected tomato target for {q!r}"
        assert r.needs_model1 is False

    mixed = route_multimodal_query(
        text="Count both corn cobs and tomatoes in this picture.",
        image_path="mixed.jpg",
    )
    assert mixed.needs_model3_1 is True
    assert mixed.context.get("model3_1_target_class") is None

    apple_queries = [
        "How many apples are in this image?",
        "Count the apples in this video.",
        "Is video mein kitne seb hain?",
        "Seb gino.",
    ]
    for q in apple_queries:
        r = route_multimodal_query(text=q, image_path="apples.jpg")
        assert r.needs_model3_1 is True, f"Expected needs_model3_1=True for {q!r}"
        assert r.context.get("model3_1_target_class") == "apple", f"Expected apple target for {q!r}"
        assert r.needs_model1 is False

    mixed_at = route_multimodal_query(
        text="Count apples and tomatoes in this photo.",
        image_path="mixed_at.jpg",
    )
    assert mixed_at.needs_model3_1 is True
    assert mixed_at.context.get("model3_1_target_class") is None

    apple_leaf_disease = route_multimodal_query(
        text="What disease does this apple tree leaf have?",
        image_path="apple_leaf.jpg",
    )
    assert apple_leaf_disease.needs_model3_1 is False
    assert apple_leaf_disease.needs_model1 is True and apple_leaf_disease.needs_model2 is True

    # Regression guard for Phase 1 unified fruit counting test on "tomato plant"
    plant_fruit = route_multimodal_query(
        text="Count the visible fruits on this tomato plant.",
        image_path="tomato_plant.jpg",
    )
    assert plant_fruit.needs_fruit_counting is True
    assert plant_fruit.visible_cards.get("fruit_count") is True
    assert plant_fruit.needs_model3_1 is False


def test_predictor_autodetects_three_class_checkpoint_and_tracker_isolates_classes(tmp_path):
    import torch

    from corn_phenotyping.detection.yolox_cob import DEFAULT_MULTI_CROP_CLASSES, YOLOXCobDetector
    from corn_phenotyping.phenotyping.cob_counter import CornCobDetectorPredictor
    from corn_phenotyping.phenotyping.schemas import BoundingBox
    from corn_phenotyping.phenotyping.tracking import MultiFrameTracker
    from knowledge.cob_count_responder import build_cob_count_response_text

    # 1. Synthetic 3-class checkpoint round-trip
    model_3c = YOLOXCobDetector(num_classes=3)
    ckpt_path = tmp_path / "m31_three_class.pt"
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps({"input_size": 640, "conf_thresh": 0.35, "nms_iou": 0.45, "class_names": list(DEFAULT_MULTI_CROP_CLASSES)}),
        encoding="utf-8",
    )
    torch.save(
        {"model_state": model_3c.state_dict(), "img_size": 640, "class_names": list(DEFAULT_MULTI_CROP_CLASSES)},
        ckpt_path,
    )
    pred = CornCobDetectorPredictor(ckpt_path, config_path=cfg_path, device="cpu")
    assert pred.is_ready is True
    assert pred.num_classes == 3
    assert pred.class_names == ("corn_cob", "tomato", "apple")

    # 2. Cross-class tracker isolation across corn_cob, tomato, and apple at identical coordinates
    tracker = MultiFrameTracker(iou_threshold=0.35, min_hits_to_confirm=2, max_lost_frames=5, frame_dims=(640, 480))
    b_corn_1 = BoundingBox(xmin=100, ymin=100, xmax=220, ymax=280, confidence=0.85, class_name="corn_cob", class_id=0)
    b_corn_2 = BoundingBox(xmin=102, ymin=101, xmax=222, ymax=281, confidence=0.86, class_name="corn_cob", class_id=0)
    b_tom_1 = BoundingBox(xmin=100, ymin=100, xmax=220, ymax=280, confidence=0.82, class_name="tomato", class_id=1)
    b_tom_2 = BoundingBox(xmin=104, ymin=102, xmax=224, ymax=282, confidence=0.84, class_name="tomato", class_id=1)
    b_app_1 = BoundingBox(xmin=100, ymin=100, xmax=220, ymax=280, confidence=0.88, class_name="apple", class_id=2)
    b_app_2 = BoundingBox(xmin=101, ymin=103, xmax=221, ymax=283, confidence=0.89, class_name="apple", class_id=2)

    tracker.update([b_corn_1], frame_idx=0)
    tracker.update([b_corn_2], frame_idx=1)
    tracker.update([b_tom_1], frame_idx=2)
    tracker.update([b_tom_2], frame_idx=3)
    tracker.update([b_app_1], frame_idx=4)
    tracker.update([b_app_2], frame_idx=5)

    assert b_corn_1.track_id == b_corn_2.track_id
    assert b_tom_1.track_id == b_tom_2.track_id
    assert b_app_1.track_id == b_app_2.track_id
    assert len({b_corn_1.track_id, b_tom_1.track_id, b_app_1.track_id}) == 3
    counts = tracker.get_unique_counts(confirmed_only=True)
    assert counts == {"corn_cob": 1, "tomato": 1, "apple": 1}

    # 3. Responder formatting for tomato-only, apple-only, mixed (apples + tomatoes), and 3-class video payloads
    tom_msg = build_cob_count_response_text(
        query="Kitne tamatar hain?",
        cob_result={"status": "success", "cob_count": 3, "target_class": "tomato", "counts_by_class": {"corn_cob": 0, "tomato": 3, "apple": 0}},
        is_video=False,
    )
    assert "3 tomatoes" in tom_msg
    app_msg = build_cob_count_response_text(
        query="Kitne seb hain?",
        cob_result={"status": "success", "unique_cob_count": 11, "target_class": "apple", "unique_counts_by_class": {"corn_cob": 0, "tomato": 0, "apple": 11}, "frames_processed": 16},
        is_video=True,
    )
    assert "11 apples" in app_msg
    mixed_at_msg = build_cob_count_response_text(
        query="Count apples and tomatoes.",
        cob_result={"status": "success", "cob_count": 13, "counts_by_class": {"corn_cob": 0, "tomato": 8, "apple": 5}},
        is_video=False,
    )
    assert "8 tomatoes" in mixed_at_msg
    assert "5 apples" in mixed_at_msg
    assert "13 total" in mixed_at_msg
    mixed_all_msg = build_cob_count_response_text(
        query="Count all corn cobs, tomatoes, and apples.",
        cob_result={"status": "success", "unique_cob_count": 9, "unique_counts_by_class": {"corn_cob": 2, "tomato": 3, "apple": 4}, "frames_processed": 12},
        is_video=True,
    )
    assert "9 total" in mixed_all_msg
    assert "2 corn cobs" in mixed_all_msg
    assert "3 tomatoes" in mixed_all_msg
    assert "4 apples" in mixed_all_msg


@pytest.mark.skipif(
    not (PROJECT_ROOT / "corn_phenotyping" / "datasets" / "processed" / "corn_tomato_apple_detection_v1" / "images" / "test").exists(),
    reason="Multi-crop test split images not present on disk",
)
def test_chat_endpoint_three_class_corn_tomato_apple_and_mixed(client, tmp_path):
    test_dir = PROJECT_ROOT / "corn_phenotyping" / "datasets" / "processed" / "corn_tomato_apple_detection_v1" / "images" / "test"
    corn_path, _ = _pick_test_image_by_criteria(file_name="test_00036.jpg")
    tom_path = test_dir / "test_tomato_00019.jpg"
    app_path = test_dir / "test_apple_00045.jpg"
    assert tom_path.exists() and app_path.exists()

    # 1. Corn-only query
    _RATE_LIMIT_BUCKET.clear()
    rc = client.post(
        "/api/chat",
        data={"text": "How many corn cobs are in this image?"},
        files={"file": (corn_path.name, corn_path.read_bytes(), "image/jpeg")},
    )
    assert rc.status_code == 200
    m_c = rc.json()["model3_1"]
    assert m_c["target_class"] == "corn_cob"
    assert m_c["cob_count"] == 4
    assert m_c["corn_cob_count"] == 4

    # 2. Tomato-only query
    _RATE_LIMIT_BUCKET.clear()
    rt = client.post(
        "/api/chat",
        data={"text": "Count the tomatoes in this image"},
        files={"file": (tom_path.name, tom_path.read_bytes(), "image/jpeg")},
    )
    assert rt.status_code == 200
    m_t = rt.json()["model3_1"]
    assert m_t["target_class"] == "tomato"
    assert m_t["tomato_count"] > 0
    assert m_t["corn_cob_count"] == 0
    assert "tomato" in rt.json()["message"].lower()

    # 3. Apple-only query
    _RATE_LIMIT_BUCKET.clear()
    ra = client.post(
        "/api/chat",
        data={"text": "How many apples are there?"},
        files={"file": (app_path.name, app_path.read_bytes(), "image/jpeg")},
    )
    assert ra.status_code == 200
    m_a = ra.json()["model3_1"]
    assert m_a["target_class"] == "apple"
    assert m_a["apple_count"] > 0
    assert m_a["corn_cob_count"] == 0
    assert "apple" in ra.json()["message"].lower()

    # 4. Mixed 3-class stitched collage query
    imgs = [
        cv2.resize(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), (480, 480))
        for p in (corn_path, tom_path, app_path)
    ]
    collage = np.concatenate(imgs, axis=1)
    collage_path = tmp_path / "mixed_corn_tomato_apple.jpg"
    cv2.imwrite(str(collage_path), collage, [cv2.IMWRITE_JPEG_QUALITY, 95])

    _RATE_LIMIT_BUCKET.clear()
    rm = client.post(
        "/api/chat",
        data={"text": "Count all corn cobs, tomatoes, and apples"},
        files={"file": (collage_path.name, collage_path.read_bytes(), "image/jpeg")},
    )
    assert rm.status_code == 200
    m_m = rm.json()["model3_1"]
    assert m_m["target_class"] is None
    assert m_m["corn_cob_count"] >= 1
    assert m_m["tomato_count"] >= 1
    assert m_m["apple_count"] >= 1


def test_potted_container_outlier_filter_and_tomato_cluster_merge():
    from corn_phenotyping.detection.yolox_cob import merge_multiscale_detections
    from corn_phenotyping.phenotyping.cob_counter import (
        _draw_cob_boxes,
        _filter_two_tier_detections_multiclass,
    )

    cls_names = ("corn_cob", "tomato", "apple")
    img_hw = (800, 640)

    # 1. Potted tomato plant scenario:
    # Compact real tomatoes (approx 60x60 = 3,600 px^2, conf 0.42..0.94)
    # + terracotta pot false positive at 0.29 (below 0.40 floor & huge)
    # + low-conf giant container outlier at 0.62 (> 3.5 * median_area)
    # + low-conf elongated stake/stem false positive at 0.60 (aspect = 3.0 > 2.2)
    # + weak tomato noise 0.38 (< 0.40) & weak apple noise 0.32 (< 0.35)
    boxes = [
        [180.0, 140.0, 240.0, 200.0],  # real tomato #1 (3600 px^2, 0.94)
        [260.0, 150.0, 318.0, 208.0],  # real tomato #2 (3364 px^2, 0.88)
        [210.0, 220.0, 270.0, 280.0],  # leaf-occluded real tomato #3 (3600 px^2, 0.42 >= 0.40)
        [150.0, 500.0, 450.0, 760.0],  # terracotta pot at 0.29 (below 0.40 floor & huge)
        [160.0, 490.0, 440.0, 740.0],  # giant pot outlier at 0.62 (< 0.65 & 70000 > 3.5 * 3600)
        [300.0, 120.0, 330.0, 210.0],  # elongated stem/stake at 0.60 (< 0.65 & aspect 3.0 > 2.2)
        [100.0, 100.0, 155.0, 155.0],  # weak tomato noise 0.38 (< 0.40)
        [400.0, 100.0, 455.0, 155.0],  # weak apple noise 0.22 (< 0.25)
        [500.0, 100.0, 560.0, 160.0],  # valid apple 0.28 (>= 0.25)
    ]
    scores = [0.94, 0.88, 0.42, 0.29, 0.62, 0.60, 0.38, 0.22, 0.28]
    labels = [1, 1, 1, 1, 1, 1, 1, 2, 2]

    fb, fs, fl, ft = _filter_two_tier_detections_multiclass(
        boxes=boxes,
        scores=scores,
        labels=labels,
        class_names=cls_names,
        img_hw=img_hw,
        primary_thresh=0.32,
        secondary_floor=0.14,
        require_primary=True,
    )
    kept_tomatoes = [i for i, l in enumerate(fl) if l == 1]
    kept_apples = [i for i, l in enumerate(fl) if l == 2]
    assert len(kept_tomatoes) == 3
    assert len(kept_apples) == 1
    assert all(t == "primary" for t in ft)

    # 1b. Depth-perspective vine close-up: large high-conf (>= 0.65) foreground tomatoes alongside
    # tiny background tomatoes (1/6th+ smaller) must ALL be kept; only >35% frame giant boxes drop.
    persp_boxes = [
        [20.0, 40.0, 50.0, 70.0],     # tiny background tomato #1 (30x30 = 900 px^2, conf 0.68)
        [70.0, 50.0, 102.0, 82.0],    # tiny background tomato #2 (32x32 = 1024 px^2, conf 0.72)
        [150.0, 200.0, 290.0, 340.0], # large foreground tomato #3 (140x140 = 19,600 px^2, ~20x median, conf 0.85)
        [320.0, 210.0, 465.0, 355.0], # large foreground tomato #4 (145x145 = 21,025 px^2, ~21x median, conf 0.92)
        [50.0, 380.0, 550.0, 780.0],  # giant >35% frame box (200,000 / 512,000 = 39% > 35%, conf 0.75) -> rejected
    ]
    persp_scores = [0.68, 0.72, 0.85, 0.92, 0.75]
    persp_labels = [1, 1, 1, 1, 1]
    fp_boxes, _, fp_labels, _ = _filter_two_tier_detections_multiclass(
        boxes=persp_boxes,
        scores=persp_scores,
        labels=persp_labels,
        class_names=cls_names,
        img_hw=img_hw,
        primary_thresh=0.32,
        secondary_floor=0.14,
        require_primary=True,
    )
    assert len(fp_boxes) == 4 and all(l == 1 for l in fp_labels)

    # 2. Single-object (< 2 high-conf) frame-area > 22% container guard
    fb_pot, _, _, _ = _filter_two_tier_detections_multiclass(
        boxes=[[100.0, 350.0, 480.0, 720.0]],  # 380x370 = 140,600 / 512,000 = 27.5% > 22%
        scores=[0.62],
        labels=[1],
        class_names=cls_names,
        img_hw=img_hw,
        primary_thresh=0.32,
        secondary_floor=0.14,
        require_primary=True,
    )
    assert len(fb_pot) == 0

    # 3. Tightly clustered tomatoes across native + SAHI tile scales:
    # - Overlapping multi-scale duplicate (IoU >= 0.38) merges cleanly
    # - Tile-edge partial crop (ioa_min >= 0.65, conf_small <= conf_large) is suppressed
    # - Distinct adjacent tomato in cluster (IoU ~ 0.10, ioa_min < 0.30) is preserved
    scale_native = {
        "boxes": [
            [100.0, 100.0, 170.0, 170.0],  # tomato A (0.93)
            [160.0, 105.0, 230.0, 175.0],  # tomato B adjacent in cluster (0.91, IoU with A ~ 0.08)
        ],
        "scores": [0.93, 0.91],
        "labels": [1, 1],
    }
    scale_sahi = {
        "boxes": [
            [102.0, 102.0, 168.0, 168.0],  # duplicate of A across scales (IoU ~ 0.89)
            [122.0, 102.0, 170.0, 168.0],  # partial tile crop inside A (ioa_min=1.0, conf 0.64 <= 0.93)
            [175.0, 118.0, 226.0, 172.0],  # partial tile crop inside B (ioa_min=1.0, conf 0.60 <= 0.91)
        ],
        "scores": [0.85, 0.64, 0.60],
        "labels": [1, 1, 1],
    }
    merged = merge_multiscale_detections([scale_native, scale_sahi], merge_iou=0.45, class_names=cls_names)
    assert len(merged["boxes"]) == 2
    assert abs(merged["scores"][0] - 0.93) < 1e-4
    assert abs(merged["scores"][1] - 0.91) < 1e-4

    # 4. Annotated preview rendering with concise labels (#1 93%) & top-left banner
    canvas = np.full((480, 640, 3), 240, dtype=np.uint8)
    vis = _draw_cob_boxes(
        canvas,
        [
            {"cob_id": 1, "class_name": "tomato", "confidence": 0.93, "bbox_xyxy": [100, 100, 170, 170]},
            {"cob_id": 2, "class_name": "tomato", "confidence": 0.91, "bbox_xyxy": [160, 105, 230, 175]},
        ],
        banner_text="Tomatoes: 2",
    )
    assert vis.shape == (480, 640, 3)


def test_bokeh_flower_sharpness_and_pink_hue_filter():
    from corn_phenotyping.phenotyping.cob_counter import _filter_two_tier_detections_multiclass

    cls_names = ("corn_cob", "tomato", "apple")
    h, w = 480, 640
    # Dark green leaf-like backdrop
    bgr = np.full((h, w, 3), (35, 90, 30), dtype=np.uint8)

    # 2 sharp red foreground tomatoes (high-contrast crisp edges + highlight)
    cv2.circle(bgr, (140, 180), 42, (20, 35, 220), -1)
    cv2.circle(bgr, (128, 168), 8, (235, 240, 255), -1)
    cv2.circle(bgr, (260, 190), 40, (18, 30, 210), -1)
    cv2.circle(bgr, (248, 178), 7, (235, 240, 255), -1)
    # 1 sharp smaller mid-ground red tomato
    cv2.circle(bgr, (380, 150), 22, (20, 40, 215), -1)
    cv2.circle(bgr, (374, 144), 4, (235, 240, 255), -1)

    # Slightly soft mid-ground vine tomato at 86% confidence (true red/orange hue, soft edges)
    cv2.circle(bgr, (450, 260), 30, (20, 45, 220), -1)
    cv2.circle(bgr, (444, 254), 5, (235, 240, 255), -1)
    bgr[230:290, 420:480] = cv2.GaussianBlur(bgr[230:290, 420:480], (3, 3), 1.0)

    # Out-of-focus Gaussian-blurred background pink flowers (HSV H~156-158 -> inside 148..171)
    bokeh_layer = bgr.copy()
    cv2.circle(bokeh_layer, (520, 120), 26, (180, 75, 215), -1)  # blurred pink flower (~0.76)
    cv2.circle(bokeh_layer, (530, 360), 24, (190, 80, 220), -1)  # blurred pink flower (~0.63)
    cv2.circle(bokeh_layer, (530, 320), 28, (30, 60, 180), -1)   # blurred red-orange soft blob (~0.68)
    bokeh_blurred = cv2.GaussianBlur(bokeh_layer, (31, 31), 11.0)
    bgr[75:165, 475:565] = bokeh_blurred[75:165, 475:565]
    bgr[275:365, 485:575] = bokeh_blurred[275:365, 485:575]
    bgr[320:408, 490:562] = bokeh_blurred[320:408, 490:562]

    boxes = [
        [98.0, 138.0, 182.0, 222.0],   # sharp fg #1 (0.91) -> keep
        [220.0, 150.0, 300.0, 230.0],  # sharp fg #2 (0.89) -> keep
        [358.0, 128.0, 402.0, 172.0],  # sharp mid-ground #3 (0.78) -> keep
        [420.0, 230.0, 480.0, 290.0],  # slightly soft vine tomato (0.86) -> keep
        [494.0, 94.0, 546.0, 146.0],   # blurred pink bokeh flower (0.76) -> reject
        [490.0, 320.0, 542.0, 372.0],  # blurred pink bokeh flower (0.63) -> reject
        [502.0, 292.0, 558.0, 348.0],  # blurred soft red-orange blob (0.68) -> reject
    ]
    scores = [0.91, 0.89, 0.78, 0.86, 0.76, 0.63, 0.68]
    labels = [1, 1, 1, 1, 1, 1, 1]

    fb, fs, fl, _ = _filter_two_tier_detections_multiclass(
        boxes=boxes,
        scores=scores,
        labels=labels,
        class_names=cls_names,
        img_hw=(h, w),
        primary_thresh=0.32,
        secondary_floor=0.14,
        require_primary=True,
        img_bgr=bgr,
    )
    # 4 tomatoes kept: 3 sharp + the 86% slightly soft mid-ground vine tomato
    assert len(fb) == 4, f"Expected 4 kept tomatoes, got {len(fb)}: {fs}"
    kept = [round(s, 2) for s in fs]
    assert kept == [0.91, 0.89, 0.78, 0.86], kept
    assert 0.86 in kept, f"86% soft tomato was rejected: {kept}"
    # Blurred pink background flowers (63%-82%) stay filtered out
    assert 0.76 not in kept
    assert 0.63 not in kept
    assert 0.68 not in kept


def test_apple_orchard_low_conf_and_soft_midground_retention():
    from corn_phenotyping.phenotyping.cob_counter import _filter_two_tier_detections_multiclass

    cls_names = ("corn_cob", "tomato", "apple")
    h, w = 480, 640
    bgr = np.full((h, w, 3), (32, 85, 28), dtype=np.uint8)

    # 2 sharp foreground apples
    cv2.circle(bgr, (140, 180), 40, (25, 35, 200), -1)
    cv2.circle(bgr, (128, 168), 7, (230, 240, 250), -1)
    cv2.circle(bgr, (260, 185), 38, (25, 160, 70), -1)
    cv2.circle(bgr, (248, 173), 6, (230, 240, 250), -1)

    # Soft mid-ground orchard apple (lightly blurred: sharpness ~ 0.15..0.25 * ref_sharpness >= 0.08)
    soft_layer = bgr.copy()
    cv2.circle(soft_layer, (400, 170), 26, (30, 45, 215), -1)
    cv2.circle(soft_layer, (392, 162), 5, (215, 225, 235), -1)
    soft_blur = cv2.GaussianBlur(soft_layer, (3, 3), 0.8)
    bgr[135:205, 365:435] = soft_blur[135:205, 365:435]

    # Extreme featureless blur blob (sharpness < 0.08 * ref_sharpness)
    ext_layer = bgr.copy()
    cv2.circle(ext_layer, (530, 320), 26, (30, 50, 180), -1)
    ext_blur = cv2.GaussianBlur(ext_layer, (45, 45), 18.0)
    bgr[280:360, 490:570] = ext_blur[280:360, 490:570]

    boxes = [
        [100.0, 140.0, 180.0, 220.0],  # sharp fg apple #1 (0.90)
        [222.0, 147.0, 298.0, 223.0],  # sharp fg apple #2 (0.88)
        [374.0, 144.0, 426.0, 196.0],  # softer mid-ground orchard apple (0.28 >= 0.25) -> KEEP
        [374.0, 144.0, 426.0, 196.0],  # same mid-ground apple at 0.34 -> KEEP
        [504.0, 294.0, 556.0, 346.0],  # extreme featureless blur (0.29 < 0.70) -> REJECT
        [50.0, 50.0, 530.0, 440.0],    # giant >35% frame box at 0.75 -> REJECT
    ]
    scores = [0.90, 0.88, 0.28, 0.34, 0.29, 0.75]
    labels = [2, 2, 2, 2, 2, 2]

    fb, fs, fl, _ = _filter_two_tier_detections_multiclass(
        boxes=boxes,
        scores=scores,
        labels=labels,
        class_names=cls_names,
        img_hw=(h, w),
        primary_thresh=0.32,
        secondary_floor=0.14,
        require_primary=True,
        img_bgr=bgr,
    )
    assert len(fb) == 4
    assert [round(s, 2) for s in fs] == [0.90, 0.88, 0.28, 0.34]


def test_apple_hue_verified_low_confidence_recovery_tier():
    """Golden Delicious / yellow-green apples in [0.16, 0.25) are recovered via hue verification."""
    from corn_phenotyping.phenotyping.cob_counter import _filter_two_tier_detections_multiclass

    cls_names = ("corn_cob", "tomato", "apple")
    h, w = 480, 640
    bgr = np.full((h, w, 3), (32, 85, 28), dtype=np.uint8)

    # 2 primary foreground apples (>= 0.25 floor) to establish median_area reference
    cv2.circle(bgr, (140, 180), 40, (25, 35, 200), -1)      # red apple
    cv2.circle(bgr, (128, 168), 7, (230, 240, 250), -1)     # highlight
    cv2.circle(bgr, (260, 185), 38, (25, 160, 70), -1)      # green apple
    cv2.circle(bgr, (248, 173), 6, (230, 240, 250), -1)     # highlight

    # Recovery-tier candidates drawn onto the image for HSV skin inspection
    cv2.circle(bgr, (405, 165), 25, (0, 200, 220), -1)      # golden apple (H~27, S=255)
    cv2.circle(bgr, (398, 158), 6, (230, 240, 250), -1)     # highlight
    cv2.circle(bgr, (465, 165), 25, (0, 160, 0), -1)        # green apple (H~60, S=255)
    cv2.circle(bgr, (458, 158), 5, (230, 240, 250), -1)     # highlight
    cv2.circle(bgr, (525, 165), 25, (0, 0, 200), -1)        # red apple (H=0, S=255)
    cv2.circle(bgr, (518, 158), 5, (230, 240, 250), -1)     # highlight
    cv2.rectangle(bgr, (380, 240), (430, 290), (200, 200, 160), -1)  # pale beige brick (low S)
    cv2.rectangle(bgr, (440, 240), (520, 260), (0, 200, 220), -1)   # elongated yellow (aspect ~4.0)
    cv2.circle(bgr, (505, 245), 5, (0, 200, 220), -1)       # tiny yellow speck (area too small)

    boxes = [
        [100.0, 140.0, 180.0, 220.0],   # primary red apple (0.90)  -> KEEP
        [222.0, 147.0, 298.0, 223.0],   # primary green apple (0.88) -> KEEP
        [380.0, 140.0, 430.0, 190.0],   # golden apple (0.22) -> KEEP via hue recovery
        [440.0, 140.0, 490.0, 190.0],   # green apple (0.20) -> KEEP via hue recovery
        [500.0, 140.0, 550.0, 190.0],   # red apple (0.19) -> KEEP via hue recovery
        [380.0, 240.0, 430.0, 290.0],   # beige brick (0.22) -> REJECT (low saturation)
        [440.0, 240.0, 520.0, 260.0],   # elongated yellow (0.21) -> REJECT (aspect ratio)
        [500.0, 240.0, 510.0, 250.0],   # tiny yellow speck (0.22) -> REJECT (area too small)
    ]
    scores = [0.90, 0.88, 0.22, 0.20, 0.19, 0.22, 0.21, 0.22]
    labels = [2, 2, 2, 2, 2, 2, 2, 2]

    fb, fs, fl, _ = _filter_two_tier_detections_multiclass(
        boxes=boxes,
        scores=scores,
        labels=labels,
        class_names=cls_names,
        img_hw=(h, w),
        primary_thresh=0.32,
        secondary_floor=0.14,
        require_primary=True,
        img_bgr=bgr,
    )
    kept = [round(s, 2) for s in fs]
    # 2 primary apples + 3 recovered apples (golden, green, red) = 5 kept
    assert len(fb) == 5, f"Expected 5 kept apples, got {len(fb)}: {kept}"
    assert kept == [0.90, 0.88, 0.22, 0.20, 0.19], kept
    # Elongated yellow object (0.21) rejected by aspect ratio; 0.21 not in kept
    assert 0.21 not in kept
    # Only one 0.22 kept (golden apple); beige brick and tiny speck (both 0.22) rejected
    assert kept.count(0.22) == 1

