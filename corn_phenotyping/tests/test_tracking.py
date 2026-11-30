"""
Tests for multi-frame object tracking in Model 3 (Plant Phenotyping).
Verifies that spatial IoU matching prevents duplicate counting across video frames.
"""

import pytest

from corn_phenotyping.phenotyping.schemas import BoundingBox
from corn_phenotyping.phenotyping.tracking import MultiFrameTracker, compute_iou


def test_compute_iou():
    """Verify IoU calculation on known boxes."""
    # Identical boxes
    box_a = [10.0, 10.0, 50.0, 50.0]
    assert pytest.approx(compute_iou(box_a, box_a), 0.001) == 1.0

    # Non-overlapping boxes
    box_b = [60.0, 60.0, 90.0, 90.0]
    assert compute_iou(box_a, box_b) == 0.0

    # Half overlap: box_a area 40x40=1600. box_c [30, 10, 70, 50] area 40x40=1600.
    # Intersection [30, 10, 50, 50] width 20, height 40 = 800.
    # Union = 1600 + 1600 - 800 = 2400. IoU = 800 / 2400 = 0.3333
    box_c = [30.0, 10.0, 70.0, 50.0]
    assert pytest.approx(compute_iou(box_a, box_c), 0.01) == 0.3333


def test_tracking_prevents_duplicate_counts():
    """Verify identical organ across multiple frames is tracked under 1 track ID and counted once."""
    tracker = MultiFrameTracker(iou_threshold=0.30, max_lost_frames=3, min_hits_to_confirm=1)

    # Frame 0: Tassel at (20, 20, 80, 80)
    det_f0 = [BoundingBox(xmin=20, ymin=20, xmax=80, ymax=80, class_name="tassel", confidence=0.9)]
    tracks_f0 = tracker.update(det_f0, frame_idx=0)
    assert len(tracks_f0) == 1
    t0_id = tracks_f0[0].track_id

    # Frame 1: Same tassel slightly jittered at (22, 21, 81, 79)
    det_f1 = [BoundingBox(xmin=22, ymin=21, xmax=81, ymax=79, class_name="tassel", confidence=0.92)]
    tracks_f1 = tracker.update(det_f1, frame_idx=1)
    assert len(tracks_f1) == 1
    assert tracks_f1[0].track_id == t0_id  # Matched to same track
    assert tracks_f1[0].hits == 2

    # Frame 2: Same tassel at (21, 20, 80, 80)
    det_f2 = [BoundingBox(xmin=21, ymin=20, xmax=80, ymax=80, class_name="tassel", confidence=0.89)]
    tracks_f2 = tracker.update(det_f2, frame_idx=2)
    assert len(tracks_f2) == 1
    assert tracks_f2[0].track_id == t0_id
    assert tracks_f2[0].hits == 3

    # Total unique count across 3 frames must be 1, NOT 3
    counts = tracker.get_unique_counts()
    assert counts.get("tassel") == 1


def test_tracking_multiple_different_organs():
    """Verify distinct objects receive separate track IDs."""
    tracker = MultiFrameTracker(iou_threshold=0.30, max_lost_frames=3, min_hits_to_confirm=1)

    # Frame 0: Two tassels in separate regions
    det_f0 = [
        BoundingBox(xmin=10, ymin=10, xmax=50, ymax=50, class_name="tassel", confidence=0.9),
        BoundingBox(xmin=120, ymin=20, xmax=160, ymax=60, class_name="tassel", confidence=0.85),
    ]
    tracks_f0 = tracker.update(det_f0, frame_idx=0)
    assert len(tracks_f0) == 2
    id1, id2 = tracks_f0[0].track_id, tracks_f0[1].track_id
    assert id1 != id2

    # Frame 1: Both persist
    det_f1 = [
        BoundingBox(xmin=12, ymin=11, xmax=51, ymax=52, class_name="tassel", confidence=0.91),
        BoundingBox(xmin=119, ymin=22, xmax=161, ymax=61, class_name="tassel", confidence=0.87),
    ]
    tracks_f1 = tracker.update(det_f1, frame_idx=1)
    assert len(tracks_f1) == 2
    track_ids = {t.track_id for t in tracks_f1}
    assert track_ids == {id1, id2}

    counts = tracker.get_unique_counts()
    assert counts.get("tassel") == 2
