"""
Advanced tracking tests for Video Fruit Counting.
Tests:
1. Cumulative historical retention when fruit pans out of frame.
2. Temporary occlusion recovery (fruit hidden behind a leaf retains track ID).
3. Fast camera movement / centroid distance fallback.
4. Distinct spatial boundaries preventing erroneous re-id of separate fruits.
5. Confirmation threshold rejecting 1-frame transient noise.
"""

import pytest

from corn_phenotyping.phenotyping.schemas import BoundingBox
from corn_phenotyping.phenotyping.tracking import MultiFrameTracker


def test_fruit_retained_after_panning_out_of_view():
    """
    A fruit observed in frames 0..4 pans completely off-screen and disappears in frames 5..20.
    Its identity must be preserved in the final unique fruit count!
    """
    tracker = MultiFrameTracker(
        iou_threshold=0.30,
        max_lost_frames=3,
        min_hits_to_confirm=2,
    )

    # Frames 0-3: Fruit 1 visible and moving leftwards
    for f_idx in range(4):
        box = BoundingBox(
            xmin=50.0 - f_idx * 10,
            ymin=40.0,
            xmax=90.0 - f_idx * 10,
            ymax=80.0,
            class_name="fruit",
            confidence=0.92,
        )
        tracks = tracker.update([box], frame_idx=f_idx)
        assert len(tracks) == 1
        assert tracks[0].track_id == 1

    # Frames 4-15: Camera panned away; frame is empty
    for f_idx in range(4, 16):
        tracks = tracker.update([], frame_idx=f_idx)
        # Active tracks should drop to 0 after max_lost_frames
        if f_idx >= 7:
            assert len(tracks) == 0

    # Final cumulative unique count must STILL be 1!
    counts = tracker.get_unique_counts(confirmed_only=True)
    assert counts.get("fruit") == 1
    summary = tracker.get_tracking_summary()
    assert summary.total_tracks_confirmed == 1
    assert 1 in summary.historical_track_ids


def test_temporary_leaf_occlusion_re_identification():
    """
    Fruit 1 is visible in frames 0..2, hidden behind a leaf in frames 3..5,
    and re-emerges in frame 6. It must retain track ID 1, NOT create track ID 2!
    """
    tracker = MultiFrameTracker(
        iou_threshold=0.30,
        max_lost_frames=5,
        min_hits_to_confirm=2,
        max_centroid_distance=60.0,
        enable_occlusion_reid=True,
    )

    # Frame 0..2: Visible fruit at (100, 100, 150, 150)
    for f in range(3):
        box = BoundingBox(xmin=100.0, ymin=100.0, xmax=150.0, ymax=150.0, class_name="fruit", confidence=0.95)
        tracker.update([box], frame_idx=f)

    # Frames 3..5: Leaf completely occludes fruit (no detections)
    for f in range(3, 6):
        tracker.update([], frame_idx=f)

    # Frame 6: Fruit re-emerges slightly shifted to (105, 102, 155, 152)
    reemerged_box = BoundingBox(xmin=105.0, ymin=102.0, xmax=155.0, ymax=152.0, class_name="fruit", confidence=0.91)
    tracks_f6 = tracker.update([reemerged_box], frame_idx=6)

    # Must re-associate to track_id 1
    assert len(tracks_f6) == 1
    assert tracks_f6[0].track_id == 1
    assert tracker.re_identifications == 1

    # Total fruit count remains 1, NOT 2
    counts = tracker.get_unique_counts(confirmed_only=True)
    assert counts.get("fruit") == 1


def test_centroid_fallback_on_fast_camera_jitter():
    """
    When fast camera panning causes IoU to drop below 0.30 between frames,
    centroid distance matching preserves the track identity.
    """
    tracker = MultiFrameTracker(
        iou_threshold=0.30,
        max_lost_frames=3,
        min_hits_to_confirm=1,
        max_centroid_distance=50.0,
    )

    # Frame 0: (10, 10, 30, 30) -> center (20, 20)
    b0 = BoundingBox(xmin=10.0, ymin=10.0, xmax=30.0, ymax=30.0, class_name="fruit", confidence=0.88)
    t0 = tracker.update([b0], frame_idx=0)
    assert t0[0].track_id == 1

    # Frame 1: Large displacement (35, 30, 55, 50) -> center (45, 40).
    # IoU is 0.0 because boxes don't overlap, but centroid distance is sqrt(25^2 + 20^2) = 32.0 <= 50.0
    b1 = BoundingBox(xmin=35.0, ymin=30.0, xmax=55.0, ymax=50.0, class_name="fruit", confidence=0.89)
    t1 = tracker.update([b1], frame_idx=1)
    assert len(t1) == 1
    assert t1[0].track_id == 1  # Centroid fallback matched!


def test_spatially_distinct_fruits_do_not_merge():
    """
    A fruit exiting at left (x=10) and a new fruit entering at right (x=400)
    must NEVER be merged into the same track.
    """
    tracker = MultiFrameTracker(
        iou_threshold=0.30,
        max_lost_frames=5,
        min_hits_to_confirm=2,
        max_centroid_distance=60.0,
    )

    # Fruit A at left
    for f in range(2):
        b = BoundingBox(xmin=10.0, ymin=50.0, xmax=40.0, ymax=80.0, class_name="fruit", confidence=0.9)
        tracker.update([b], frame_idx=f)

    # Frame 2: Fruit A moves off screen; Fruit B appears on far right (x=400)
    b_new = BoundingBox(xmin=400.0, ymin=50.0, xmax=430.0, ymax=80.0, class_name="fruit", confidence=0.9)
    tracks_f2 = tracker.update([b_new], frame_idx=2)

    # Fruit B must be assigned a new track ID (2), not ID 1!
    b_track = [t for t in tracks_f2 if t.bbox[0] >= 390.0]
    assert len(b_track) == 1
    assert b_track[0].track_id == 2


def test_confirmation_threshold_rejects_single_frame_noise():
    """
    Transient false positive appearing for only 1 frame is rejected
    when confirmed_only=True (min_hits_to_confirm=2).
    """
    tracker = MultiFrameTracker(
        min_hits_to_confirm=2,
    )

    # 1-frame spurious detection
    noise_box = BoundingBox(xmin=50.0, ymin=50.0, xmax=70.0, ymax=70.0, class_name="fruit", confidence=0.45)
    tracker.update([noise_box], frame_idx=0)

    # No detection in frame 1
    tracker.update([], frame_idx=1)

    # Confirmed count must be 0!
    confirmed_counts = tracker.get_unique_counts(confirmed_only=True)
    assert confirmed_counts.get("fruit", 0) == 0

    # Unconfirmed count reveals the 1 unconfirmed attempt
    all_counts = tracker.get_unique_counts(confirmed_only=False)
    assert all_counts.get("fruit", 0) == 1
