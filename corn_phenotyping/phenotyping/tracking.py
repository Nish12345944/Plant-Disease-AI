"""
Multi-frame Object Identity Tracking for Model 3 / Model 3.1 (Plant Phenotyping).
Maintains persistent fruit/plant-organ/corn-cob identities across video frames
using strict one-to-one bipartite assignment (IoU + motion-compensated centroid
distance) and pan-aware occlusion re-identification.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from corn_phenotyping.phenotyping.schemas import BoundingBox, TrackedEntity, TrackingSummary

logger = logging.getLogger(__name__)

_INVALID_COST = 1e6


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    """Computes Intersection over Union (IoU) between two [xmin, ymin, xmax, ymax] boxes."""
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - intersection_area
    if union_area <= 0.0:
        return 0.0

    return float(intersection_area / union_area)


def compute_centroid_distance(box_a: List[float], box_b: List[float]) -> float:
    """Computes Euclidean distance between the center points of two bounding boxes."""
    cx_a = (box_a[0] + box_a[2]) * 0.5
    cy_a = (box_a[1] + box_a[3]) * 0.5
    cx_b = (box_b[0] + box_b[2]) * 0.5
    cy_b = (box_b[1] + box_b[3]) * 0.5
    return float(math.hypot(cx_a - cx_b, cy_a - cy_b))


def _box_area(box: List[float]) -> float:
    return max(1.0, (box[2] - box[0]) * (box[3] - box[1]))


def _shift_box(box: List[float], dx: float, dy: float) -> List[float]:
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


def _solve_one_to_one(
    row_ids: List[int],
    col_ids: List[int],
    cost_matrix: np.ndarray,
    max_valid_cost: float,
) -> List[Tuple[int, int]]:
    """Solve strict one-to-one bipartite assignment using Hungarian algorithm."""
    if not row_ids or not col_ids:
        return []
    r_ind, c_ind = linear_sum_assignment(cost_matrix)
    pairs: List[Tuple[int, int]] = []
    used_rows: Set[int] = set()
    used_cols: Set[int] = set()
    for ri, ci in zip(r_ind, c_ind):
        if cost_matrix[ri, ci] <= max_valid_cost:
            tid = row_ids[ri]
            did = col_ids[ci]
            if tid not in used_rows and did not in used_cols:
                used_rows.add(tid)
                used_cols.add(did)
                pairs.append((tid, did))
    return pairs


class MultiFrameTracker:
    """
    Maintains persistent spatial tracks across sequential video frames.
    Guarantees strict one-to-one detection-to-track assignment per frame and
    guards against false occlusion re-identification during camera panning.
    """

    def __init__(
        self,
        iou_threshold: float = 0.30,
        max_lost_frames: int = 10,
        min_hits_to_confirm: int = 2,
        max_centroid_distance: float = 60.0,
        enable_occlusion_reid: bool = True,
        frame_dims: Optional[Tuple[int, int]] = None,
        high_conf_thresh: float = 0.30,
        soft_conf_floor: float = 0.17,
    ):
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.min_hits_to_confirm = min_hits_to_confirm
        self.max_centroid_distance = max_centroid_distance
        self.enable_occlusion_reid = enable_occlusion_reid
        self.frame_dims = frame_dims  # (width, height) if known
        self.high_conf_thresh = float(high_conf_thresh)
        self.soft_conf_floor = float(soft_conf_floor)

        self._next_track_id: int = 1
        self._tracks: Dict[int, TrackedEntity] = {}               # Active + short-gap tracks (disjoint from occluded)
        self._historical_confirmed: Dict[int, TrackedEntity] = {}  # Cumulative registry of confirmed unique entities
        self._occluded_tracks: Dict[int, TrackedEntity] = {}      # Disjoint pool for brief post-timeout occlusion recovery
        self._occluded_pan_shift: Dict[int, Tuple[float, float]] = {}
        self._track_meta: Dict[int, Dict[str, float]] = {}        # peak_confidence, consecutive_hits, lost_streak
        self._recent_pan_shifts: List[float] = []
        self.current_frame_idx: int = 0
        self.id_switches: int = 0
        self.re_identifications: int = 0

    def reset(self) -> None:
        """Resets tracking state for a new video sequence."""
        self._next_track_id = 1
        self._tracks.clear()
        self._historical_confirmed.clear()
        self._occluded_tracks.clear()
        self._occluded_pan_shift.clear()
        self._track_meta.clear()
        self._recent_pan_shifts.clear()
        self.current_frame_idx = 0
        self.id_switches = 0
        self.re_identifications = 0

    def _should_confirm_track(self, track_id: int, track: TrackedEntity) -> bool:
        meta = self._track_meta.get(track_id, {})
        peak_conf = float(meta.get("peak_confidence", track.confidence))
        consec_hits = int(meta.get("consecutive_hits", track.hits))

        # High-confidence foreground detections confirm using standard min_hits_to_confirm
        if peak_conf >= self.high_conf_thresh:
            return track.hits >= self.min_hits_to_confirm

        # Soft/blurred background detections (0.17-0.30) must match >= 2 consecutive frames
        required_soft_hits = max(2, self.min_hits_to_confirm)
        return peak_conf >= self.soft_conf_floor and consec_hits >= required_soft_hits

    def _is_near_exit_edge(self, box: List[float], margin_ratio: float = 0.06) -> bool:
        if self.frame_dims is None:
            return False
        fw, fh = self.frame_dims
        if fw <= 0 or fh <= 0:
            return False
        mx = fw * margin_ratio
        my = fh * margin_ratio
        return box[0] <= mx or box[2] >= (fw - mx) or box[1] <= my or box[3] >= (fh - my)

    def _detect_panning_mode(self, global_shift: Tuple[float, float]) -> bool:
        shift_mag = math.hypot(global_shift[0], global_shift[1])
        self._recent_pan_shifts.append(shift_mag)
        if len(self._recent_pan_shifts) > 4:
            self._recent_pan_shifts.pop(0)

        if self.frame_dims is not None and min(self.frame_dims) > 0:
            pan_thresh = max(12.0, 0.025 * min(self.frame_dims))
        else:
            pan_thresh = max(12.0, 0.25 * self.max_centroid_distance)

        if shift_mag >= pan_thresh:
            return True
        if len(self._recent_pan_shifts) >= 2 and (sum(self._recent_pan_shifts[-3:]) / len(self._recent_pan_shifts[-3:])) >= pan_thresh * 0.75:
            return True
        return False

    def update(
        self,
        detected_boxes: List[BoundingBox],
        frame_idx: Optional[int] = None,
        global_shift: Tuple[float, float] = (0.0, 0.0),
    ) -> List[TrackedEntity]:
        """
        Updates tracks with detections from the current frame using strict
        one-to-one assignment per stage so no two boxes share a track_id.
        """
        if frame_idx is not None:
            self.current_frame_idx = frame_idx
        else:
            self.current_frame_idx += 1

        dx, dy = float(global_shift[0]), float(global_shift[1])
        is_panning = self._detect_panning_mode((dx, dy))

        # Filter out tiny/low-confidence background noise in dense orchard frames
        # (only when frame dimensions are known)
        if self.frame_dims is not None:
            frame_area = float(self.frame_dims[0] * self.frame_dims[1])
            min_box_area = 0.0004 * frame_area
            filtered_boxes: List[BoundingBox] = []
            for det in detected_boxes:
                box_area = _box_area([det.xmin, det.ymin, det.xmax, det.ymax])
                if box_area < min_box_area and float(det.confidence) < 0.55:
                    continue
                filtered_boxes.append(det)
            detected_boxes = filtered_boxes

        # Keep _tracks and _occluded_tracks strictly disjoint at all times
        for active_id in list(self._tracks.keys()):
            if active_id in self._occluded_tracks:
                del self._occluded_tracks[active_id]
                self._occluded_pan_shift.pop(active_id, None)

        active_track_ids = sorted(self._tracks.keys())
        unmatched_detections = list(range(len(detected_boxes)))
        matched_track_ids: Set[int] = set()
        matches: List[Tuple[int, int]] = []

        # Build motion-compensated predicted boxes for active tracks
        predicted_active_boxes: Dict[int, List[float]] = {}
        for t_id in active_track_ids:
            tr = self._tracks[t_id]
            # Compensate one frame of camera translation for visible/briefly lost tracks
            predicted_active_boxes[t_id] = _shift_box(tr.bbox, dx, dy)

        # -------------------------------------------------------------------
        # Stage 1: Global 1-to-1 IoU Matching on Active Tracks
        # -------------------------------------------------------------------
        if active_track_ids and unmatched_detections:
            cost_s1 = np.full((len(active_track_ids), len(unmatched_detections)), _INVALID_COST, dtype=np.float64)
            for ri, t_id in enumerate(active_track_ids):
                track = self._tracks[t_id]
                pred_box = predicted_active_boxes[t_id]
                # Prefer currently visible tracks over lost tracks on exact ties
                lost_penalty = 0.02 * float(track.lost_frames)
                for ci, d_idx in enumerate(unmatched_detections):
                    det = detected_boxes[d_idx]
                    if det.class_name != track.class_name or (
                        det.class_id is not None and track.class_id is not None and det.class_id != track.class_id
                    ):
                        continue
                    det_box = [det.xmin, det.ymin, det.xmax, det.ymax]
                    iou = max(compute_iou(track.bbox, det_box), compute_iou(pred_box, det_box))
                    if iou >= self.iou_threshold:
                        cost_s1[ri, ci] = (1.0 - iou) + lost_penalty

            s1_pairs = _solve_one_to_one(active_track_ids, unmatched_detections, cost_s1, max_valid_cost=2.0)
            for t_id, d_idx in s1_pairs:
                matches.append((t_id, d_idx))
                matched_track_ids.add(t_id)
                unmatched_detections.remove(d_idx)

        # -------------------------------------------------------------------
        # Stage 2: Global 1-to-1 Motion-Compensated Centroid Fallback
        # -------------------------------------------------------------------
        unmatched_active_ids = [t_id for t_id in active_track_ids if t_id not in matched_track_ids]
        if unmatched_active_ids and unmatched_detections:
            frame_diag = math.hypot(self.frame_dims[0], self.frame_dims[1]) if self.frame_dims else 0.0
            wider_radius = 0.18 * frame_diag if frame_diag > 0 else self.max_centroid_distance
            cost_s2 = np.full((len(unmatched_active_ids), len(unmatched_detections)), _INVALID_COST, dtype=np.float64)
            for ri, t_id in enumerate(unmatched_active_ids):
                track = self._tracks[t_id]
                pred_box = predicted_active_boxes[t_id]
                area_t = _box_area(track.bbox)
                for ci, d_idx in enumerate(unmatched_detections):
                    det = detected_boxes[d_idx]
                    if det.class_name != track.class_name or (
                        det.class_id is not None and track.class_id is not None and det.class_id != track.class_id
                    ):
                        continue
                    det_box = [det.xmin, det.ymin, det.xmax, det.ymax]
                    area_ratio = _box_area(det_box) / area_t
                    # Scale-aware size similarity gate: allow smooth scale changes during zoom/pan
                    if area_ratio < 0.45 or area_ratio > 2.2:
                        continue
                    # IoU-based match (catches overlapping boxes even when centroids drift)
                    iou = max(compute_iou(track.bbox, det_box), compute_iou(pred_box, det_box))
                    dist_raw = compute_centroid_distance(track.bbox, det_box)
                    dist_pred = compute_centroid_distance(pred_box, det_box)
                    dist = min(dist_raw, dist_pred)
                    max_gate = wider_radius if det.confidence >= self.high_conf_thresh else (wider_radius * 0.78)
                    if iou >= self.iou_threshold or dist <= max_gate:
                        cost_s2[ri, ci] = (1.0 - iou) + dist + float(track.lost_frames) * 2.0

            s2_pairs = _solve_one_to_one(
                unmatched_active_ids,
                unmatched_detections,
                cost_s2,
                max_valid_cost=wider_radius * 2.0 + 1e-3,
            )
            for t_id, d_idx in s2_pairs:
                matches.append((t_id, d_idx))
                matched_track_ids.add(t_id)
                unmatched_detections.remove(d_idx)

        # Update pan accumulation for any retired _occluded_tracks; suppress re-ID if panning
        for occ_id in list(self._occluded_tracks.keys()):
            ox, oy = self._occluded_pan_shift.get(occ_id, (0.0, 0.0))
            nx, ny = ox + dx, oy + dy
            self._occluded_pan_shift[occ_id] = (nx, ny)
            if math.hypot(nx, ny) > self.max_centroid_distance * 0.85:
                del self._occluded_tracks[occ_id]
                self._occluded_pan_shift.pop(occ_id, None)

        # -------------------------------------------------------------------
        # Stage 3: Tight, Non-Panning Occlusion Re-ID on Disjoint Pool
        # -------------------------------------------------------------------
        if self.enable_occlusion_reid and not is_panning and unmatched_detections and self._occluded_tracks:
            occ_ids = [
                oid for oid in sorted(self._occluded_tracks.keys())
                if oid not in self._tracks and oid not in matched_track_ids
            ]
            if occ_ids:
                occ_radius = self.max_centroid_distance * 0.85
                cost_s3 = np.full((len(occ_ids), len(unmatched_detections)), _INVALID_COST, dtype=np.float64)
                for ri, occ_id in enumerate(occ_ids):
                    occ_track = self._occluded_tracks[occ_id]
                    if self._is_near_exit_edge(occ_track.bbox):
                        continue
                    area_o = _box_area(occ_track.bbox)
                    for ci, d_idx in enumerate(unmatched_detections):
                        det = detected_boxes[d_idx]
                        if det.class_name != occ_track.class_name or (
                            det.class_id is not None and occ_track.class_id is not None and det.class_id != occ_track.class_id
                        ):
                            continue
                        det_box = [det.xmin, det.ymin, det.xmax, det.ymax]
                        area_ratio = _box_area(det_box) / area_o
                        if area_ratio < 0.45 or area_ratio > 2.25:
                            continue
                        dist = compute_centroid_distance(occ_track.bbox, det_box)
                        if dist <= occ_radius:
                            cost_s3[ri, ci] = dist

                s3_pairs = _solve_one_to_one(occ_ids, unmatched_detections, cost_s3, max_valid_cost=occ_radius)
                for occ_id, d_idx in s3_pairs:
                    occ_track = self._occluded_tracks.pop(occ_id)
                    self._occluded_pan_shift.pop(occ_id, None)
                    det = detected_boxes[d_idx]
                    det.track_id = occ_id
                    occ_track.bbox = [det.xmin, det.ymin, det.xmax, det.ymax]
                    occ_track.confidence = (occ_track.confidence * occ_track.hits + det.confidence) / (occ_track.hits + 1)
                    occ_track.hits += 1
                    occ_track.lost_frames = 0
                    occ_track.last_frame_idx = self.current_frame_idx
                    meta = self._track_meta.setdefault(occ_id, {"peak_confidence": det.confidence, "consecutive_hits": 1})
                    meta["peak_confidence"] = max(float(meta.get("peak_confidence", 0.0)), float(det.confidence))
                    meta["consecutive_hits"] = 1
                    self._tracks[occ_id] = occ_track
                    self._historical_confirmed[occ_id] = occ_track
                    matched_track_ids.add(occ_id)
                    unmatched_detections.remove(d_idx)
                    self.re_identifications += 1

        # -------------------------------------------------------------------
        # Stage 4: Update Matched Active Tracks & Historical Registry
        # -------------------------------------------------------------------
        for t_id, d_idx in matches:
            det = detected_boxes[d_idx]
            track = self._tracks[t_id]
            was_lost = track.lost_frames > 0
            if was_lost:
                self.re_identifications += 1
            track.bbox = [det.xmin, det.ymin, det.xmax, det.ymax]
            track.confidence = (track.confidence * track.hits + det.confidence) / (track.hits + 1)
            track.hits += 1
            track.lost_frames = 0
            track.last_frame_idx = self.current_frame_idx

            meta = self._track_meta.setdefault(t_id, {"peak_confidence": det.confidence, "consecutive_hits": 0})
            meta["peak_confidence"] = max(float(meta.get("peak_confidence", 0.0)), float(det.confidence))
            meta["consecutive_hits"] = 1 if was_lost else (int(meta.get("consecutive_hits", 0)) + 1)

            if self._should_confirm_track(t_id, track):
                track.is_confirmed = True
                self._historical_confirmed[t_id] = track
            det.track_id = t_id

        # -------------------------------------------------------------------
        # Stage 5: Handle Unmatched Active Tracks (Hold Brief Gap vs Retire)
        # -------------------------------------------------------------------
        dead_track_ids: List[int] = []
        for t_id in active_track_ids:
            if t_id not in matched_track_ids:
                tr = self._tracks[t_id]
                tr.lost_frames += 1
                if t_id in self._track_meta:
                    self._track_meta[t_id]["consecutive_hits"] = 0
                # Shift lost bbox by camera pan so a panned-off track naturally leaves the viewport
                if dx != 0.0 or dy != 0.0:
                    tr.bbox = _shift_box(tr.bbox, dx, dy)
                if tr.lost_frames > self.max_lost_frames:
                    dead_track_ids.append(t_id)

        for t_id in dead_track_ids:
            retired = self._tracks.pop(t_id)
            if (
                self.enable_occlusion_reid
                and retired.is_confirmed
                and not is_panning
                and not self._is_near_exit_edge(retired.bbox)
            ):
                self._occluded_tracks[t_id] = retired
                self._occluded_pan_shift[t_id] = (0.0, 0.0)

        # Clean up stale occluded tracks strictly within a tight secondary window
        max_occ_age = self.max_lost_frames + min(4, max(2, self.max_lost_frames))
        stale_occ = [
            o_id for o_id, o_track in self._occluded_tracks.items()
            if (self.current_frame_idx - o_track.last_frame_idx) > max_occ_age
        ]
        for o_id in stale_occ:
            del self._occluded_tracks[o_id]
            self._occluded_pan_shift.pop(o_id, None)

        # -------------------------------------------------------------------
        # Stage 6: Initialize New Tracks for Unmatched Detections
        # -------------------------------------------------------------------
        for d_idx in unmatched_detections:
            det = detected_boxes[d_idx]
            if det.confidence < self.soft_conf_floor:
                continue
            new_id = self._next_track_id
            self._next_track_id += 1

            is_high = float(det.confidence) >= self.high_conf_thresh
            new_track = TrackedEntity(
                track_id=new_id,
                class_name=det.class_name,
                class_id=det.class_id,
                bbox=[det.xmin, det.ymin, det.xmax, det.ymax],
                confidence=det.confidence,
                first_frame_idx=self.current_frame_idx,
                last_frame_idx=self.current_frame_idx,
                hits=1,
                lost_frames=0,
                is_confirmed=(self.min_hits_to_confirm <= 1 and is_high),
            )
            self._track_meta[new_id] = {
                "peak_confidence": float(det.confidence),
                "consecutive_hits": 1,
            }
            self._tracks[new_id] = new_track
            if new_track.is_confirmed:
                self._historical_confirmed[new_id] = new_track
            det.track_id = new_id

        # Hard per-frame invariant: zero duplicate track IDs within any single frame
        assigned = [det.track_id for det in detected_boxes if det.track_id is not None]
        if len(assigned) != len(set(assigned)):
            raise RuntimeError(f"Duplicate track_id assigned within frame {self.current_frame_idx}: {assigned}")

        return list(self._tracks.values())

    def get_unique_counts(self, confirmed_only: bool = True) -> Dict[str, int]:
        """Returns the true deduplicated count of unique objects observed across all frames."""
        counts: Dict[str, int] = {}
        for track in self._historical_confirmed.values():
            counts[track.class_name] = counts.get(track.class_name, 0) + 1

        if not confirmed_only:
            for t_id, track in self._tracks.items():
                if t_id not in self._historical_confirmed:
                    counts[track.class_name] = counts.get(track.class_name, 0) + 1

        return counts

    def get_tracking_summary(self) -> TrackingSummary:
        """Produces detailed tracking telemetry for developer inspection and validation."""
        return TrackingSummary(
            total_tracks_confirmed=len(self._historical_confirmed),
            total_frames_processed=self.current_frame_idx,
            id_switches=self.id_switches,
            re_identified_after_occlusion=self.re_identifications,
            active_tracks=list(self._tracks.values()),
            historical_track_ids=list(self._historical_confirmed.keys()),
        )

    def get_track_records(self, confirmed_only: bool = True) -> List[Dict[str, object]]:
        """Return structured per-track metadata including class_id, class_name, and frame span."""
        seen: Dict[int, TrackedEntity] = dict(self._historical_confirmed)
        if not confirmed_only:
            for tid, tr in self._tracks.items():
                if tid not in seen:
                    seen[tid] = tr
        records: List[Dict[str, object]] = []
        for tid in sorted(seen.keys()):
            tr = seen[tid]
            records.append({
                "track_id": int(tr.track_id),
                "class_id": tr.class_id,
                "class_name": tr.class_name,
                "first_frame_idx": int(tr.first_frame_idx) + 1,
                "last_frame_idx": int(tr.last_frame_idx) + 1,
                "hits": int(tr.hits),
                "confidence": round(float(tr.confidence), 4),
                "is_confirmed": bool(tr.is_confirmed),
                "bbox_xyxy": [round(float(v), 1) for v in tr.bbox],
            })
        return records

    def get_all_active_tracks(self) -> List[TrackedEntity]:
        """Returns all currently active tracks visible in the latest frame."""
        return list(self._tracks.values())
