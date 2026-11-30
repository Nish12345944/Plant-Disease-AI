"""Model 3.1 Corn Cob Detection & Counting Predictor (Image + Persistent Video Tracking)."""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch

from corn_phenotyping.detection.train_cob_detector import letterbox_bgr
from corn_phenotyping.detection.yolox_cob import (
    build_yolox_s_cob,
    decode_yolox_outputs,
    merge_multiscale_detections,
)
from corn_phenotyping.phenotyping.schemas import BoundingBox
from corn_phenotyping.phenotyping.tracking import MultiFrameTracker

logger = logging.getLogger(__name__)


def _encode_bgr_to_data_url(img_bgr: np.ndarray, quality: int = 88, max_dim: int = 960) -> str:
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_dim:
        sc = float(max_dim) / float(max(h, w))
        img_bgr = cv2.resize(img_bgr, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _to_bgr_array(image_input: Union[bytes, str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
        return image_input.copy()
    if isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if isinstance(image_input, (bytes, bytearray)):
        arr = np.frombuffer(image_input, dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            pil_im = Image.open(io.BytesIO(image_input)).convert("RGB")
            return cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
        return im
    p = Path(image_input)
    arr = np.fromfile(str(p), dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if im is None:
        pil_im = Image.open(p).convert("RGB")
        return cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
    return im


def _sort_detections_reading_order(
    boxes: List[List[float]],
    scores: List[float],
    img_h: int,
    labels: Optional[List[int]] = None,
) -> List[Tuple[List[float], float, int]]:
    if not boxes:
        return []
    row_band = max(1.0, float(img_h) * 0.18)
    eff_labels = labels if labels is not None and len(labels) == len(boxes) else [0] * len(boxes)
    paired = list(zip(boxes, scores, eff_labels))
    paired.sort(key=lambda item: (int(round(item[0][1] / row_band)), item[0][0], -item[1]))
    return paired


def _normalize_target_class(target_class: Optional[str]) -> Optional[str]:
    if not target_class:
        return None
    t = str(target_class).strip().lower()
    if t in ("corn", "cob", "corn_cob", "cobs", "corns", "maize", "bhutta"):
        return "corn_cob"
    if t in ("tomato", "tomatoes", "tamatar"):
        return "tomato"
    if t in ("apple", "apples", "seb"):
        return "apple"
    if t in ("all", "both", "any"):
        return None
    return t


def _estimate_global_shift(prev_gray_small: Optional[np.ndarray], curr_bgr: np.ndarray) -> Tuple[Tuple[float, float], np.ndarray]:
    """Estimate frame-to-frame camera translation (dx, dy) in full-res pixels via phase correlation."""
    fh, fw = curr_bgr.shape[:2]
    max_side = max(fh, fw)
    scale = 192.0 / float(max_side) if max_side > 192 else 1.0
    sw, sh = max(32, int(round(fw * scale))), max(32, int(round(fh * scale)))
    curr_small = cv2.resize(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    if prev_gray_small is None or prev_gray_small.shape != curr_small.shape:
        return (0.0, 0.0), curr_small
    try:
        (sx, sy), response = cv2.phaseCorrelate(prev_gray_small, curr_small)
        if response < 0.08:
            return (0.0, 0.0), curr_small
        # phaseCorrelate returns the shift applied to prev to align with curr
        return (float(sx / scale), float(sy / scale)), curr_small
    except Exception:
        return (0.0, 0.0), curr_small


def _compute_patch_sharpness(gray_full: np.ndarray, box: List[float], img_hw: Tuple[int, int]) -> float:
    """Compute scale-normalized Laplacian variance on a 10%-padded 64x64 grayscale crop."""
    oh, ow = img_hw
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px1 = max(0, int(math.floor(x1 - 0.10 * bw)))
    py1 = max(0, int(math.floor(y1 - 0.10 * bh)))
    px2 = min(ow, int(math.ceil(x2 + 0.10 * bw)))
    py2 = min(oh, int(math.ceil(y2 + 0.10 * bh)))
    if px2 - px1 < 2 or py2 - py1 < 2:
        return 0.0
    crop = gray_full[py1:py2, px1:px2]
    patch = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA if min(crop.shape[:2]) >= 64 else cv2.INTER_LINEAR)
    return float(cv2.Laplacian(patch, cv2.CV_64F).var())


def _pink_bokeh_fraction(hsv_full: np.ndarray, box: List[float], img_hw: Tuple[int, int]) -> float:
    """Fraction of interior box pixels in pink/magenta bokeh flower hue range (148..171)."""
    oh, ow = img_hw
    x1 = max(0, int(math.floor(box[0])))
    y1 = max(0, int(math.floor(box[1])))
    x2 = min(ow, int(math.ceil(box[2])))
    y2 = min(oh, int(math.ceil(box[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    h_ch = hsv_full[y1:y2, x1:x2, 0]
    return float(np.mean((h_ch >= 148) & (h_ch <= 171)))


def _red_orange_fraction(hsv_full: np.ndarray, box: List[float], img_hw: Tuple[int, int]) -> float:
    """Fraction of interior box pixels in true tomato red/orange hue range (H <= 15 or H >= 172)."""
    oh, ow = img_hw
    x1 = max(0, int(math.floor(box[0])))
    y1 = max(0, int(math.floor(box[1])))
    x2 = min(ow, int(math.ceil(box[2])))
    y2 = min(oh, int(math.ceil(box[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    h_ch = hsv_full[y1:y2, x1:x2, 0]
    return float(np.mean((h_ch <= 15) | (h_ch >= 172)))


def _apple_skin_fraction(hsv_full: np.ndarray, box: List[float], img_hw: Tuple[int, int]) -> float:
    """Fraction of interior box pixels matching saturated yellow/green/red apple skin hues.

    Yellow/Golden (e.g. Golden Delicious): 18 <= H <= 36 and S >= 95
    Green:                                   37 <= H <= 75 and S >= 85
    Red:                                     (H <= 14 or H >= 170) and S >= 95
    OpenCV HSV uses H in 0..179 and S in 0..255.
    """
    oh, ow = img_hw
    x1 = max(0, int(math.floor(box[0])))
    y1 = max(0, int(math.floor(box[1])))
    x2 = min(ow, int(math.ceil(box[2])))
    y2 = min(oh, int(math.ceil(box[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    h_ch = hsv_full[y1:y2, x1:x2, 0]
    s_ch = hsv_full[y1:y2, x1:x2, 1]
    total = float(h_ch.size)
    if total <= 0.0:
        return 0.0
    yellow = (h_ch >= 18) & (h_ch <= 36) & (s_ch >= 95)
    green = (h_ch >= 37) & (h_ch <= 75) & (s_ch >= 85)
    red = ((h_ch <= 14) | (h_ch >= 170)) & (s_ch >= 95)
    return float(np.mean(yellow | green | red))


def _filter_two_tier_detections_multiclass(
    boxes: List[List[float]],
    scores: List[float],
    labels: List[int],
    class_names: Tuple[str, ...] | List[str],
    img_hw: Tuple[int, int],
    primary_thresh: float = 0.32,
    secondary_floor: float = 0.14,
    require_primary: bool = True,
    img_bgr: Optional[np.ndarray] = None,
) -> Tuple[List[List[float]], List[float], List[int], List[str]]:
    """Apply class-specific confidence thresholds, strict corn-only background floor, and fruit scale/aspect checks."""
    oh, ow = img_hw
    img_area = max(1.0, float(oh * ow))
    max_area_px = 0.45 * img_area
    fruit_floors = {"tomato": 0.40, "apple": 0.25}

    primary_idx: List[int] = []
    secondary_idx: List[int] = []
    apple_recovery_idxs: List[int] = []
    has_primary_corn = False

    # Pass 1: Enforce class-specific confidence minimums + single-box sanity checks
    for i, (bx, sc, lb) in enumerate(zip(boxes, scores, labels)):
        score = float(sc)
        bw = float(bx[2] - bx[0])
        bh = float(bx[3] - bx[1])
        area = bw * bh
        if bw <= 0.0 or bh <= 0.0 or area <= 0.0:
            continue
        cname = class_names[lb] if 0 <= int(lb) < len(class_names) else "corn_cob"
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        area_frac = area / img_area

        if cname in ("tomato", "apple"):
            if cname == "apple":
                # Standard apple floor: 0.25 for general detections.
                # 0.16 <= conf < 0.25 candidates are deferred to the hue-verified recovery tier.
                if score >= fruit_floors["apple"]:
                    pass  # proceed to size/aspect checks below
                elif score >= 0.16:
                    apple_recovery_idxs.append(i)
                    continue
                else:
                    continue
            else:
                cls_min = max(float(primary_thresh), fruit_floors["tomato"])
                if score < cls_min:
                    continue
            if score >= 0.85:
                pass
            elif score >= 0.65:
                # Never reject high-confidence foreground fruits unless >35% of the entire frame
                if area_frac > 0.35:
                    continue
            else:
                if area_frac > 0.22 or aspect > 2.2:
                    continue
            primary_idx.append(i)
        else:
            # corn_cob supports two-tier recovery of blurred distant row cobs (0.14..0.32)
            if score >= float(primary_thresh):
                primary_idx.append(i)
                has_primary_corn = True
            elif score >= float(secondary_floor):
                if min(bw, bh) < 8.0 or max(bw, bh) < 14.0 or area > max_area_px:
                    continue
                if 1.15 <= aspect <= 8.5:
                    secondary_idx.append(i)

    if require_primary and not has_primary_corn:
        secondary_idx = []

    # Pass 2: Low-confidence (< 0.65) fruit size-outlier filtering per class (never drop >= 0.65 foreground fruits)
    for fruit_cls in ("tomato", "apple"):
        cls_idxs = [
            i for i in primary_idx
            if (class_names[labels[i]] if 0 <= int(labels[i]) < len(class_names) else "corn_cob") == fruit_cls
        ]
        if not cls_idxs:
            continue
        hi_areas = []
        hi_sides = []
        for i in cls_idxs:
            if float(scores[i]) >= 0.55:
                bw = float(boxes[i][2] - boxes[i][0])
                bh = float(boxes[i][3] - boxes[i][1])
                hi_areas.append(bw * bh)
                hi_sides.append(max(bw, bh))
        if len(hi_areas) >= 2:
            median_area = float(np.median(hi_areas))
            _ = float(np.median(hi_sides))  # cluster reference scale
            rejected: set[int] = set()
            for i in cls_idxs:
                if float(scores[i]) >= 0.65:
                    continue
                bw = float(boxes[i][2] - boxes[i][0])
                bh = float(boxes[i][3] - boxes[i][1])
                area = bw * bh
                aspect = max(bw, bh) / max(1.0, min(bw, bh))
                if area > 3.5 * median_area or aspect > 2.2:
                    rejected.add(i)
            if rejected:
                primary_idx = [i for i in primary_idx if i not in rejected]

    # Apple color-verified low-confidence recovery tier (0.16 <= conf < 0.25).
    # Recovers yellow/green/red apples (e.g. Golden Delicious) that fall below the
    # standard 0.25 floor but show saturated fruit-skin hues and apple-like shape/size.
    if apple_recovery_idxs and img_bgr is not None:
        hsv_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        # Reference median area from primary apples present after Pass 2
        primary_apple_idxs = [
            i for i in primary_idx
            if (class_names[labels[i]] if 0 <= int(labels[i]) < len(class_names) else "corn_cob") == "apple"
        ]
        median_area: Optional[float] = None
        if primary_apple_idxs:
            primary_apple_areas: List[float] = []
            for i in primary_apple_idxs:
                bw = float(boxes[i][2] - boxes[i][0])
                bh = float(boxes[i][3] - boxes[i][1])
                primary_apple_areas.append(bw * bh)
            median_area = float(np.median(primary_apple_areas))
        recovered: List[int] = []
        for i in apple_recovery_idxs:
            bx = boxes[i]
            bw = float(bx[2] - bx[0])
            bh = float(bx[3] - bx[1])
            area = bw * bh
            aspect = bw / max(bh, 1.0)
            # Reasonably round shape (reject elongated leaves/stems)
            if not (0.60 <= aspect <= 1.65):
                continue
            # Area within [0.25 * median_area, 3.0 * median_area] when primary apples exist
            if median_area is not None:
                if not (0.25 * median_area <= area <= 3.0 * median_area):
                    continue
            # Hue-verified saturated fruit skin (yellow/golden, green, or red)
            skin_frac = _apple_skin_fraction(hsv_full, bx, img_hw)
            if skin_frac < 0.45:
                continue
            recovered.append(i)
        if recovered:
            primary_idx.extend(recovered)

    # Pass 3: Relative edge-sharpness (focus) & pink/magenta bokeh flower guard for tomato/apple
    if img_bgr is not None and primary_idx:
        gray_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        hsv_full = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        for fruit_cls in ("tomato", "apple"):
            cls_idxs = [
                i for i in primary_idx
                if (class_names[labels[i]] if 0 <= int(labels[i]) < len(class_names) else "corn_cob") == fruit_cls
            ]
            hi_conf_idxs = sorted(
                (i for i in cls_idxs if float(scores[i]) >= 0.85),
                key=lambda k: float(scores[k]),
                reverse=True,
            )
            if len(hi_conf_idxs) < 2:
                continue
            sharp_map = {i: _compute_patch_sharpness(gray_full, boxes[i], img_hw) for i in cls_idxs}
            ref_sharpness = float(np.median([sharp_map[i] for i in hi_conf_idxs[:3]]))
            if ref_sharpness <= 0.0:
                continue
            bokeh_rejected: set[int] = set()
            if fruit_cls == "apple":
                # Orchards have natural depth-of-field without pink flower bokeh:
                # only reject extreme featureless blurs on lower-confidence apples.
                for i in cls_idxs:
                    if float(scores[i]) < 0.70 and sharp_map[i] < 0.08 * ref_sharpness:
                        bokeh_rejected.add(i)
            else:
                for i in cls_idxs:
                    sc = float(scores[i])
                    sh = sharp_map[i]
                    pink_frac = _pink_bokeh_fraction(hsv_full, boxes[i], img_hw)
                    is_pink = pink_frac >= 0.45
                    is_red_orange = _red_orange_fraction(hsv_full, boxes[i], img_hw) >= 0.45
                    if sc >= 0.82:
                        if is_pink:
                            if sh < 0.22 * ref_sharpness:
                                bokeh_rejected.add(i)
                        elif sh < 0.08 * ref_sharpness:
                            bokeh_rejected.add(i)
                    else:
                        if is_pink:
                            if sh < 0.45 * ref_sharpness:
                                bokeh_rejected.add(i)
                        elif is_red_orange:
                            if sh < 0.14 * ref_sharpness:
                                bokeh_rejected.add(i)
                        elif sc < 0.72 and sh < 0.35 * ref_sharpness:
                            bokeh_rejected.add(i)
            if bokeh_rejected:
                primary_idx = [i for i in primary_idx if i not in bokeh_rejected]

    out_boxes: List[List[float]] = []
    out_scores: List[float] = []
    out_labels: List[int] = []
    out_tiers: List[str] = []
    for i in primary_idx:
        out_boxes.append(boxes[i])
        out_scores.append(float(scores[i]))
        out_labels.append(int(labels[i]))
        out_tiers.append("primary")
    for i in secondary_idx:
        out_boxes.append(boxes[i])
        out_scores.append(float(scores[i]))
        out_labels.append(int(labels[i]))
        out_tiers.append("background_secondary")
    return out_boxes, out_scores, out_labels, out_tiers


def _filter_two_tier_cob_detections(
    boxes: List[List[float]],
    scores: List[float],
    img_hw: Tuple[int, int],
    primary_thresh: float = 0.32,
    secondary_floor: float = 0.14,
    require_primary: bool = True,
) -> Tuple[List[List[float]], List[float], List[str]]:
    """Backward-compatible single-class two-tier filter wrapper."""
    fb, fs, _, ft = _filter_two_tier_detections_multiclass(
        boxes=boxes,
        scores=scores,
        labels=[0] * len(boxes),
        class_names=("corn_cob",),
        img_hw=img_hw,
        primary_thresh=primary_thresh,
        secondary_floor=secondary_floor,
        require_primary=require_primary,
    )
    return fb, fs, ft


def _generate_sahi_tiles(ow: int, oh: int, overlap: float = 0.25) -> List[Tuple[int, int, int, int]]:
    """Generate overlapping square/2x2 crops when image exceeds single-scale 640px resolution (>=720px)."""
    if min(ow, oh) < 128 or max(ow, oh) < 720:
        return []

    def _axis_starts(total: int, span: int) -> List[int]:
        if span >= total:
            return [0]
        step = max(32, int(round(float(span) * (1.0 - overlap))))
        pts = list(range(0, max(1, total - span), step))
        last = total - span
        if not pts or pts[-1] != last:
            pts.append(last)
        return pts

    tiles: List[Tuple[int, int, int, int]] = []
    if ow > int(round(oh * 1.15)):
        # Wide landscape image: 2-3 horizontal overlapping H x H tiles
        tile_s = oh
        for x0 in _axis_starts(ow, tile_s)[:4]:
            tiles.append((x0, 0, x0 + tile_s, oh))
    elif oh > int(round(ow * 1.15)):
        # Tall portrait image: vertical overlapping W x W tiles
        tile_s = ow
        for y0 in _axis_starts(oh, tile_s)[:4]:
            tiles.append((0, y0, ow, y0 + tile_s))
    elif max(ow, oh) >= 900:
        # High-res near-square image: overlapping 2x2 grid (~25% overlap)
        tw = max(256, int(round(ow / 1.75)))
        th = max(256, int(round(oh / 1.75)))
        for y0 in _axis_starts(oh, th)[:2]:
            for x0 in _axis_starts(ow, tw)[:2]:
                tiles.append((x0, y0, min(ow, x0 + tw), min(oh, y0 + th)))

    return tiles


def _draw_cob_boxes(
    img_bgr: np.ndarray,
    detections: List[Dict[str, Any]],
    banner_text: Optional[str] = None,
) -> np.ndarray:
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    thick = max(2, min(h, w) // 200)
    box_font_scale = max(0.38, min(0.60, min(h, w) / 960.0))
    box_font_thick = 1 if box_font_scale < 0.52 else 2
    banner_font_scale = max(0.55, min(0.88, min(h, w) / 720.0))

    # Color-coded per class (BGR):
    # corn_cob -> #facc15 yellow (21, 204, 250), tomato -> #ef4444 red (68, 68, 239), apple -> #22c55e green (94, 197, 34)
    corn_color = (21, 204, 250)
    tomato_color = (68, 68, 239)
    apple_color = (94, 197, 34)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        cname = str(det.get("class_name") or "corn_cob")
        cid = int(det.get("track_id") or det.get("cob_id") or 1)
        conf = float(det.get("confidence") or 0.0)
        if cname == "tomato":
            color, text_color = tomato_color, (255, 255, 255)
        elif cname == "apple":
            color, text_color = apple_color, (10, 18, 12)
        else:
            color, text_color = corn_color, (10, 18, 12)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)

        # Keep overlaid box tags concise (#1 93%) so tightly clustered fruits remain unobstructed
        label = f"#{cid} {conf * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, box_font_scale, box_font_thick)
        ly = max(th + 6, y1)
        cv2.rectangle(vis, (x1, ly - th - 5), (min(w - 1, x1 + tw + 6), ly + 1), color, -1)
        cv2.putText(vis, label, (x1 + 3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, box_font_scale, text_color, box_font_thick, cv2.LINE_AA)

    if banner_text:
        (bw, bh), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, banner_font_scale * 1.05, 2)
        cv2.rectangle(vis, (10, 10), (min(w - 10, 24 + bw), 22 + bh), (12, 22, 16), -1)
        cv2.rectangle(vis, (10, 10), (min(w - 10, 24 + bw), 22 + bh), (34, 215, 80), 2)
        cv2.putText(vis, banner_text, (17, 17 + bh), cv2.FONT_HERSHEY_SIMPLEX, banner_font_scale * 1.05, (240, 255, 244), 2, cv2.LINE_AA)

    return vis


class CornCobDetectorPredictor:
    """Thread-safe inference wrapper for Model 3.1 YOLOX-S Detector (1-class corn_cob or multi-class corn_cob + tomato + apple)."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        config_path: Optional[str | Path] = None,
        device: str = "cpu",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path) if config_path else (self.checkpoint_path.parent / "config.json")
        self.device = torch.device(device)
        self.is_ready = False
        self.img_size = 640
        self.conf_thresh = 0.45
        self.nms_iou = 0.45
        self.num_classes = 1
        self.class_names: Tuple[str, ...] = ("corn_cob",)
        self.model = None
        self._load()

    def _load(self) -> None:
        if not self.checkpoint_path.exists():
            logger.warning(f"Model 3.1 checkpoint missing: {self.checkpoint_path}")
            return

        cfg_classes: Optional[List[str]] = None
        if self.config_path and self.config_path.exists():
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
            self.img_size = int(cfg.get("input_size", 640))
            self.conf_thresh = float(cfg.get("conf_thresh", 0.45))
            self.nms_iou = float(cfg.get("nms_iou", 0.45))
            if isinstance(cfg.get("class_names"), list) and cfg["class_names"]:
                cfg_classes = [str(c) for c in cfg["class_names"]]

        ck = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            self.img_size = int(ck.get("img_size", self.img_size))
            if isinstance(ck.get("class_names"), list) and ck["class_names"]:
                cfg_classes = [str(c) for c in ck["class_names"]]
            state = ck.get("model_state", ck.get("model", ck))
        else:
            state = ck

        # Auto-detect num_classes from cls_preds output channels in state_dict
        head_w = state.get("head.cls_preds.0.weight")
        inferred_nc = int(head_w.shape[0]) if head_w is not None else (len(cfg_classes) if cfg_classes else 1)
        self.num_classes = inferred_nc
        if cfg_classes and len(cfg_classes) == inferred_nc:
            self.class_names = tuple(cfg_classes)
        elif inferred_nc == 3:
            self.class_names = ("corn_cob", "tomato", "apple")
        elif inferred_nc == 2:
            self.class_names = ("corn_cob", "tomato")
        elif inferred_nc == 1:
            self.class_names = ("corn_cob",)
        else:
            self.class_names = tuple(f"class_{i}" for i in range(inferred_nc))

        net = build_yolox_s_cob(num_classes=self.num_classes)
        net.load_state_dict(state, strict=True)
        net.eval().to(self.device)
        self.model = net
        self.is_ready = True
        logger.info(
            f"Loaded Model 3.1 YOLOX-S from {self.checkpoint_path} "
            f"(num_classes={self.num_classes}, classes={list(self.class_names)}, "
            f"img_size={self.img_size}, conf={self.conf_thresh}, nms={self.nms_iou}, device={self.device})"
        )

    @torch.no_grad()
    def _detect_bgr_single_scale(
        self,
        img_bgr: np.ndarray,
        target_size: int,
        conf_thresh: float,
        nms_iou: float,
    ) -> Dict[str, Any]:
        oh, ow = img_bgr.shape[:2]
        inp_img, _, sc, pad = letterbox_bgr(img_bgr, np.zeros((0, 4)), target_size=int(target_size))
        ten = torch.from_numpy(np.ascontiguousarray(inp_img.transpose(2, 0, 1))).float().unsqueeze(0).to(self.device)
        use_amp = self.device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp):
            outs = self.model(ten)
        return decode_yolox_outputs(
            outs,
            conf_thresh=float(conf_thresh),
            nms_iou=float(nms_iou),
            orig_hw=(oh, ow),
            letterbox_scale=sc,
            letterbox_pad=pad,
        )[0]

    @torch.no_grad()
    def _detect_bgr(
        self,
        img_bgr: np.ndarray,
        conf_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
        multi_scale: bool = False,
        high_res_size: int = 832,
        merge_iou: float = 0.45,
        enable_sahi_tiles: bool = False,
        primary_gate_thresh: Optional[float] = None,
        tile_conf_thresh: float = 0.14,
    ) -> Tuple[List[List[float]], List[float], List[int]]:
        if not self.is_ready or self.model is None:
            raise RuntimeError("Model 3.1 Corn Cob Detector is not initialized.")

        oh, ow = img_bgr.shape[:2]
        eff_conf = float(conf_thresh if conf_thresh is not None else self.conf_thresh)
        eff_nms = float(nms_iou if nms_iou is not None else self.nms_iou)
        dec_base = self._detect_bgr_single_scale(img_bgr, self.img_size, eff_conf, eff_nms)
        if not multi_scale:
            return dec_base["boxes"], dec_base["scores"], dec_base["labels"]

        scales_to_merge: List[Dict[str, Any]] = [dec_base]
        img_area = max(1.0, float(oh * ow))
        gate_thr = float(primary_gate_thresh if primary_gate_thresh is not None else self.conf_thresh)
        macro_cob_area_frac = sum(
            ((bx[2] - bx[0]) * (bx[3] - bx[1])) / img_area
            for bx, sc, lb in zip(dec_base["boxes"], dec_base["scores"], dec_base["labels"])
            if float(sc) >= gate_thr
            and self._label_name(int(lb)) == "corn_cob"
            and (((bx[2] - bx[0]) * (bx[3] - bx[1])) / img_area) >= 0.08
        )
        has_single_macro_cob = (
            len(dec_base["boxes"]) == 1
            and ((dec_base["boxes"][0][2] - dec_base["boxes"][0][0]) * (dec_base["boxes"][0][3] - dec_base["boxes"][0][1])) / img_area >= 0.20
        ) or (macro_cob_area_frac >= 0.28 and len(dec_base["boxes"]) <= 6)

        # Skip dense 2x2 SAHI sub-tiling only on macro cob close-ups or plain/white studio backdrops
        is_studio_bg = False
        if ow <= int(round(oh * 1.25)) and min(oh, ow) >= 64:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            corners = (gray[:16, :16], gray[:16, -16:], gray[-16:, :16], gray[-16:, -16:])
            plain_corners = sum(1 for c in corners if float(c.std()) < 18.0 and float(c.mean()) >= 215.0)
            is_studio_bg = plain_corners >= 3
        skip_sahi_for_subject = has_single_macro_cob or is_studio_bg

        # Preserve 640 (large foreground fruits) + 832 (small background fruits) multi-scale passes
        if int(self.img_size) != 640 and not has_single_macro_cob:
            scales_to_merge.append(self._detect_bgr_single_scale(img_bgr, 640, eff_conf, eff_nms))

        if int(high_res_size) != int(self.img_size) and not has_single_macro_cob:
            dec_hi = self._detect_bgr_single_scale(img_bgr, int(high_res_size), eff_conf, eff_nms)
            hi_boxes, hi_scores, hi_labels = [], [], []
            for bx, sc, lb in zip(dec_hi["boxes"], dec_hi["scores"], dec_hi["labels"]):
                area_frac = ((bx[2] - bx[0]) * (bx[3] - bx[1])) / img_area
                if area_frac > 0.08:
                    continue
                hi_boxes.append(bx)
                hi_scores.append(sc)
                hi_labels.append(lb)
            scales_to_merge.append({"boxes": hi_boxes, "scores": hi_scores, "labels": hi_labels})

        # Full-frame primary gate & tomato bokeh SAHI guard BEFORE SAHI tiling
        has_primary_full = any(
            float(sc) >= (0.25 if self._label_name(int(lb)) == "apple" else gate_thr)
            for res in scales_to_merge
            for sc, lb in zip(res.get("scores", []), res.get("labels", []))
        )
        if enable_sahi_tiles and has_primary_full and not skip_sahi_for_subject:
            full_merged = merge_multiscale_detections(scales_to_merge, merge_iou=merge_iou, class_names=self.class_names)
            hi_tomato_full = sum(
                1
                for sc, lb in zip(full_merged["scores"], full_merged["labels"])
                if float(sc) >= 0.85 and self._label_name(int(lb)) == "tomato"
            )
            if hi_tomato_full >= 4:
                skip_sahi_for_subject = True

        if enable_sahi_tiles and has_primary_full and not skip_sahi_for_subject:
            for tx1, ty1, tx2, ty2 in _generate_sahi_tiles(ow, oh, overlap=0.25):
                tw, th = tx2 - tx1, ty2 - ty1
                if min(tw, th) < 64:
                    continue
                tile_bgr = img_bgr[ty1:ty2, tx1:tx2]
                dec_tile = self._detect_bgr_single_scale(
                    tile_bgr, self.img_size, float(tile_conf_thresh), eff_nms
                )
                t_boxes, t_scores, t_labels = [], [], []
                for bx, sc, lb in zip(dec_tile["boxes"], dec_tile["scores"], dec_tile["labels"]):
                    lx1, ly1, lx2, ly2 = bx
                    if (lx1 <= 2.0 and tx1 > 0) or (lx2 >= float(tw) - 2.0 and tx2 < ow):
                        continue
                    if (ly1 <= 2.0 and ty1 > 0) or (ly2 >= float(th) - 2.0 and ty2 < oh):
                        continue
                    gx1, gy1, gx2, gy2 = lx1 + tx1, ly1 + ty1, lx2 + tx1, ly2 + ty1
                    area_frac = ((gx2 - gx1) * (gy2 - gy1)) / img_area
                    if area_frac > 0.06:
                        continue
                    t_boxes.append([gx1, gy1, gx2, gy2])
                    t_scores.append(sc)
                    t_labels.append(lb)
                if t_boxes:
                    scales_to_merge.append({"boxes": t_boxes, "scores": t_scores, "labels": t_labels})

        merged = merge_multiscale_detections(scales_to_merge, merge_iou=merge_iou, class_names=self.class_names)
        # Filter cross-class kernel hallucinations: ignore small tomato/apple boxes nested inside primary corn_cob boxes
        m_boxes = merged["boxes"]
        m_scores = merged["scores"]
        m_labels = merged["labels"]
        cob_primaries = [
            (bx, max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1])))
            for bx, sc, lb in zip(m_boxes, m_scores, m_labels)
            if self._label_name(int(lb)) == "corn_cob" and float(sc) >= gate_thr
        ]
        if not cob_primaries:
            return m_boxes, m_scores, m_labels

        clean_boxes, clean_scores, clean_labels = [], [], []
        for bx, sc, lb in zip(m_boxes, m_scores, m_labels):
            cname = self._label_name(int(lb))
            if cname in ("tomato", "apple"):
                area_s = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                inside_cob = False
                for cb, c_area in cob_primaries:
                    if area_s >= 0.30 * c_area:
                        continue
                    ix1 = max(bx[0], cb[0])
                    iy1 = max(bx[1], cb[1])
                    ix2 = min(bx[2], cb[2])
                    iy2 = min(bx[3], cb[3])
                    if ix2 > ix1 and iy2 > iy1 and ((ix2 - ix1) * (iy2 - iy1)) / area_s >= 0.70:
                        inside_cob = True
                        break
                if inside_cob:
                    continue
            clean_boxes.append(bx)
            clean_scores.append(sc)
            clean_labels.append(lb)
        return clean_boxes, clean_scores, clean_labels

    def _label_name(self, class_id: int) -> str:
        if 0 <= int(class_id) < len(self.class_names):
            return self.class_names[int(class_id)]
        return "corn_cob"

    def analyze_image(
        self,
        image_input: Union[bytes, str, Path, Image.Image, np.ndarray],
        return_annotated: bool = True,
        conf_thresh: Optional[float] = None,
        nms_iou: Optional[float] = None,
        multi_scale: bool = False,
        include_background_cobs: bool = False,
        secondary_conf_floor: float = 0.14,
        target_class: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Detect and count visible corn cobs and/or tomatoes in a single image."""
        img_bgr = _to_bgr_array(image_input)
        oh, ow = img_bgr.shape[:2]
        eff_primary = float(conf_thresh if conf_thresh is not None else self.conf_thresh)
        eff_nms = float(nms_iou if nms_iou is not None else self.nms_iou)
        norm_target = _normalize_target_class(target_class)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        if include_background_cobs and conf_thresh is None:
            raw_floor = min(float(secondary_conf_floor), eff_primary)
            raw_boxes, raw_scores, raw_labels = self._detect_bgr(
                img_bgr,
                conf_thresh=raw_floor,
                nms_iou=eff_nms,
                multi_scale=multi_scale,
                merge_iou=0.45,
                enable_sahi_tiles=multi_scale,
                primary_gate_thresh=eff_primary,
                tile_conf_thresh=raw_floor,
            )
            f_boxes, f_scores, f_labels, f_tiers = _filter_two_tier_detections_multiclass(
                raw_boxes,
                raw_scores,
                raw_labels,
                self.class_names,
                img_hw=(oh, ow),
                primary_thresh=eff_primary,
                secondary_floor=float(secondary_conf_floor),
                require_primary=True,
                img_bgr=img_bgr,
            )
        else:
            raw_boxes, raw_scores, raw_labels = self._detect_bgr(
                img_bgr,
                conf_thresh=eff_primary,
                nms_iou=eff_nms,
                multi_scale=multi_scale,
                merge_iou=0.45,
                enable_sahi_tiles=multi_scale,
                primary_gate_thresh=eff_primary,
                tile_conf_thresh=eff_primary,
            )
            f_boxes, f_scores, f_labels, f_tiers = _filter_two_tier_detections_multiclass(
                raw_boxes,
                raw_scores,
                raw_labels,
                self.class_names,
                img_hw=(oh, ow),
                primary_thresh=eff_primary,
                secondary_floor=eff_primary,
                require_primary=False,
                img_bgr=img_bgr,
            )

        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(self.device)) / (1024 * 1024), 2)
            if self.device.type == "cuda"
            else 0.0
        )

        # Apply optional target_class filter (supports "corn_cob", "tomato", "apple", or None for all)
        filtered_items = []
        for i in range(len(f_boxes)):
            cid_cls = int(f_labels[i]) if i < len(f_labels) else 0
            cname = self._label_name(cid_cls)
            if norm_target is not None and cname != norm_target:
                continue
            filtered_items.append((f_boxes[i], f_scores[i], cid_cls, cname, f_tiers[i]))

        row_band = max(1.0, float(oh) * 0.18)
        filtered_items.sort(key=lambda item: (int(round(item[0][1] / row_band)), item[0][0], -item[1]))

        detections: List[Dict[str, Any]] = []
        counts_by_class: Dict[str, int] = {c: 0 for c in self.class_names}
        for c_std in ("corn_cob", "tomato", "apple"):
            if c_std not in counts_by_class:
                counts_by_class[c_std] = 0

        for idx, (box, score, cid_cls, cname, tier) in enumerate(filtered_items, start=1):
            x1, y1, x2, y2 = [float(v) for v in box]
            counts_by_class[cname] = counts_by_class.get(cname, 0) + 1
            cls_seq = counts_by_class[cname]
            if cname == "tomato":
                prefix = "Tomato"
            elif cname == "apple":
                prefix = "Apple"
            else:
                prefix = "Corn"
            detections.append({
                "cob_id": idx,
                "object_id": idx,
                "class_id": cid_cls,
                "class_name": cname,
                "label": f"{prefix} #{cls_seq}" if len(self.class_names) > 1 or cname != "corn_cob" else f"Cob #{idx}",
                "tier": tier,
                "confidence": round(float(score), 4),
                "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "bbox_norm": [
                    round(x1 / max(1, ow), 4),
                    round(y1 / max(1, oh), 4),
                    round(x2 / max(1, ow), 4),
                    round(y2 / max(1, oh), 4),
                ],
            })

        n_dets = len(detections)
        corn_cnt = int(counts_by_class.get("corn_cob", 0))
        tom_cnt = int(counts_by_class.get("tomato", 0))
        app_cnt = int(counts_by_class.get("apple", 0))
        confs = [d["confidence"] for d in detections]
        min_c = min(confs) if confs else 0.0
        mean_c = float(sum(confs) / len(confs)) if confs else 0.0
        if n_dets == 0:
            unc_status = "none_detected"
        elif min_c < (eff_primary + 0.12):
            unc_status = "low_confidence_borderline"
        else:
            unc_status = "confident"

        if norm_target == "apple":
            banner_txt = f"Apples: {app_cnt}"
        elif norm_target == "tomato":
            banner_txt = f"Tomatoes: {tom_cnt}"
        elif norm_target == "corn_cob" or self.num_classes == 1:
            banner_txt = f"Corn Cobs: {corn_cnt}"
        else:
            banner_txt = f"Corn: {corn_cnt} | Tomatoes: {tom_cnt} | Apples: {app_cnt}"

        annotated_url = None
        if return_annotated:
            vis = _draw_cob_boxes(img_bgr, detections, banner_text=banner_txt)
            annotated_url = _encode_bgr_to_data_url(vis, quality=88, max_dim=960)

        return {
            "status": "success" if n_dets > 0 else "no_cobs_detected",
            "model_version": "model_3_1_yolox_s",
            "checkpoint": self.checkpoint_path.name,
            "num_classes": self.num_classes,
            "class_names": list(self.class_names),
            "target_class": norm_target,
            "multi_scale": bool(multi_scale),
            "include_background_cobs": bool(include_background_cobs),
            "conf_thresh": round(eff_primary, 3),
            "secondary_conf_floor": round(float(secondary_conf_floor), 3) if include_background_cobs else None,
            "nms_iou": round(eff_nms, 3),
            "cob_count": n_dets,
            "total_count": n_dets,
            "corn_cob_count": corn_cnt,
            "tomato_count": tom_cnt,
            "apple_count": app_cnt,
            "counts_by_class": counts_by_class,
            "cob_detections": detections,
            "detections": detections,
            "mean_confidence": round(mean_c, 4),
            "min_confidence": round(min_c, 4),
            "uncertainty_status": unc_status,
            "image_size": {"width": ow, "height": oh},
            "peak_inference_vram_mb": peak_vram_mb,
            "annotated_preview_url": annotated_url,
            "original_preview_url": _encode_bgr_to_data_url(img_bgr, quality=85, max_dim=720) if return_annotated else None,
        }

    def analyze_video_frames(
        self,
        frames_bgr: List[np.ndarray],
        timestamps_sec: Optional[List[float]] = None,
        sample_fps: float = 4.0,
        save_annotated_video_dir: Optional[Path] = None,
        blur_notes: Optional[str] = None,
        multi_scale: bool = True,
        det_conf_thresh: float = 0.17,
        high_conf_thresh: float = 0.30,
        target_class: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run Model 3.1 multi-scale detection + class-aware MultiFrameTracker on video frames."""
        norm_target = _normalize_target_class(target_class)
        if not frames_bgr:
            return {
                "status": "no_usable_frames",
                "model_version": "model_3_1_yolox_s",
                "num_classes": self.num_classes,
                "class_names": list(self.class_names),
                "target_class": norm_target,
                "unique_cob_count": 0,
                "unique_total_count": 0,
                "unique_corn_cobs": 0,
                "unique_tomatoes": 0,
                "unique_apples": 0,
                "unique_counts_by_class": {"corn_cob": 0, "tomato": 0, "apple": 0},
                "provisional_cob_count": 0,
                "frames_processed": 0,
                "frame_results": [],
                "per_frame_cob_counts": [],
                "tracks": [],
                "message": "No frames supplied for video detection & counting.",
            }

        n_frames = len(frames_bgr)
        if timestamps_sec is None or len(timestamps_sec) != n_frames:
            timestamps_sec = [round(i / max(0.5, sample_fps), 3) for i in range(n_frames)]

        h0, w0 = frames_bgr[0].shape[:2]
        frame_diag = math.hypot(w0, h0)
        min_hits = 1 if n_frames <= 2 else 2

        tracker = MultiFrameTracker(
            iou_threshold=0.20,
            max_lost_frames=max(3, min(6, int(round(sample_fps * 1.5)))),
            min_hits_to_confirm=min_hits,
            max_centroid_distance=max(36.0, 0.14 * frame_diag),
            enable_occlusion_reid=True,
            frame_dims=(w0, h0),
            high_conf_thresh=float(high_conf_thresh),
            soft_conf_floor=float(det_conf_thresh),
        )

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        frame_results: List[Dict[str, Any]] = []
        per_frame_counts: List[int] = []
        annotated_frames_bgr: List[np.ndarray] = []
        best_frame_idx = 0
        best_frame_score = (-1, -1.0)
        prev_gray_small: Optional[np.ndarray] = None

        for idx, bgr in enumerate(frames_bgr):
            fh, fw = bgr.shape[:2]
            global_shift, prev_gray_small = _estimate_global_shift(prev_gray_small, bgr)
            raw_boxes, raw_scores, raw_labels = self._detect_bgr(
                bgr,
                conf_thresh=float(det_conf_thresh),
                nms_iou=self.nms_iou,
                multi_scale=multi_scale,
                merge_iou=0.45,
            )
            f_boxes, f_scores, f_labels, _ = _filter_two_tier_detections_multiclass(
                raw_boxes,
                raw_scores,
                raw_labels,
                self.class_names,
                img_hw=(fh, fw),
                primary_thresh=float(high_conf_thresh),
                secondary_floor=float(det_conf_thresh),
                require_primary=False,
                img_bgr=bgr,
            )
            ordered = _sort_detections_reading_order(f_boxes, f_scores, img_h=fh, labels=f_labels)

            bbox_objs: List[BoundingBox] = []
            for box, score, cid_cls in ordered:
                cname = self._label_name(cid_cls)
                if norm_target is not None and cname != norm_target:
                    continue
                bbox_objs.append(
                    BoundingBox(
                        xmin=float(box[0]),
                        ymin=float(box[1]),
                        xmax=float(box[2]),
                        ymax=float(box[3]),
                        confidence=float(score),
                        class_name=cname,
                        class_id=int(cid_cls),
                    )
                )

            tracker.update(bbox_objs, frame_idx=idx, global_shift=global_shift)
            confirmed_ids = set(tracker._historical_confirmed.keys())
            tracked_objs: List[Dict[str, Any]] = []
            for b_obj in bbox_objs:
                tid = int(b_obj.track_id or 0)
                if b_obj.class_name == "tomato":
                    prefix = "Tomato"
                elif b_obj.class_name == "apple":
                    prefix = "Apple"
                else:
                    prefix = "Corn" if self.num_classes > 1 else "Cob"
                tracked_objs.append({
                    "track_id": tid,
                    "cob_id": tid,
                    "class_id": b_obj.class_id,
                    "class_name": b_obj.class_name,
                    "label": f"{prefix} #{tid}",
                    "tier": "primary" if b_obj.confidence >= float(high_conf_thresh) else "background_secondary",
                    "is_confirmed": tid in confirmed_ids,
                    "confidence": round(float(b_obj.confidence), 4),
                    "bbox_xyxy": [round(b_obj.xmin, 1), round(b_obj.ymin, 1), round(b_obj.xmax, 1), round(b_obj.ymax, 1)],
                })

            confirmed_counts = tracker.get_unique_counts(confirmed_only=True)
            confirmed_corn = int(confirmed_counts.get("corn_cob", 0))
            confirmed_tom = int(confirmed_counts.get("tomato", 0))
            confirmed_app = int(confirmed_counts.get("apple", 0))
            confirmed_total = sum(int(v) for v in confirmed_counts.values())
            if norm_target == "apple":
                banner = f"Frame #{idx + 1} | Visible: {len(tracked_objs)} | Unique Apples: {confirmed_app}"
            elif norm_target == "tomato":
                banner = f"Frame #{idx + 1} | Visible: {len(tracked_objs)} | Unique Tomatoes: {confirmed_tom}"
            elif norm_target == "corn_cob" or self.num_classes == 1:
                banner = f"Frame #{idx + 1} | Visible: {len(tracked_objs)} | Unique Tracked: {confirmed_corn}"
            else:
                banner = f"Frame #{idx + 1} | Corn: {confirmed_corn} | Tomatoes: {confirmed_tom} | Apples: {confirmed_app}"

            vis = _draw_cob_boxes(bgr, tracked_objs, banner_text=banner)
            annotated_frames_bgr.append(vis)

            mean_s = float(sum(t["confidence"] for t in tracked_objs) / len(tracked_objs)) if tracked_objs else 0.0
            if (len(tracked_objs), mean_s) > best_frame_score:
                best_frame_score = (len(tracked_objs), mean_s)
                best_frame_idx = idx

            per_frame_counts.append(len(tracked_objs))
            frame_results.append({
                "frame_idx": idx + 1,
                "timestamp_sec": round(float(timestamps_sec[idx]), 2),
                "cob_count": len(tracked_objs),
                "cumulative_unique_cobs": int(confirmed_total),
                "cumulative_counts_by_class": {
                    "corn_cob": confirmed_corn,
                    "tomato": confirmed_tom,
                    "apple": confirmed_app,
                },
                "tracked_cobs": tracked_objs,
                "annotated_image_url": _encode_bgr_to_data_url(vis, quality=80, max_dim=512),
            })

        confirmed_counts = tracker.get_unique_counts(confirmed_only=True)
        total_counts_all = tracker.get_unique_counts(confirmed_only=False)
        unique_corn = int(confirmed_counts.get("corn_cob", 0))
        unique_tom = int(confirmed_counts.get("tomato", 0))
        unique_app = int(confirmed_counts.get("apple", 0))
        unique_total = sum(int(v) for v in confirmed_counts.values())
        provisional_total = sum(int(v) for v in total_counts_all.values())
        provisional_unconfirmed = max(0, provisional_total - unique_total)
        summary = tracker.get_tracking_summary()
        tracks_meta = tracker.get_track_records(confirmed_only=True)
        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(self.device)) / (1024 * 1024), 2)
            if self.device.type == "cuda"
            else 0.0
        )

        video_filename = None
        if save_annotated_video_dir is not None and annotated_frames_bgr:
            try:
                save_annotated_video_dir.mkdir(parents=True, exist_ok=True)
                v_name = f"cob_tracked_{uuid.uuid4().hex[:10]}.mp4"
                v_path = save_annotated_video_dir / v_name
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                vw = cv2.VideoWriter(str(v_path), fourcc, max(1.0, min(6.0, float(sample_fps))), (w0, h0))
                if vw.isOpened():
                    for f_vis in annotated_frames_bgr:
                        if f_vis.shape[1] != w0 or f_vis.shape[0] != h0:
                            f_vis = cv2.resize(f_vis, (w0, h0))
                        vw.write(f_vis)
                    vw.release()
                    video_filename = v_name
            except Exception as exc:
                logger.warning(f"Could not write annotated video file: {exc}")

        rep_orig = _encode_bgr_to_data_url(frames_bgr[best_frame_idx], quality=85, max_dim=720)
        rep_ann = _encode_bgr_to_data_url(annotated_frames_bgr[best_frame_idx], quality=88, max_dim=800)

        return {
            "status": "success" if (unique_total > 0 or provisional_unconfirmed > 0) else "no_cobs_detected",
            "model_version": "model_3_1_yolox_s",
            "checkpoint": self.checkpoint_path.name,
            "num_classes": self.num_classes,
            "class_names": list(self.class_names),
            "target_class": norm_target,
            "is_cob_video": True,
            "multi_scale": bool(multi_scale),
            "unique_cob_count": unique_total,
            "unique_total_count": unique_total,
            "unique_corn_cobs": unique_corn,
            "unique_tomatoes": unique_tom,
            "unique_apples": unique_app,
            "unique_counts_by_class": {
                "corn_cob": unique_corn,
                "tomato": unique_tom,
                "apple": unique_app,
            },
            "provisional_cob_count": provisional_unconfirmed,
            "frames_processed": n_frames,
            "sample_fps": float(sample_fps),
            "per_frame_cob_counts": per_frame_counts,
            "tracking_summary": summary.model_dump() if hasattr(summary, "model_dump") else summary.dict(),
            "tracks": tracks_meta,
            "frame_results": frame_results,
            "annotated_preview_url": rep_ann,
            "original_preview_url": rep_orig,
            "annotated_video_filename": video_filename,
            "peak_inference_vram_mb": peak_vram_mb,
            "uncertainty_note": blur_notes,
        }
