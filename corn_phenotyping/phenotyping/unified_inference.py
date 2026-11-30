"""
Unified Corn Phenotyping Model 3 Inference Interface (Image & Video).

Provides single-model integrated inference returning:
  - plant detections (explicitly marked not_available if plant support == 0)
  - ear detections with stable track IDs across video frames
  - per-ear seed-fill segmentation and percentages ONLY when assessable
  - damage / disease region segmentation & ratios
  - plant-part segmentations (leaf, stem, silk, tassel, husk, generic kernel kept separate)
  - cautious evidence-grounded observations and recommendations
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image
import yaml

from corn_phenotyping.phenotyping.measurements import measure_structure_mask
from corn_phenotyping.phenotyping.schemas import BoundingBox
from corn_phenotyping.phenotyping.tracking import MultiFrameTracker
from corn_phenotyping.segmentation.unified_dataset import IMAGENET_MEAN, IMAGENET_STD, letterbox_image
from corn_phenotyping.segmentation.unified_model3 import (
    UNIFIED_CLASSES,
    UnifiedCornPhenotypingNet,
    apply_seed_mutual_exclusion,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "model3_unified.yaml"

SUPPORTED_OVERLAY_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "filled_region": (250, 204, 21),   # gold
    "empty_region": (249, 115, 22),    # orange
    "leaf": (16, 185, 129),            # emerald-teal
    "stem": (6, 182, 212),             # cyan
    "silk": (236, 72, 153),            # magenta
    "husk": (139, 92, 246),            # violet
    "tassel": (59, 130, 246),          # royal blue
    "disease_region": (239, 68, 68),   # crimson
    "ear": (34, 197, 94),              # bright green
}

OVERLAY_SEGMENTATION_ORDER: Tuple[Tuple[int, str], ...] = (
    (2, "filled_region"),
    (3, "empty_region"),
    (8, "leaf"),
    (9, "stem"),
    (10, "silk"),
    (12, "husk"),
    (11, "tassel"),
    (7, "disease_region"),
)


def _encode_rgb_data_url(rgb_arr: np.ndarray, max_dim: int = 720, quality: int = 85) -> str:
    pil_img = Image.fromarray(rgb_arr.astype(np.uint8))
    w, h = pil_img.size
    if max(w, h) > max_dim:
        scale = float(max_dim) / float(max(w, h))
        pil_img = pil_img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _render_model3_annotated_rgb(
    pil_img: Image.Image,
    seg_masks_canvas: np.ndarray,
    meta: Dict[str, Any],
    ear_items: List[Dict[str, Any]],
    alpha: float = 0.42,
    use_track_labels: bool = False,
) -> np.ndarray:
    """Render Model 3 overlays & ear detection boxes back onto the original image resolution."""
    base_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    orig_h, orig_w = base_rgb.shape[:2]

    nw = max(1, int(round(meta["orig_w"] * meta["scale"])))
    nh = max(1, int(round(meta["orig_h"] * meta["scale"])))
    px = int(meta["pad_x"])
    py = int(meta["pad_y"])
    canvas_h, canvas_w = seg_masks_canvas.shape[1], seg_masks_canvas.shape[2]
    y2_c = min(canvas_h, py + nh)
    x2_c = min(canvas_w, px + nw)

    color_accum = np.zeros((orig_h, orig_w, 3), dtype=np.float32)
    class_counts = np.zeros((orig_h, orig_w), dtype=np.float32)
    contours_to_draw: List[Tuple[np.ndarray, Tuple[int, int, int]]] = []

    def _unletterbox_mask(mask_2d: np.ndarray) -> np.ndarray:
        cropped = mask_2d[max(0, py):y2_c, max(0, px):x2_c].astype(np.uint8)
        if cropped.size == 0:
            return np.zeros((orig_h, orig_w), dtype=np.uint8)
        resized = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        return (resized > 0).astype(np.uint8)

    for cid, cname in OVERLAY_SEGMENTATION_ORDER:
        m_orig = _unletterbox_mask(seg_masks_canvas[cid])
        if not np.any(m_orig):
            continue
        col = SUPPORTED_OVERLAY_COLORS_RGB[cname]
        fg = m_orig > 0
        color_accum[fg] += np.array(col, dtype=np.float32)
        class_counts[fg] += 1.0
        contours_to_draw.append((m_orig, col))

    # Overlay damaged_region as contour-only amber highlight when present (domain-limited marker)
    dmg_orig = _unletterbox_mask(seg_masks_canvas[6])
    if np.any(dmg_orig):
        contours_to_draw.append((dmg_orig, (245, 158, 11)))

    overlay = base_rgb.astype(np.float32).copy()
    has_fg = class_counts > 0
    if np.any(has_fg):
        mean_col = color_accum[has_fg] / class_counts[has_fg, None]
        overlay[has_fg] = (1.0 - alpha) * overlay[has_fg] + alpha * mean_col

    out_rgb = np.clip(np.round(overlay), 0, 255).astype(np.uint8)
    for mask_u8, col_rgb in contours_to_draw:
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out_rgb, cnts, -1, tuple(int(c) for c in col_rgb), thickness=2)

    # Draw ear detection bounding boxes in pixel coordinates
    ear_color = SUPPORTED_OVERLAY_COLORS_RGB["ear"]
    thickness = max(2, min(4, int(round(min(orig_w, orig_h) / 220.0))))
    font_scale = max(0.45, min(0.85, min(orig_w, orig_h) / 700.0))
    for item in ear_items:
        bx_n = item.get("bbox_norm") or item.get("bbox")
        if not bx_n or len(bx_n) != 4:
            continue
        x1 = int(round(bx_n[0] * orig_w))
        y1 = int(round(bx_n[1] * orig_h))
        x2 = int(round(bx_n[2] * orig_w))
        y2 = int(round(bx_n[3] * orig_h))
        cv2.rectangle(out_rgb, (x1, y1), (x2, y2), ear_color, thickness=thickness)
        conf_pct = float(item.get("confidence", 0.0)) * 100.0
        tid = item.get("track_id") or item.get("ear_id") or ""
        prefix = f"Ear ID #{tid}" if use_track_labels and tid else f"Ear #{tid}" if tid else "Ear"
        label = f"{prefix} ({conf_pct:.0f}%)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty1 = max(th + 8, y1)
        cv2.rectangle(out_rgb, (x1, ty1 - th - 8), (min(orig_w, x1 + tw + 8), ty1), ear_color, -1)
        cv2.putText(out_rgb, label, (x1 + 4, ty1 - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (10, 15, 25), 2, cv2.LINE_AA)

    return out_rgb


def _to_pil_rgb(image_input: Union[str, Path, bytes, Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, (str, Path)):
        return Image.open(image_input).convert("RGB")
    if isinstance(image_input, (bytes, bytearray)):
        return Image.open(io.BytesIO(image_input)).convert("RGB")
    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return Image.fromarray(image_input).convert("RGB")
        return Image.fromarray(image_input[:, :, ::-1] if image_input.shape[2] == 3 else image_input).convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image_input)}")


def _grade_kernel_fill(filled_pct: float) -> Tuple[str, str]:
    if filled_pct >= 90.0:
        return "excellent", "Normal cob fill (>=90%); maintain standard crop monitoring."
    if filled_pct >= 75.0:
        return "minor_tip_void", "Minor incomplete fill (75-89%); typical late grain-fill tip dieback. Monitor harvest timing."
    if filled_pct >= 50.0:
        return "moderate_incomplete_fill", "Moderate incomplete fill (50-74%); consistent with mid-silking pollination or moisture stress. Note for seasonal management."
    return "severe_pollination_failure", "Severe incomplete fill (<50%); inspect pollination timing, silk clipping, and heat/drought history."


class UnifiedCornModel3Predictor:
    """Thread-safe inference engine wrapping UnifiedCornPhenotypingNet + MultiFrameTracker."""

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ):
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.cfg = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) if self.config_path.exists() else {}
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_cfg = self.cfg.get("training", {})
        repo_root = Path(__file__).resolve().parent.parent.parent
        default_ckpt = Path(train_cfg.get("checkpoint_dir", "corn_phenotyping/segmentation/checkpoints")) / train_cfg.get(
            "best_checkpoint_name", "corn_model3_unified_best.pt"
        )
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else default_ckpt
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = repo_root / self.checkpoint_path

        self.image_size = int(self.cfg.get("dataset", {}).get("image_size", 512))
        self.inf_cfg = self.cfg.get("inference", {})
        self.model: Optional[UnifiedCornPhenotypingNet] = None
        self.has_paired_ear_seed: bool = False
        self.is_ready = False
        self._load_if_available()

    def _load_if_available(self) -> None:
        if not self.checkpoint_path.exists():
            logger.info(f"Unified Model 3 checkpoint not yet trained at {self.checkpoint_path}")
            self.is_ready = False
            return

        arch_cfg = self.cfg.get("architecture", {})
        ckpt = torch.load(self.checkpoint_path, map_location=self.device)
        ckpt_arch = ckpt.get("config", {}).get("architecture", arch_cfg) if isinstance(ckpt, dict) else arch_cfg
        enable_plant_head = bool(ckpt.get("enable_plant_head", ckpt_arch.get("enable_plant_head", False))) if isinstance(ckpt, dict) else False
        self.has_paired_ear_seed = bool(ckpt.get("has_paired_ear_seed", False)) if isinstance(ckpt, dict) else False

        model = UnifiedCornPhenotypingNet(
            fpn_channels=int(ckpt_arch.get("fpn_channels", 128)),
            pretrained=False,
            fcos_strides=tuple(ckpt_arch.get("fcos_strides", [8, 16, 32])),
            enable_plant_head=enable_plant_head,
        )
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        self.model = model
        self.is_ready = True

    def _preprocess(self, pil_img: Image.Image) -> Tuple[torch.Tensor, Dict[str, Any]]:
        orig_w, orig_h = pil_img.size
        canvas, scale, pad_x, pad_y = letterbox_image(pil_img, self.image_size)
        img_f = canvas.astype(np.float32) / 255.0
        img_norm = (img_f - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)
        meta = {
            "orig_w": orig_w,
            "orig_h": orig_h,
            "scale": scale,
            "pad_x": pad_x,
            "pad_y": pad_y,
        }
        return tensor, meta

    def _box_canvas_to_orig_norm(self, box: List[float], meta: Dict[str, Any]) -> List[float]:
        x1, y1, x2, y2 = box
        nw = meta["orig_w"] * meta["scale"]
        nh = meta["orig_h"] * meta["scale"]
        nx1 = float(np.clip((x1 - meta["pad_x"]) / max(1e-5, nw), 0.0, 1.0))
        ny1 = float(np.clip((y1 - meta["pad_y"]) / max(1e-5, nh), 0.0, 1.0))
        nx2 = float(np.clip((x2 - meta["pad_x"]) / max(1e-5, nw), 0.0, 1.0))
        ny2 = float(np.clip((y2 - meta["pad_y"]) / max(1e-5, nh), 0.0, 1.0))
        return [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)]

    def _assess_seed_region_in_mask(
        self,
        seg_masks: np.ndarray,
        seg_probs: np.ndarray,
        ear_surface_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Calculates per-ear filled, empty, and underdeveloped percentages ONLY when:
          1. Paired ear boundaries and seed-region supervision are available, and
          2. An explicit segmented ear surface mask meets minimum pixel visibility.
        Never uses whole-image predicted seed pixels as a cob-surface substitute.
        """
        if not self.has_paired_ear_seed:
            return {
                "assessable": False,
                "status": "per_ear_fill_not_assessable",
                "reason": "Paired ear boundaries and seed-region annotations are unavailable for this model checkpoint.",
                "filled_pct": None,
                "empty_pct": None,
                "underdeveloped_pct": None,
            }

        if ear_surface_mask is None:
            return {
                "assessable": False,
                "status": "per_ear_fill_not_assessable",
                "reason": "Ear surface boundary is unavailable; whole-image seed pixels are not used as cob surface.",
                "filled_pct": None,
                "empty_pct": None,
                "underdeveloped_pct": None,
            }

        min_ear_px = int(self.inf_cfg.get("min_ear_area_px", 150))
        min_seed_px = int(self.inf_cfg.get("min_assessable_seed_px", 40))

        ear_area_px = int((ear_surface_mask > 0).sum())
        if ear_area_px < min_ear_px:
            return {
                "assessable": False,
                "status": "per_ear_fill_not_assessable",
                "reason": "Segmented ear surface inside detected box is too small or obscured.",
                "filled_pct": None,
                "empty_pct": None,
                "underdeveloped_pct": None,
            }

        filled = seg_masks[2] * ear_surface_mask
        empty = seg_masks[3] * ear_surface_mask
        underdev = seg_masks[4] * ear_surface_mask
        generic_kernel = seg_masks[5] * ear_surface_mask

        f_px = int(filled.sum())
        e_px = int(empty.sum())
        u_px = int(underdev.sum())
        k_px = int(generic_kernel.sum())
        assessable_seed_px = f_px + e_px + u_px

        if assessable_seed_px < min_seed_px:
            return {
                "assessable": False,
                "status": "per_ear_fill_not_assessable",
                "reason": "Visible assessable seed surface on ear is too small or obscured to measure kernel fill.",
                "filled_pct": None,
                "empty_pct": None,
                "underdeveloped_pct": None,
                "generic_kernel_px": k_px,
            }

        # Use visible ear surface area as denominator (mutually exclusive seed classes)
        filled_pct = round(min(100.0, 100.0 * f_px / ear_area_px), 2)
        empty_pct = round(min(100.0, 100.0 * e_px / ear_area_px), 2)
        underdev_pct = round(min(100.0, 100.0 * u_px / ear_area_px), 2)
        grade, rec = _grade_kernel_fill(filled_pct)

        seed_union = ((filled + empty + underdev) > 0)
        mean_conf = float(np.mean(np.max(seg_probs[2:5, :, :], axis=0)[seed_union])) if seed_union.any() else 0.0

        return {
            "assessable": True,
            "status": "available",
            "ear_surface_px": ear_area_px,
            "filled_pct": filled_pct,
            "empty_pct": empty_pct,
            "underdeveloped_pct": underdev_pct,
            "filled_area_px": f_px,
            "empty_area_px": e_px,
            "underdeveloped_area_px": u_px,
            "generic_kernel_px": k_px,
            "severity_grade": grade,
            "confidence": round(mean_conf, 4),
            "recommendation": rec,
        }

    def _assess_visible_cob_surface(
        self,
        seg_masks: np.ndarray,
        seg_probs: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Estimates approximate filled, empty, and underdeveloped percentages ONLY when
        a single contiguous visible cob/seed region can be isolated reliably.
        Otherwise returns `status='not_assessable'`. Never claims per-ear specificity.
        """
        def _not_assessable(reason: str) -> Dict[str, Any]:
            return {
                "assessable": False,
                "status": "not_assessable",
                "is_approximate": True,
                "reason": reason,
                "filled_pct": None,
                "empty_pct": None,
                "underdeveloped_pct": None,
            }

        seed_union = ((seg_masks[2] > 0) | (seg_masks[3] > 0) | (seg_masks[4] > 0)).astype(np.uint8)
        cob_support = ((seed_union > 0) | (seg_masks[5] > 0)).astype(np.uint8)
        total_seed_px = int(seed_union.sum())

        min_seed_px = int(self.inf_cfg.get("cob_min_seed_px", 500))
        if total_seed_px < min_seed_px:
            return _not_assessable("Insufficient visible seed-region foreground to isolate a cob surface.")

        close_ksize = int(self.inf_cfg.get("cob_close_kernel_size", 15))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        closed_cob = cv2.morphologyEx(cob_support, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed_cob, connectivity=8)
        if num_labels <= 1:
            return _not_assessable("No contiguous cob region could be isolated.")

        areas = stats[1:, cv2.CC_STAT_AREA]
        total_fg_area = int(areas.sum())
        largest_idx = int(np.argmax(areas)) + 1
        largest_area = int(stats[largest_idx, cv2.CC_STAT_AREA])
        dominance_ratio = largest_area / float(max(1, total_fg_area))

        min_cob_area = int(self.inf_cfg.get("cob_min_area_px", 2000))
        min_dominance = float(self.inf_cfg.get("cob_min_dominance_ratio", 0.70))
        max_frame_cov = float(self.inf_cfg.get("cob_max_frame_coverage", 0.85))
        min_conf = float(self.inf_cfg.get("cob_min_confidence", 0.55))

        frame_coverage = largest_area / float(max(1, seg_masks.shape[1] * seg_masks.shape[2]))
        if largest_area < min_cob_area:
            return _not_assessable("Isolated cob surface region is too small for reliable approximation.")
        if frame_coverage > max_frame_cov:
            return _not_assessable(
                f"Seed mask saturates {frame_coverage * 100:.1f}% of frame; discrete cob foreground cannot be isolated from background."
            )
        if dominance_ratio < min_dominance:
            return _not_assessable(
                f"Seed segmentation is fragmented across multiple regions (dominance={dominance_ratio:.2f} < {min_dominance:.2f})."
            )

        cob_mask = (labels == largest_idx).astype(np.uint8)
        f_px = int((seg_masks[2] * cob_mask).sum())
        e_px = int((seg_masks[3] * cob_mask).sum())
        u_px = int((seg_masks[4] * cob_mask).sum())
        k_px = int((seg_masks[5] * cob_mask).sum())
        assessable_seed_px = f_px + e_px + u_px

        if assessable_seed_px < min_seed_px:
            return _not_assessable("Assessable seed pixels inside the isolated cob region are below threshold.")

        seed_inside = ((seg_masks[2] + seg_masks[3] + seg_masks[4]) * cob_mask) > 0
        mean_conf = float(np.mean(np.max(seg_probs[2:5, :, :], axis=0)[seed_inside])) if seed_inside.any() else 0.0
        if mean_conf < min_conf:
            return _not_assessable(
                f"Seed-region confidence inside isolated cob is too low (confidence={mean_conf:.2f} < {min_conf:.2f})."
            )

        denom_px = max(largest_area, assessable_seed_px)
        filled_pct = round(min(100.0, 100.0 * f_px / denom_px), 2)
        empty_pct = round(min(100.0, 100.0 * e_px / denom_px), 2)
        underdev_pct = round(min(100.0, 100.0 * u_px / denom_px), 2)
        grade, rec = _grade_kernel_fill(filled_pct)

        return {
            "assessable": True,
            "status": "approximate_visible_cob_surface",
            "is_approximate": True,
            "cob_surface_px": denom_px,
            "assessable_seed_px": assessable_seed_px,
            "dominance_ratio": round(dominance_ratio, 4),
            "filled_pct": filled_pct,
            "empty_pct": empty_pct,
            "underdeveloped_pct": underdev_pct,
            "filled_area_px": f_px,
            "empty_area_px": e_px,
            "underdeveloped_area_px": u_px,
            "generic_kernel_px": k_px,
            "severity_grade": grade,
            "confidence": round(mean_conf, 4),
            "recommendation": rec,
            "limitation_note": (
                "Approximate visible cob-surface estimate on contiguous foreground only; "
                "paired per-ear boundaries and seed-region supervision are unavailable in this dataset."
            ),
        }

    @torch.no_grad()
    def _run_image_forward(
        self,
        image_input: Union[str, Path, bytes, Image.Image, np.ndarray],
        return_annotated: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[Image.Image], Optional[np.ndarray], Optional[Dict[str, Any]]]:
        if not self.is_ready or self.model is None:
            return (
                {
                    "status": "not_available",
                    "reason": f"Trained checkpoint not found at {self.checkpoint_path}. Train Model 3 first.",
                    "plant_detections": [],
                    "ear_detections": [],
                    "ear_count": 0,
                    "per_ear_seed_fill_status": "per_ear_fill_not_assessable",
                    "per_ear_seed_fill": [],
                    "visible_cob_surface_fill": {"assessable": False, "status": "not_assessable", "is_approximate": True},
                    "seed_regions": {},
                    "pathology": {},
                    "plant_parts": {},
                    "observations": ["Model 3 unified checkpoint is not trained yet."],
                    "recommendations": ["Train unified Model 3 before requesting full corn phenotyping inference."],
                },
                None,
                None,
                None,
            )

        pil_img = _to_pil_rgb(image_input)
        tensor, meta = self._preprocess(pil_img)
        outputs = self.model(tensor)

        seg_thresh = float(self.inf_cfg.get("seg_threshold", 0.45))
        seg_probs_t = torch.sigmoid(outputs["seg_logits"].float())  # [1, 13, H, W]
        if bool(self.inf_cfg.get("seed_mutual_exclusion", True)):
            seg_masks_t = apply_seed_mutual_exclusion(
                seg_probs_t,
                default_threshold=seg_thresh,
                seed_thresholds=self.inf_cfg.get("seed_thresholds"),
            )
        else:
            seg_masks_t = (seg_probs_t >= seg_thresh).to(dtype=torch.uint8)
        seg_probs = seg_probs_t.squeeze(0).cpu().numpy()
        seg_masks = seg_masks_t.squeeze(0).cpu().numpy()
        support = self.model.trained_class_support.cpu().tolist()

        # 1. Plant Detections (explicitly disabled when no plant annotations or support == 0)
        plant_detections: List[Dict[str, Any]] = []
        if not getattr(self.model, "enable_plant_head", False) or self.model.plant_det_head is None:
            plant_status = "disabled_no_annotations"
        elif support[0] <= 0:
            plant_status = "not_available"
        else:
            plant_status = "available"
            p_dets = self.model.decode_detections(
                outputs["plant_det"],
                image_hw=(self.image_size, self.image_size),
                score_thresh=float(self.inf_cfg.get("plant_det_threshold", 0.40)),
                nms_iou=float(self.inf_cfg.get("ear_nms_iou", 0.45)),
            )[0]
            for bx, sc in zip(p_dets["boxes"].cpu().tolist(), p_dets["scores"].cpu().tolist()):
                plant_detections.append({
                    "bbox_norm": self._box_canvas_to_orig_norm(bx, meta),
                    "confidence": round(float(sc), 4),
                    "class_name": "plant",
                })

        # 2. Ear Instance Detections & Per-Ear Seed Fill
        ear_detections: List[Dict[str, Any]] = []
        per_ear_seed_fill: List[Dict[str, Any]] = []
        min_ear_area = int(self.inf_cfg.get("min_ear_area_px", 150))

        e_dets = self.model.decode_detections(
            outputs["ear_det"],
            image_hw=(self.image_size, self.image_size),
            score_thresh=float(self.inf_cfg.get("ear_det_threshold", 0.42)),
            nms_iou=float(self.inf_cfg.get("ear_nms_iou", 0.25)),
            min_cls_score=float(self.inf_cfg.get("ear_min_cls_score", 0.40)),
        )[0]

        for idx, (bx, sc) in enumerate(zip(e_dets["boxes"].cpu().tolist(), e_dets["scores"].cpu().tolist())):
            x1, y1, x2, y2 = [int(round(v)) for v in bx]
            area_px = max(0, x2 - x1) * max(0, y2 - y1)
            norm_box = self._box_canvas_to_orig_norm(bx, meta)
            ear_detections.append({
                "ear_id": idx + 1,
                "track_id": idx + 1,
                "bbox_norm": norm_box,
                "bbox_canvas": [round(float(v), 2) for v in bx],
                "confidence": round(float(sc), 4),
                "class_name": "ear",
            })

            if area_px < min_ear_area:
                seed_eval = {
                    "assessable": False,
                    "status": "per_ear_fill_not_assessable",
                    "reason": "Detected ear bounding area is too small for reliable kernel-fill percentage.",
                    "filled_pct": None,
                    "empty_pct": None,
                    "underdeveloped_pct": None,
                }
            else:
                box_roi = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
                box_roi[max(0, y1) : min(self.image_size, y2), max(0, x1) : min(self.image_size, x2)] = 1
                # Use visible segmented ear surface inside box ROI (never substitute whole-image seed pixels)
                ear_surface = (seg_masks[1] > 0).astype(np.uint8) * box_roi
                seed_eval = self._assess_seed_region_in_mask(seg_masks, seg_probs, ear_surface_mask=ear_surface)

            per_ear_seed_fill.append({
                "ear_id": idx + 1,
                "track_id": idx + 1,
                "ear_confidence": round(float(sc), 4),
                **seed_eval,
            })

        if not ear_detections:
            per_ear_seed_fill_status = "per_ear_fill_not_assessable"
        elif any(e.get("assessable") for e in per_ear_seed_fill):
            per_ear_seed_fill_status = "available"
        else:
            per_ear_seed_fill_status = "per_ear_fill_not_assessable"

        visible_cob_surface_fill = self._assess_visible_cob_surface(seg_masks, seg_probs)

        # 3. Damage & Disease Regions (report cob vs foliar/stem limitation clearly on damaged_region)
        pathology: Dict[str, Any] = {}
        for cid, cname in [(6, "damaged_region"), (7, "disease_region")]:
            fg_vals = seg_probs[cid][seg_masks[cid] > 0]
            conf = float(np.mean(fg_vals)) if fg_vals.size > 0 else 0.0
            m = measure_structure_mask(
                seg_masks[cid],
                class_name=cname,
                status="available",
                confidence=conf,
                min_area_pixels=30,
            )
            entry: Dict[str, Any] = {
                "mask_area_pixels": m.mask_area_pixels,
                "area_ratio": round(m.area_ratio, 5),
                "component_count": m.component_count,
                "count_type": "estimated_connected_components",
                "confidence": round(m.mean_confidence, 4),
                "segmentation_mean_prob": round(m.mean_confidence, 4),
                "count_confidence": None,
            }
            if cname == "damaged_region":
                entry["status"] = "domain_limited_auxiliary"
                entry["reliability"] = "domain_limited"
                entry["domain_limitation"] = (
                    "Cob kernel damage and foliar/stem damage are unseparated in current weights "
                    "with low positive support; do not treat as reliable general damage detection."
                )
            else:
                entry["reliability"] = "supported_localization_only"
            pathology[cname] = entry

        # 3b. Seed Region Segmentation Measurements
        seed_regions: Dict[str, Any] = {}
        for cid, cname in [(2, "filled_region"), (3, "empty_region"), (4, "underdeveloped_region")]:
            fg_vals = seg_probs[cid][seg_masks[cid] > 0]
            conf = float(np.mean(fg_vals)) if fg_vals.size > 0 else 0.0
            m = measure_structure_mask(
                seg_masks[cid],
                class_name=cname,
                status="available",
                confidence=conf,
                min_area_pixels=30,
            )
            s_entry: Dict[str, Any] = {
                "mask_area_pixels": m.mask_area_pixels,
                "area_ratio": round(m.area_ratio, 5),
                "component_count": m.component_count,
                "count_type": "estimated_connected_components",
                "segmentation_mean_prob": round(m.mean_confidence, 4),
                "count_confidence": None,
                "reliability": "experimental_unreliable" if cname == "underdeveloped_region" else "supported",
            }
            if cname == "underdeveloped_region":
                s_entry["warning"] = "Experimental/unreliable in Model 3 v1 (very low validation Dice); interpret cautiously."
            seed_regions[cname] = s_entry

        # 4. Plant Parts (excluding plant if uncalibrated)
        plant_parts: Dict[str, Any] = {}
        for cid in (5, 8, 9, 10, 11, 12):
            cname = UNIFIED_CLASSES[cid]
            if support[cid] == 0:
                plant_parts[cname] = {"status": "not_available"}
                continue
            fg_vals = seg_probs[cid][seg_masks[cid] > 0]
            conf = float(np.mean(fg_vals)) if fg_vals.size > 0 else 0.0
            m = measure_structure_mask(
                seg_masks[cid],
                class_name=cname,
                status="available",
                confidence=conf,
                min_area_pixels=30,
            )
            plant_parts[cname] = {
                "status": "available",
                "mask_area_pixels": m.mask_area_pixels,
                "area_ratio": round(m.area_ratio, 5),
                "component_count": m.component_count,
                "count_type": "estimated_connected_components",
                "confidence": round(m.mean_confidence, 4),
                "segmentation_mean_prob": round(m.mean_confidence, 4),
                "count_confidence": None,
                "reliability": "experimental_overlap_risk" if cname == "kernel" else "supported",
            }

        # 5. Observations & Conditional Recommendations
        observations: List[str] = []
        recommendations: List[str] = []
        observations.append(f"Visible ears detected: {len(ear_detections)}.")

        for es in per_ear_seed_fill:
            if es.get("assessable"):
                observations.append(
                    f"Ear {es.get('ear_id') or 'close-up'}: filled={es['filled_pct']}%, "
                    f"empty={es['empty_pct']}%, underdeveloped={es['underdeveloped_pct']}%."
                )
                if es.get("recommendation"):
                    recommendations.append(es["recommendation"])

        if visible_cob_surface_fill.get("assessable"):
            observations.append(
                f"Approximate visible cob-surface fill: filled={visible_cob_surface_fill['filled_pct']}%, "
                f"empty={visible_cob_surface_fill['empty_pct']}%, underdeveloped={visible_cob_surface_fill['underdeveloped_pct']}%."
            )
            if visible_cob_surface_fill.get("recommendation"):
                recommendations.append(visible_cob_surface_fill["recommendation"])

        if pathology["disease_region"]["component_count"] > 0:
            observations.append(
                f"Disease-like tissue regions detected ({pathology['disease_region']['component_count']} components, "
                f"{pathology['disease_region']['area_ratio'] * 100:.2f}% area)."
            )
            recommendations.append("Inspect affected tissue closely and cross-check with Model 2 disease diagnosis before targeted treatment.")
        if pathology["damaged_region"]["component_count"] > 0:
            observations.append(
                f"Physical/kernel damage detected ({pathology['damaged_region']['component_count']} components, "
                f"{pathology['damaged_region']['area_ratio'] * 100:.2f}% area)."
            )
            recommendations.append("Evaluate physical damage causes (insect feeding, bird damage, or mechanical impact); do not remove standing plants on visual damage alone.")

        if not recommendations:
            recommendations.append("Continue routine field monitoring; no urgent intervention indicated by visible structural traits.")

        result_payload = {
            "status": "available",
            "plant_detection_status": plant_status,
            "plant_detections": plant_detections,
            "ear_detections": ear_detections,
            "ear_count": len(ear_detections),
            "per_ear_seed_fill_status": per_ear_seed_fill_status,
            "per_ear_seed_fill": per_ear_seed_fill,
            "visible_cob_surface_fill": visible_cob_surface_fill,
            "seed_regions": seed_regions,
            "pathology": pathology,
            "plant_parts": plant_parts,
            "observations": observations,
            "recommendations": recommendations,
        }
        if return_annotated:
            ann_rgb = _render_model3_annotated_rgb(
                pil_img=pil_img,
                seg_masks_canvas=seg_masks,
                meta=meta,
                ear_items=ear_detections,
                use_track_labels=False,
            )
            result_payload["annotated_preview_url"] = _encode_rgb_data_url(ann_rgb)
        return result_payload, pil_img, seg_masks, meta

    @torch.no_grad()
    def analyze_image(
        self,
        image_input: Union[str, Path, bytes, Image.Image, np.ndarray],
        return_annotated: bool = False,
    ) -> Dict[str, Any]:
        result_payload, _, _, _ = self._run_image_forward(
            image_input=image_input,
            return_annotated=return_annotated,
        )
        return result_payload

    @torch.no_grad()
    def analyze_video_frames(
        self,
        frames: List[Union[str, Path, bytes, Image.Image, np.ndarray]],
        timestamps_sec: Optional[List[float]] = None,
        sample_fps: float = 2.0,
        return_annotated_frames: bool = True,
    ) -> Dict[str, Any]:
        """
        Analyzes sequential video frames with MultiFrameTracker on ear detections
        so the same physical ear is counted once across frames.
        """
        if not self.is_ready or self.model is None:
            return {
                "status": "not_available",
                "reason": f"Trained checkpoint not found at {self.checkpoint_path}. Train Model 3 first.",
                "unique_ear_count": 0,
                "tracked_ears": [],
                "per_ear_seed_fill": [],
                "total_frames_analyzed": len(frames),
            }

        trk_cfg = self.inf_cfg.get("tracking", {})
        tracker = MultiFrameTracker(
            iou_threshold=float(trk_cfg.get("iou_threshold", 0.30)),
            max_lost_frames=int(trk_cfg.get("max_lost_frames", 15)),
            min_hits_to_confirm=int(trk_cfg.get("min_hits_to_confirm", 2)),
            max_centroid_distance=float(trk_cfg.get("max_centroid_distance", 0.18)),
        )

        # Best seed-fill observation seen per persistent ear track_id
        best_seed_by_track: Dict[int, Dict[str, Any]] = {}
        max_damage_ratio = 0.0
        max_disease_ratio = 0.0
        per_frame_ear_counts: List[int] = []
        frame_records: List[Dict[str, Any]] = []
        agg_parts: Dict[str, Dict[str, Any]] = {}

        for f_idx, frame in enumerate(frames):
            res, pil_img, seg_masks, meta = self._run_image_forward(frame, return_annotated=False)
            det_boxes = [
                BoundingBox(
                    xmin=d["bbox_norm"][0],
                    ymin=d["bbox_norm"][1],
                    xmax=d["bbox_norm"][2],
                    ymax=d["bbox_norm"][3],
                    confidence=d["confidence"],
                    class_name="ear",
                )
                for d in res.get("ear_detections", [])
            ]
            active_tracks = tracker.update(det_boxes, frame_idx=f_idx)
            per_frame_ear_counts.append(len(det_boxes))

            # Build frame-level tracked box view (propagating persistent tracker IDs)
            tracked_frame_ears: List[Dict[str, Any]] = []
            for d, db in zip(res.get("ear_detections", []), det_boxes):
                tracked_frame_ears.append({
                    "track_id": db.track_id,
                    "bbox_norm": d["bbox_norm"],
                    "confidence": d["confidence"],
                    "class_name": "ear",
                })

            # Associate frame per-ear seed fill with active track IDs via IoU
            for ear_d, seed_d, db in zip(res.get("ear_detections", []), res.get("per_ear_seed_fill", []), det_boxes):
                best_tid = db.track_id
                if best_tid is None:
                    eb = ear_d["bbox_norm"]
                    best_iou = 0.0
                    for tr in active_tracks:
                        tb = tr.bbox
                        ix1, iy1 = max(eb[0], tb[0]), max(eb[1], tb[1])
                        ix2, iy2 = min(eb[2], tb[2]), min(eb[3], tb[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        if inter <= 0:
                            continue
                        ua = max(1e-6, (eb[2] - eb[0]) * (eb[3] - eb[1]) + (tb[2] - tb[0]) * (tb[3] - tb[1]) - inter)
                        iou = inter / ua
                        if iou > best_iou:
                            best_iou = iou
                            best_tid = tr.track_id

                if best_tid is not None and seed_d.get("assessable"):
                    prev = best_seed_by_track.get(best_tid)
                    if prev is None or seed_d.get("confidence", 0.0) > prev.get("confidence", 0.0):
                        best_seed_by_track[best_tid] = {"track_id": best_tid, **seed_d}

            path_d = res.get("pathology", {})
            max_damage_ratio = max(max_damage_ratio, path_d.get("damaged_region", {}).get("area_ratio", 0.0))
            max_disease_ratio = max(max_disease_ratio, path_d.get("disease_region", {}).get("area_ratio", 0.0))

            detected_parts_in_frame: List[str] = []
            for p_name, p_info in (res.get("plant_parts") or {}).items():
                if p_info.get("status") == "available" and p_info.get("area_ratio", 0.0) > 0:
                    if p_name != "kernel":
                        detected_parts_in_frame.append(p_name)
                    cur = agg_parts.setdefault(p_name, {"frames_present": 0, "max_components": 0, "max_area_ratio": 0.0})
                    cur["frames_present"] += 1
                    cur["max_components"] = max(cur["max_components"], int(p_info.get("component_count", 0)))
                    cur["max_area_ratio"] = round(max(cur["max_area_ratio"], float(p_info.get("area_ratio", 0.0))), 5)

            ann_b64 = None
            if return_annotated_frames and pil_img is not None and seg_masks is not None and meta is not None:
                ann_rgb = _render_model3_annotated_rgb(
                    pil_img=pil_img,
                    seg_masks_canvas=seg_masks,
                    meta=meta,
                    ear_items=tracked_frame_ears,
                    use_track_labels=True,
                )
                ann_b64 = _encode_rgb_data_url(ann_rgb, max_dim=540, quality=80)

            ts_val = float(timestamps_sec[f_idx]) if timestamps_sec and f_idx < len(timestamps_sec) else round(f_idx / max(0.1, sample_fps), 2)
            frame_records.append({
                "frame_idx": f_idx,
                "frame_number": f_idx + 1,
                "timestamp_sec": round(ts_val, 2),
                "ear_count": len(tracked_frame_ears),
                "tracked_ears": tracked_frame_ears,
                "detected_parts": detected_parts_in_frame,
                "disease_area_ratio": path_d.get("disease_region", {}).get("area_ratio", 0.0),
                "damaged_area_ratio": path_d.get("damaged_region", {}).get("area_ratio", 0.0),
                "annotated_image_url": ann_b64,
            })

        summary = tracker.get_tracking_summary()
        unique_ears = summary.total_tracks_confirmed
        provisional_ears = max(unique_ears, tracker._next_track_id - 1)
        per_ear_fill = list(best_seed_by_track.values())

        observations = [f"Unique visible ears tracked across {len(frames)} frames: {unique_ears}."]
        recommendations: List[str] = []
        for s in per_ear_fill:
            observations.append(
                f"Tracked Ear #{s['track_id']}: filled={s['filled_pct']}%, empty={s['empty_pct']}%, underdeveloped={s['underdeveloped_pct']}%."
            )
            if s.get("recommendation") and s["recommendation"] not in recommendations:
                recommendations.append(s["recommendation"])

        if max_disease_ratio > 0.005:
            observations.append(f"Peak visible disease region ratio across frames: {max_disease_ratio * 100:.2f}%.")
        if max_damage_ratio > 0.005:
            observations.append(f"Peak visible physical damage ratio across frames: {max_damage_ratio * 100:.2f}%.")

        return {
            "status": "available",
            "total_frames_analyzed": len(frames),
            "frames_processed": len(frames),
            "sample_fps": round(float(sample_fps), 2),
            "unique_ear_count": unique_ears,
            "provisional_ear_count": provisional_ears,
            "per_frame_ear_counts": per_frame_ear_counts,
            "tracking_summary": summary.model_dump(),
            "per_ear_seed_fill": per_ear_fill,
            "aggregated_plant_parts": agg_parts,
            "frame_results": frame_records,
            "peak_pathology": {
                "damaged_region_area_ratio": round(max_damage_ratio, 5),
                "disease_region_area_ratio": round(max_disease_ratio, 5),
                "damaged_region_max_coverage": round(max_damage_ratio, 5),
                "disease_region_max_coverage": round(max_disease_ratio, 5),
            },
            "observations": observations,
            "recommendations": recommendations or ["Continue periodic field scouting; no immediate intervention indicated."],
        }
