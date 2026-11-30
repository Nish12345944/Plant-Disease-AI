"""Cob-Fill v2 Segmentation Model & Predictor (filled_region, empty_region, diseased_region).

Reuses SharedFPNBackbone (EfficientNet-B0 + FPN) and MultiScaleSegFusion from
`unified_model3.py` with a 4-class mutually exclusive segmentation head:
  0: background
  1: filled_region
  2: empty_region
  3: diseased_region
"""

from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from corn_phenotyping.advisory.cob_fill_advisor import advise_cob_and_plant_condition
from corn_phenotyping.segmentation.unified_dataset import IMAGENET_MEAN, IMAGENET_STD, letterbox_image
from corn_phenotyping.segmentation.unified_model3 import (
    MultiScaleSegFusion,
    SegmentationHead,
    SharedFPNBackbone,
)

logger = logging.getLogger(__name__)

COB_FILL_CLASSES: Tuple[str, ...] = (
    "background",
    "filled_region",
    "empty_region",
    "diseased_region",
)

# RGB overlay palette matching existing UI aesthetic
COB_FILL_COLORS_RGB: Dict[int, Tuple[int, int, int]] = {
    1: (250, 204, 21),   # gold: filled_region
    2: (249, 115, 22),   # orange: empty_region
    3: (239, 68, 68),    # crimson: diseased_region
}


class CobFillSegNet(nn.Module):
    """Lightweight EfficientNet-B0 + FPN + MultiScaleSegFusion 4-class cob-fill model."""

    def __init__(self, fpn_channels: int = 128, num_classes: int = 4, pretrained: bool = True) -> None:
        super().__init__()
        self.fpn_channels = int(fpn_channels)
        self.num_classes = int(num_classes)
        self.backbone = SharedFPNBackbone(fpn_channels=fpn_channels, pretrained=pretrained)
        self.seg_neck = MultiScaleSegFusion(fpn_channels=fpn_channels, c1_channels=16)
        self.cob_seg_head = SegmentationHead(in_channels=fpn_channels, num_classes=num_classes, mid_channels=64)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        out_hw = (images.shape[2], images.shape[3])
        feats = self.backbone(images)
        seg_feat = self.seg_neck(feats)
        return self.cob_seg_head(seg_feat, out_hw)


def warm_start_from_unified_model3(model: CobFillSegNet, unified_ckpt_path: Path) -> Dict[str, int]:
    """Transfer matching backbone & seg_neck weights from frozen Model 3 checkpoint cleanly."""
    if not unified_ckpt_path.exists():
        return {"transferred_tensors": 0, "total_tensors": len(model.state_dict())}
    ckpt = torch.load(str(unified_ckpt_path), map_location="cpu", weights_only=False)
    src_state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    dst_state = model.state_dict()
    matched = {}
    for k, v in dst_state.items():
        if k in src_state and src_state[k].shape == v.shape:
            matched[k] = src_state[k]
    dst_state.update(matched)
    model.load_state_dict(dst_state)
    return {"transferred_tensors": len(matched), "total_tensors": len(dst_state)}


def _encode_rgb_data_url(rgb_arr: np.ndarray, max_dim: int = 720, quality: int = 86) -> str:
    pil_img = Image.fromarray(rgb_arr.astype(np.uint8))
    w, h = pil_img.size
    if max(w, h) > max_dim:
        sc = float(max_dim) / float(max(w, h))
        pil_img = pil_img.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_cob_fill_overlay(
    pil_img: Image.Image,
    pred_mask_canvas: np.ndarray,
    pad_x: int,
    pad_y: int,
    scale: float,
    orig_w: int,
    orig_h: int,
    alpha: float = 0.44,
) -> np.ndarray:
    base_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    nw = max(1, int(round(orig_w * scale)))
    nh = max(1, int(round(orig_h * scale)))
    ch, cw = pred_mask_canvas.shape[:2]
    cropped = pred_mask_canvas[max(0, pad_y):min(ch, pad_y + nh), max(0, pad_x):min(cw, pad_x + nw)].astype(np.uint8)
    if cropped.size == 0:
        return base_rgb
    mask_orig = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

    overlay = base_rgb.astype(np.float32).copy()
    for cid, col in COB_FILL_COLORS_RGB.items():
        fg = (mask_orig == cid)
        if np.any(fg):
            col_arr = np.array(col, dtype=np.float32)
            overlay[fg] = (1.0 - alpha) * overlay[fg] + alpha * col_arr
    out_rgb = np.clip(np.round(overlay), 0, 255).astype(np.uint8)
    for cid, col in COB_FILL_COLORS_RGB.items():
        m_u8 = (mask_orig == cid).astype(np.uint8)
        if np.any(m_u8):
            cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out_rgb, cnts, -1, col, thickness=2)
    return out_rgb


def render_per_cob_combined_overlay(
    base_rgb: np.ndarray,
    cob_entries: List[Dict[str, Any]],
    alpha: float = 0.44,
) -> np.ndarray:
    """Composite per-cob segmentation masks, status-colored boxes, and Cob #id badges onto full image."""
    h, w = base_rgb.shape[:2]
    full_mask = np.zeros((h, w), dtype=np.uint8)
    for entry in cob_entries:
        m = entry.get("_mask_orig")
        cx1, cy1, cx2, cy2 = [int(v) for v in (entry.get("_crop_xyxy") or (0, 0, w, h))]
        cx1, cy1 = max(0, cx1), max(0, cy1)
        cx2, cy2 = min(w, cx2), min(h, cy2)
        if m is None or cx2 <= cx1 or cy2 <= cy1:
            continue
        mw, mh = cx2 - cx1, cy2 - cy1
        if m.shape[1] != mw or m.shape[0] != mh:
            m_fit = cv2.resize(m.astype(np.uint8), (mw, mh), interpolation=cv2.INTER_NEAREST)
        else:
            m_fit = m.astype(np.uint8)
        fg = m_fit > 0
        sub = full_mask[cy1:cy2, cx1:cx2]
        sub[fg] = m_fit[fg]

    overlay = base_rgb.astype(np.float32).copy()
    for cid, col in COB_FILL_COLORS_RGB.items():
        fg = full_mask == cid
        if np.any(fg):
            overlay[fg] = (1.0 - alpha) * overlay[fg] + alpha * np.array(col, dtype=np.float32)
    out_rgb = np.clip(np.round(overlay), 0, 255).astype(np.uint8)

    for cid, col in COB_FILL_COLORS_RGB.items():
        m_u8 = (full_mask == cid).astype(np.uint8)
        if np.any(m_u8):
            cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out_rgb, cnts, -1, col, thickness=2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    f_scale = max(0.42, min(0.70, w / 1450.0))
    for entry in cob_entries:
        bx = entry.get("bbox_xyxy")
        if not bx or len(bx) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bx]
        x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
        x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))

        tone = entry.get("badge_tone", "ok")
        box_col = (239, 68, 68) if tone == "danger" else ((245, 158, 11) if tone in ("warn", "moderate") else (34, 197, 94))
        cv2.rectangle(out_rgb, (x1, y1), (x2, y2), box_col, thickness=2)

        tag = "REMOVE" if entry.get("remove_plant") else entry.get("action_tag", "OK")
        lbl = f"Cob #{entry['cob_id']}: F {float(entry['filled_pct']):.0f}% D {float(entry['diseased_pct']):.0f}% | {tag}"
        (tw, th), _ = cv2.getTextSize(lbl, font, f_scale, 2)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(out_rgb, (x1, ty - th - 6), (min(w - 1, x1 + tw + 8), ty + 2), box_col, -1)
        cv2.putText(out_rgb, lbl, (x1 + 4, ty - 2), font, f_scale, (255, 255, 255), 2, cv2.LINE_AA)

    return out_rgb


class CobFillV2Predictor:
    """Thread-safe inference engine for Model 3 Cob-Fill v2 + Agronomic Advisor."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        config_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path) if config_path else (self.checkpoint_path.parent / "config.json")
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = 512
        self.min_cob_pixels = 250
        self.model: Optional[CobFillSegNet] = None
        self.is_ready = False
        self._load()

    def _load(self) -> None:
        if not self.checkpoint_path.exists():
            logger.warning(f"Cob-Fill v2 checkpoint not found: {self.checkpoint_path}")
            return
        if self.config_path.exists():
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
            self.image_size = int(cfg.get("image_size", 512))
        ck = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=False)
        state = ck.get("model_state_dict", ck.get("model_state", ck)) if isinstance(ck, dict) else ck
        fpn_ch = int(ck.get("fpn_channels", 128)) if isinstance(ck, dict) else 128
        self.image_size = int(ck.get("image_size", self.image_size)) if isinstance(ck, dict) else self.image_size

        net = CobFillSegNet(fpn_channels=fpn_ch, num_classes=4, pretrained=False)
        net.load_state_dict(state, strict=True)
        net.eval().to(self.device)
        self.model = net
        self.is_ready = True
        logger.info(f"Loaded Cob-Fill v2 segmentation model from {self.checkpoint_path} (size={self.image_size}, device={self.device})")

    @torch.no_grad()
    def segment_pil_to_mask(
        self,
        pil_img: Image.Image,
        min_pixels: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run 4-class Cob-Fill v2 segmentation on a PIL RGB image or cob crop."""
        if not self.is_ready or self.model is None:
            raise RuntimeError("Cob-Fill v2 segmentation model is not initialized.")

        rgb_img = pil_img.convert("RGB")
        orig_w, orig_h = rgb_img.size
        canvas, scale, pad_x, pad_y = letterbox_image(rgb_img, self.image_size)
        img_f = canvas.astype(np.float32) / 255.0
        img_norm = (img_f - IMAGENET_MEAN) / IMAGENET_STD
        ten = torch.from_numpy(img_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(self.device)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        use_amp = self.device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = self.model(ten)
        probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        pred_mask = np.argmax(probs, axis=0).astype(np.uint8)

        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0), 2)
            if self.device.type == "cuda"
            else 0.0
        )

        nw = max(1, int(round(orig_w * scale)))
        nh = max(1, int(round(orig_h * scale)))
        roi = pred_mask[max(0, pad_y):min(self.image_size, pad_y + nh), max(0, pad_x):min(self.image_size, pad_x + nw)]
        filled_px = int((roi == 1).sum())
        empty_px = int((roi == 2).sum())
        diseased_px = int((roi == 3).sum())
        total_cob_px = filled_px + empty_px + diseased_px
        roi_area = max(1, int(roi.size))
        cob_area_ratio = float(total_cob_px) / float(roi_area)

        eff_min = self.min_cob_pixels if min_pixels is None else int(min_pixels)
        assessable = total_cob_px >= eff_min
        if total_cob_px > 0:
            filled_pct = round(100.0 * filled_px / float(total_cob_px), 2)
            empty_pct = round(100.0 * empty_px / float(total_cob_px), 2)
            diseased_pct = round(max(0.0, 100.0 - filled_pct - empty_pct), 2)
        else:
            filled_pct = 0.0
            empty_pct = 0.0
            diseased_pct = 0.0

        mask_orig = (
            cv2.resize(roi.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            if roi.size > 0
            else np.zeros((orig_h, orig_w), dtype=np.uint8)
        )

        return {
            "pil_img": rgb_img,
            "pred_mask": pred_mask,
            "mask_orig": mask_orig,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "scale": scale,
            "orig_w": orig_w,
            "orig_h": orig_h,
            "filled_px": filled_px,
            "empty_px": empty_px,
            "diseased_px": diseased_px,
            "total_cob_px": total_cob_px,
            "cob_area_ratio": cob_area_ratio,
            "assessable": bool(assessable),
            "filled_pct": filled_pct,
            "empty_pct": empty_pct,
            "diseased_pct": diseased_pct,
            "peak_vram_mb": peak_vram_mb,
        }

    @torch.no_grad()
    def analyze_image(
        self,
        image_input: Union[bytes, str, Path, Image.Image, np.ndarray],
        query: str = "",
        return_annotated: bool = True,
    ) -> Dict[str, Any]:
        if isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        elif isinstance(image_input, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            rgb = image_input[:, :, ::-1] if image_input.ndim == 3 and image_input.shape[2] == 3 else image_input
            pil_img = Image.fromarray(rgb).convert("RGB")
        else:
            pil_img = Image.open(image_input).convert("RGB")

        seg = self.segment_pil_to_mask(pil_img)
        assessable = bool(seg["assessable"])
        filled_pct = seg["filled_pct"] if assessable else 0.0
        empty_pct = seg["empty_pct"] if assessable else 0.0
        diseased_pct = seg["diseased_pct"] if assessable else 0.0

        advisory = advise_cob_and_plant_condition(
            filled_pct=filled_pct,
            empty_pct=empty_pct,
            diseased_pct=diseased_pct,
            assessable=assessable,
            cob_area_ratio=seg["cob_area_ratio"],
            query=query,
        )

        ann_url = None
        orig_url = None
        if return_annotated:
            ann_rgb = _render_cob_fill_overlay(
                pil_img,
                seg["pred_mask"],
                seg["pad_x"],
                seg["pad_y"],
                seg["scale"],
                seg["orig_w"],
                seg["orig_h"],
            )
            ann_url = _encode_rgb_data_url(ann_rgb, max_dim=768, quality=88)
            orig_url = _encode_rgb_data_url(np.asarray(pil_img, dtype=np.uint8), max_dim=720, quality=85)

        return {
            "status": "success" if assessable else "insufficient_cob_evidence",
            "model_version": "model3_cob_fill_v2",
            "checkpoint": self.checkpoint_path.name,
            "assessable": assessable,
            "filled_pct": filled_pct if assessable else None,
            "empty_pct": empty_pct if assessable else None,
            "diseased_pct": diseased_pct if assessable else None,
            "pixel_counts": {
                "filled_pixels": seg["filled_px"],
                "empty_pixels": seg["empty_px"],
                "diseased_pixels": seg["diseased_px"],
                "total_cob_pixels": seg["total_cob_px"],
                "cob_coverage_ratio": round(seg["cob_area_ratio"], 4),
            },
            "advisory": advisory,
            "peak_inference_vram_mb": seg["peak_vram_mb"],
            "annotated_preview_url": ann_url,
            "original_preview_url": orig_url,
        }
