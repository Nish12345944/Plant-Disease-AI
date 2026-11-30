"""
Integrated Corn Phenotyping Model 3 Architecture.

Single unified network with:
  - Shared EfficientNet-B0 backbone + multi-scale Feature Pyramid Network (FPN)
  - Head 1: Plant-Part Segmentation + Plant Detection Head
  - Head 2: Ear Instance Detection (FCOS) + Ear Segmentation Head
  - Head 3: Seed-Region Segmentation Head (filled, empty, underdeveloped, generic kernel)
  - Head 4: Damage & Disease Segmentation Head (damaged_region, disease_region)

Designed for NVIDIA RTX 3050 Laptop GPU (4GB VRAM) with FP16 AMP and CPU fallback.
"""

from __future__ import annotations

import contextlib
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import torchvision.models as tv_models
from torchvision.ops import nms

UNIFIED_CLASSES: List[str] = [
    "plant",                  # 0
    "ear",                    # 1
    "filled_region",          # 2
    "empty_region",           # 3
    "underdeveloped_region",  # 4
    "kernel",                 # 5
    "damaged_region",         # 6
    "disease_region",         # 7
    "leaf",                   # 8
    "stem",                   # 9
    "silk",                   # 10
    "tassel",                 # 11
    "husk",                   # 12
]

HEAD_CLASS_INDICES: Dict[str, List[int]] = {
    "plant_parts": [0, 8, 9, 10, 11, 12],          # plant, leaf, stem, silk, tassel, husk
    "ear": [1],                                     # ear
    "seed_regions": [2, 3, 4, 5],                   # filled, empty, underdeveloped, kernel
    "pathology": [6, 7],                            # damaged_region, disease_region
}

SEED_FILL_INDICES: Tuple[int, int, int] = (2, 3, 4)  # filled_region, empty_region, underdeveloped_region


def apply_seed_mutual_exclusion(
    seg_probs: torch.Tensor,
    default_threshold: float = 0.45,
    seed_thresholds: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """
    Converts [B, 13, H, W] probabilities into binary masks where competing seed-fill
    classes (filled_region, empty_region, underdeveloped_region) are mutually exclusive
    per pixel via argmax + class-specific thresholds.
    Pixels whose winning seed probability falls below its class threshold stay unclassified (0).
    """
    preds = (seg_probs >= default_threshold).to(dtype=torch.uint8)
    ths = seed_thresholds or {}
    t_vec = torch.tensor(
        [
            float(ths.get("filled_region", default_threshold)),
            float(ths.get("empty_region", default_threshold)),
            float(ths.get("underdeveloped_region", default_threshold)),
        ],
        device=seg_probs.device,
        dtype=seg_probs.dtype,
    )

    seed_probs = seg_probs[:, list(SEED_FILL_INDICES), :, :]  # [B, 3, H, W]
    max_vals, winner_idx = torch.max(seed_probs, dim=1)       # [B, H, W]
    pixel_thresh = t_vec[winner_idx]                          # [B, H, W]
    keep = max_vals >= pixel_thresh                           # [B, H, W]

    for local_i, global_i in enumerate(SEED_FILL_INDICES):
        preds[:, global_i, :, :] = ((winner_idx == local_i) & keep).to(dtype=torch.uint8)
    return preds


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SharedFPNBackbone(nn.Module):
    """
    EfficientNet-B0 encoder paired with a top-down Feature Pyramid Network.
    Outputs:
      c1: stride 2  (16 ch)
      p2: stride 4  (fpn_ch)
      p3: stride 8  (fpn_ch)
      p4: stride 16 (fpn_ch)
      p5: stride 32 (fpn_ch)
    """

    def __init__(self, fpn_channels: int = 128, pretrained: bool = True):
        super().__init__()
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        try:
            eff = tv_models.efficientnet_b0(weights=weights)
        except Exception:
            eff = tv_models.efficientnet_b0(weights=None)
        self.features = eff.features

        # EfficientNet-B0 layer channels: [16 @ s2, 24 @ s4, 40 @ s8, 112 @ s16, 320 @ s32]
        self.lat2 = nn.Conv2d(24, fpn_channels, kernel_size=1)
        self.lat3 = nn.Conv2d(40, fpn_channels, kernel_size=1)
        self.lat4 = nn.Conv2d(112, fpn_channels, kernel_size=1)
        self.lat5 = nn.Conv2d(320, fpn_channels, kernel_size=1)

        self.smooth2 = ConvBNAct(fpn_channels, fpn_channels)
        self.smooth3 = ConvBNAct(fpn_channels, fpn_channels)
        self.smooth4 = ConvBNAct(fpn_channels, fpn_channels)
        self.smooth5 = ConvBNAct(fpn_channels, fpn_channels)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        c1 = c2 = c3 = c4 = c5 = None
        h = x
        for idx, layer in enumerate(self.features):
            if idx == 8:
                break
            h = layer(h)
            if idx == 1:
                c1 = h
            elif idx == 2:
                c2 = h
            elif idx == 3:
                c3 = h
            elif idx == 5:
                c4 = h
            elif idx == 7:
                c5 = h

        p5 = self.smooth5(self.lat5(c5))
        p4 = self.smooth4(self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        return {"c1": c1, "p2": p2, "p3": p3, "p4": p4, "p5": p5}


class MultiScaleSegFusion(nn.Module):
    """Fuses P2..P5 + low-level C1 skip into high-resolution stride-2 segmentation features."""

    def __init__(self, fpn_channels: int = 128, c1_channels: int = 16):
        super().__init__()
        self.proj_p2 = ConvBNAct(fpn_channels, 64)
        self.proj_p3 = ConvBNAct(fpn_channels, 64)
        self.proj_p4 = ConvBNAct(fpn_channels, 64)
        self.proj_p5 = ConvBNAct(fpn_channels, 64)
        self.proj_c1 = ConvBNAct(c1_channels, 32)
        self.fuse = nn.Sequential(
            ConvBNAct(64 * 4 + 32, fpn_channels),
            ConvBNAct(fpn_channels, fpn_channels),
        )

    def forward(self, feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        c1 = feats["c1"]
        target_hw = c1.shape[-2:]
        f2 = F.interpolate(self.proj_p2(feats["p2"]), size=target_hw, mode="bilinear", align_corners=False)
        f3 = F.interpolate(self.proj_p3(feats["p3"]), size=target_hw, mode="bilinear", align_corners=False)
        f4 = F.interpolate(self.proj_p4(feats["p4"]), size=target_hw, mode="bilinear", align_corners=False)
        f5 = F.interpolate(self.proj_p5(feats["p5"]), size=target_hw, mode="bilinear", align_corners=False)
        f1 = self.proj_c1(c1)
        return self.fuse(torch.cat([f1, f2, f3, f4, f5], dim=1))


class SegmentationHead(nn.Module):
    """Lightweight task-specific pixel segmentation head."""

    def __init__(self, in_channels: int, num_classes: int, mid_channels: int = 64):
        super().__init__()
        self.head = nn.Sequential(
            ConvBNAct(in_channels, mid_channels),
            ConvBNAct(mid_channels, mid_channels),
            nn.Conv2d(mid_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, out_hw: Tuple[int, int]) -> torch.Tensor:
        logits = self.head(x)
        return F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)


class FCOSDetectionHead(nn.Module):
    """
    Shared anchor-free FCOS object detection head operating over FPN levels [P3, P4, P5].
    Outputs per level:
      - cls_logits: [B, num_det_classes, H_l, W_l]
      - box_ltrb:   [B, 4, H_l, W_l] (positive distances in pixels / scale_factor)
      - ctr_logits: [B, 1, H_l, W_l] (centerness)
    """

    def __init__(self, in_channels: int = 128, num_det_classes: int = 1, prior_prob: float = 0.01):
        super().__init__()
        self.cls_tower = nn.Sequential(
            ConvBNAct(in_channels, in_channels),
            ConvBNAct(in_channels, in_channels),
        )
        self.reg_tower = nn.Sequential(
            ConvBNAct(in_channels, in_channels),
            ConvBNAct(in_channels, in_channels),
        )
        self.cls_logits = nn.Conv2d(in_channels, num_det_classes, kernel_size=3, padding=1)
        self.bbox_pred = nn.Conv2d(in_channels, 4, kernel_size=3, padding=1)
        self.centerness = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)
        self.scales = nn.Parameter(torch.ones(3))

        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.cls_logits.bias, bias_val)

    def forward(self, fpn_levels: List[torch.Tensor]) -> Dict[str, List[torch.Tensor]]:
        cls_outs: List[torch.Tensor] = []
        reg_outs: List[torch.Tensor] = []
        ctr_outs: List[torch.Tensor] = []
        for idx, feat in enumerate(fpn_levels):
            c_feat = self.cls_tower(feat)
            r_feat = self.reg_tower(feat)
            cls_outs.append(self.cls_logits(c_feat))
            ctr_outs.append(self.centerness(c_feat))
            scale = torch.clamp(self.scales[idx], min=0.1)
            reg_outs.append(F.relu(self.bbox_pred(r_feat)) * scale * (2.0 ** (idx + 3)))
        return {"cls": cls_outs, "reg": reg_outs, "ctr": ctr_outs}


@contextlib.contextmanager
def _freeze_bn_momentum(module: nn.Module):
    """Temporarily freezes BatchNorm stats and batch counter during checkpoint recomputation."""
    bns = [
        (m, m.momentum, m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None)
        for m in module.modules()
        if isinstance(m, nn.modules.batchnorm._BatchNorm)
    ]
    for m, _, _ in bns:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, orig_m, orig_nb in bns:
            m.momentum = orig_m
            if orig_nb is not None and m.num_batches_tracked is not None:
                m.num_batches_tracked.copy_(orig_nb)


def _make_bn_ckpt_context(module: nn.Module):
    def context_fn():
        return contextlib.nullcontext(), _freeze_bn_momentum(module)
    return context_fn


class UnifiedCornPhenotypingNet(nn.Module):
    """
    One Integrated Corn Phenotyping Model 3:
      - Shared EfficientNet-B0 + FPN backbone
      - Head 1: Plant-Part Segmentation (plant, leaf, stem, silk, tassel, husk) + Plant Detection
      - Head 2: Ear Instance Detection (FCOS) + Ear Segmentation
      - Head 3: Seed-Region Segmentation (filled, empty, underdeveloped, kernel)
      - Head 4: Damage & Disease Segmentation (damaged_region, disease_region)
    """

    def __init__(
        self,
        fpn_channels: int = 128,
        pretrained: bool = True,
        fcos_strides: Tuple[int, ...] = (8, 16, 32),
        enable_plant_head: bool = False,
        activation_checkpointing: bool = False,
    ):
        super().__init__()
        self.fpn_channels = fpn_channels
        self.fcos_strides = tuple(fcos_strides)
        self.enable_plant_head = bool(enable_plant_head)
        self.activation_checkpointing = bool(activation_checkpointing)

        self.backbone = SharedFPNBackbone(fpn_channels=fpn_channels, pretrained=pretrained)
        self.seg_neck = MultiScaleSegFusion(fpn_channels=fpn_channels, c1_channels=16)

        # 4 Specialized Heads (plant detection head kept optional/extensible for future plant annotations)
        self.plant_part_seg_head = SegmentationHead(fpn_channels, len(HEAD_CLASS_INDICES["plant_parts"]))
        self.plant_det_head = FCOSDetectionHead(fpn_channels, num_det_classes=1) if self.enable_plant_head else None

        self.ear_seg_head = SegmentationHead(fpn_channels, len(HEAD_CLASS_INDICES["ear"]))
        self.ear_det_head = FCOSDetectionHead(fpn_channels, num_det_classes=1)

        self.seed_seg_head = SegmentationHead(fpn_channels, len(HEAD_CLASS_INDICES["seed_regions"]))
        self.pathology_seg_head = SegmentationHead(fpn_channels, len(HEAD_CLASS_INDICES["pathology"]))

        # Metadata buffer tracking per-class training support (for safe inference gating)
        self.register_buffer("trained_class_support", torch.zeros(len(UNIFIED_CLASSES), dtype=torch.long))

    def set_trained_class_support(self, counts: List[int]) -> None:
        if len(counts) != len(UNIFIED_CLASSES):
            raise ValueError(f"Expected {len(UNIFIED_CLASSES)} counts, got {len(counts)}")
        self.trained_class_support.copy_(torch.tensor(counts, dtype=torch.long, device=self.trained_class_support.device))

    def forward(self, images: torch.Tensor) -> Dict[str, object]:
        out_hw = (images.shape[2], images.shape[3])
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            feats = checkpoint(
                self.backbone,
                images,
                use_reentrant=False,
                context_fn=_make_bn_ckpt_context(self.backbone),
            )
            seg_feat = checkpoint(
                self.seg_neck,
                feats,
                use_reentrant=False,
                context_fn=_make_bn_ckpt_context(self.seg_neck),
            )
        else:
            feats = self.backbone(images)
            seg_feat = self.seg_neck(feats)
        det_levels = [feats["p3"], feats["p4"], feats["p5"]]

        plant_part_logits = self.plant_part_seg_head(seg_feat, out_hw)
        ear_seg_logits = self.ear_seg_head(seg_feat, out_hw)
        seed_logits = self.seed_seg_head(seg_feat, out_hw)
        pathology_logits = self.pathology_seg_head(seg_feat, out_hw)

        ear_det = self.ear_det_head(det_levels)
        plant_det = self.plant_det_head(det_levels) if self.plant_det_head is not None else None

        # Assemble canonical 13-channel tensor ordered by UNIFIED_CLASSES (0..12) via single concat
        ch_slices: Dict[int, torch.Tensor] = {}
        for local_i, global_i in enumerate(HEAD_CLASS_INDICES["plant_parts"]):
            if global_i == 0 and not self.enable_plant_head:
                ch_slices[global_i] = torch.full_like(ear_seg_logits[:, 0:1], -20.0)
            else:
                ch_slices[global_i] = plant_part_logits[:, local_i : local_i + 1]
        for local_i, global_i in enumerate(HEAD_CLASS_INDICES["ear"]):
            ch_slices[global_i] = ear_seg_logits[:, local_i : local_i + 1]
        for local_i, global_i in enumerate(HEAD_CLASS_INDICES["seed_regions"]):
            ch_slices[global_i] = seed_logits[:, local_i : local_i + 1]
        for local_i, global_i in enumerate(HEAD_CLASS_INDICES["pathology"]):
            ch_slices[global_i] = pathology_logits[:, local_i : local_i + 1]
        unified_seg_logits = torch.cat([ch_slices[i] for i in range(len(UNIFIED_CLASSES))], dim=1)

        return {
            "seg_logits": unified_seg_logits,
            "plant_part_seg_logits": plant_part_logits,
            "ear_seg_logits": ear_seg_logits,
            "seed_seg_logits": seed_logits,
            "pathology_seg_logits": pathology_logits,
            "ear_det": ear_det,
            "plant_det": plant_det,
        }

    @torch.no_grad()
    def decode_detections(
        self,
        det_outputs: Dict[str, List[torch.Tensor]],
        image_hw: Tuple[int, int],
        score_thresh: float = 0.42,
        nms_iou: float = 0.25,
        max_dets: int = 100,
        min_cls_score: float = 0.40,
    ) -> List[Dict[str, torch.Tensor]]:
        """Decodes FCOS level predictions into normalized/pixel [x1, y1, x2, y2] boxes per batch item."""
        h_img, w_img = image_hw
        batch_size = det_outputs["cls"][0].shape[0]
        device = det_outputs["cls"][0].device

        results: List[Dict[str, torch.Tensor]] = []
        for b in range(batch_size):
            all_boxes = []
            all_scores = []
            for lvl_idx, stride in enumerate(self.fcos_strides):
                cls_map = torch.sigmoid(det_outputs["cls"][lvl_idx][b, 0].float())  # [H_l, W_l]
                ctr_map = torch.sigmoid(det_outputs["ctr"][lvl_idx][b, 0].float())  # [H_l, W_l]
                reg_map = det_outputs["reg"][lvl_idx][b].float()                    # [4, H_l, W_l]

                scores_map = torch.sqrt(torch.clamp(cls_map * ctr_map, min=1e-7))
                keep = (scores_map >= score_thresh) & (cls_map >= min_cls_score)
                if not keep.any():
                    continue

                ys, xs = torch.where(keep)
                cx = (xs.float() + 0.5) * stride
                cy = (ys.float() + 0.5) * stride
                l = reg_map[0, ys, xs]
                t = reg_map[1, ys, xs]
                r = reg_map[2, ys, xs]
                bot = reg_map[3, ys, xs]

                x1 = torch.clamp(cx - l, min=0.0, max=float(w_img))
                y1 = torch.clamp(cy - t, min=0.0, max=float(h_img))
                x2 = torch.clamp(cx + r, min=0.0, max=float(w_img))
                y2 = torch.clamp(cy + bot, min=0.0, max=float(h_img))

                valid = (x2 - x1 > 4.0) & (y2 - y1 > 4.0)
                if not valid.any():
                    continue

                all_boxes.append(torch.stack([x1[valid], y1[valid], x2[valid], y2[valid]], dim=1))
                all_scores.append(scores_map[ys[valid], xs[valid]])

            if not all_boxes:
                results.append({
                    "boxes": torch.zeros((0, 4), device=device),
                    "scores": torch.zeros((0,), device=device),
                })
                continue

            boxes = torch.cat(all_boxes, dim=0)
            scores = torch.cat(all_scores, dim=0)
            keep_idx = nms(boxes, scores, nms_iou)[:max_dets]
            results.append({"boxes": boxes[keep_idx], "scores": scores[keep_idx]})

        return results
