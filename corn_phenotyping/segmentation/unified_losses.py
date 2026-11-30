"""
Source-Aware Masked Losses for Integrated Corn Phenotyping Model 3.

Crucial Guarantee:
    Datasets are partially annotated (e.g., seed datasets lack leaf/stem/ear labels;
    stem/leaf datasets lack seed-fill labels).
    Missing class annotations MUST NEVER be treated as background negatives.
    Loss for class `c` on sample `b` is strictly multiplied by `avail_mask[b, c]` (0 or 1).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from corn_phenotyping.segmentation.unified_model3 import HEAD_CLASS_INDICES


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Elementwise sigmoid focal loss computed safely in FP32."""
    logits_f = logits.float()
    targets_f = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    probs = torch.sigmoid(logits_f)
    pt = torch.where(targets_f >= 0.5, probs, 1.0 - probs)
    alpha_t = torch.where(targets_f >= 0.5, alpha, 1.0 - alpha)
    loss = alpha_t * ((1.0 - pt) ** gamma) * bce
    return loss


def giou_loss_aligned(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """Pairwise GIoU loss for [N, 4] x1,y1,x2,y2 tensors in FP32."""
    if pred_boxes.numel() == 0:
        return torch.zeros((), device=pred_boxes.device, dtype=torch.float32)

    px1, py1, px2, py2 = pred_boxes.float().unbind(-1)
    tx1, ty1, tx2, ty2 = target_boxes.float().unbind(-1)

    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)
    inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)

    area_p = torch.clamp(px2 - px1, min=0.0) * torch.clamp(py2 - py1, min=0.0)
    area_t = torch.clamp(tx2 - tx1, min=0.0) * torch.clamp(ty2 - ty1, min=0.0)
    union = area_p + area_t - inter + 1e-6
    iou = inter / union

    cx1 = torch.minimum(px1, tx1)
    cy1 = torch.minimum(py1, ty1)
    cx2 = torch.maximum(px2, tx2)
    cy2 = torch.maximum(py2, ty2)
    c_area = torch.clamp(cx2 - cx1, min=0.0) * torch.clamp(cy2 - cy1, min=0.0) + 1e-6

    giou = iou - (c_area - union) / c_area
    return (1.0 - giou).mean()


class SourceAwareMaskedLoss(nn.Module):
    """
    Computes source-aware masked multi-task losses across all 4 Model 3 heads:
      - Masked Focal BCE + Soft Dice per segmentation head
      - Masked FCOS detection loss (Focal cls + GIoU + Centerness) for Ear and Plant
    """

    def __init__(
        self,
        fcos_strides: Tuple[int, ...] = (8, 16, 32),
        fcos_scale_ranges: Tuple[Tuple[float, float], ...] = ((0, 112), (112, 240), (240, 100000)),
        loss_weights: Dict[str, float] | None = None,
        enable_plant_head: bool = False,
    ):
        super().__init__()
        self.fcos_strides = fcos_strides
        self.fcos_scale_ranges = fcos_scale_ranges
        self.enable_plant_head = bool(enable_plant_head)
        self._grid_cache: Dict[Tuple[int, int, int, str, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.weights = loss_weights or {
            "seg_plant_parts": 1.0,
            "seg_ear": 1.5,
            "seg_seed_regions": 2.0,
            "seg_pathology": 1.5,
            "det_ear": 1.5,
            "det_plant": 0.0,
        }

    def _get_grid(self, hl: int, wl: int, stride: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (hl, wl, stride, device.type, device.index if device.index is not None else -1)
        cached = self._grid_cache.get(key)
        if cached is None:
            gy = (torch.arange(hl, device=device, dtype=torch.float32) + 0.5) * stride
            gx = (torch.arange(wl, device=device, dtype=torch.float32) + 0.5) * stride
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            cached = (yy, xx)
            self._grid_cache[key] = cached
        return cached

    def _masked_seg_loss_for_indices(
        self,
        seg_logits: torch.Tensor,
        seg_targets: torch.Tensor,
        seg_valid_mask: torch.Tensor,
        indices: List[int],
    ) -> torch.Tensor:
        """
        Computes FP32 Focal BCE + batch-level Soft Dice strictly over (sample, class) pairs
        where seg_valid_mask[b, c] == 1.
        Indexes ONLY valid (b, k) slices so unannotated channels incur zero FP32 VRAM/compute,
        producing mathematically identical loss and gradients.
        """
        active_indices = [i for i in indices if not (i == 0 and not self.enable_plant_head)]
        if not active_indices:
            return torch.zeros((), device=seg_logits.device, dtype=torch.float32)

        device = seg_logits.device
        active_t = torch.tensor(active_indices, device=device, dtype=torch.long)
        sub_valid = seg_valid_mask[:, active_t]  # [B, K]
        b_idx, local_k = torch.where(sub_valid > 0.5)
        if b_idx.numel() == 0:
            return torch.zeros((), device=device, dtype=torch.float32)

        g_idx = active_t[local_k]
        v_logits = seg_logits[b_idx, g_idx].float()     # [M_valid, H, W]
        v_targets = seg_targets[b_idx, g_idx].float()   # [M_valid, H, W]

        # Single sigmoid reused for both Focal BCE and Soft Dice
        probs = torch.sigmoid(v_logits)
        bce = F.binary_cross_entropy_with_logits(v_logits, v_targets, reduction="none")
        pos_mask = v_targets >= 0.5
        pt = torch.where(pos_mask, probs, 1.0 - probs)
        alpha_t = torch.where(pos_mask, 0.75, 0.25)
        masked_focal = (alpha_t * ((1.0 - pt) ** 2.0) * bce).mean()

        # Batch-level Soft Dice per class k ONLY when class k has positive pixels in valid samples
        gt_sum_m = v_targets.sum(dim=(1, 2))
        prob_sum_m = probs.sum(dim=(1, 2))
        inter_m = (probs * v_targets).sum(dim=(1, 2))

        k_count = len(active_indices)
        gt_sum_k = torch.zeros(k_count, device=device, dtype=torch.float32).index_add_(0, local_k, gt_sum_m)
        prob_sum_k = torch.zeros(k_count, device=device, dtype=torch.float32).index_add_(0, local_k, prob_sum_m)
        inter_k = torch.zeros(k_count, device=device, dtype=torch.float32).index_add_(0, local_k, inter_m)

        has_pos_k = (gt_sum_k > 0.5).float()
        pos_class_denom = has_pos_k.sum()
        if pos_class_denom > 0.5:
            dice_loss_k = 1.0 - (2.0 * inter_k + 1.0) / (prob_sum_k + gt_sum_k + 1.0)
            masked_dice = (dice_loss_k * has_pos_k).sum() / pos_class_denom
        else:
            masked_dice = torch.zeros((), device=device, dtype=torch.float32)

        return masked_focal + masked_dice

    def _masked_fcos_loss(
        self,
        det_outputs: Dict[str, List[torch.Tensor]] | None,
        gt_boxes_list: List[torch.Tensor],
        det_avail: torch.Tensor,
        image_hw: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Computes FP32 FCOS anchor-free detection loss ONLY for samples where det_avail[b] == 1.
        Returns exact 0.0 (without summing FP16 tensors) if det_outputs is None or no samples have det_avail == 1.
        """
        if det_outputs is None:
            return torch.zeros((), device=det_avail.device, dtype=torch.float32)
        device = det_outputs["cls"][0].device
        active_samples = torch.where(det_avail > 0.5)[0]
        if active_samples.numel() == 0:
            return torch.zeros((), device=device, dtype=torch.float32)

        total_cls_loss = torch.zeros((), device=device, dtype=torch.float32)
        total_box_loss = torch.zeros((), device=device, dtype=torch.float32)
        total_ctr_loss = torch.zeros((), device=device, dtype=torch.float32)
        total_bg_ctr_loss = torch.zeros((), device=device, dtype=torch.float32)
        total_bg_levels = 0
        total_pos = 0

        for b_tensor in active_samples:
            b = int(b_tensor.item())
            gt_boxes = gt_boxes_list[b].to(device=device, dtype=torch.float32)

            for lvl_idx, stride in enumerate(self.fcos_strides):
                cls_pred = det_outputs["cls"][lvl_idx][b, 0].float()
                reg_pred = det_outputs["reg"][lvl_idx][b].float()
                ctr_pred = det_outputs["ctr"][lvl_idx][b, 0].float()
                hl, wl = cls_pred.shape
                yy, xx = self._get_grid(hl, wl, stride, device)

                cls_target = torch.zeros_like(cls_pred)
                pos_mask = torch.zeros((hl, wl), device=device, dtype=torch.bool)

                if gt_boxes.numel() > 0:
                    # Compute ltrb distances to all gt_boxes: [H_l, W_l, N_gt]
                    l = xx[..., None] - gt_boxes[:, 0][None, None, :]
                    t = yy[..., None] - gt_boxes[:, 1][None, None, :]
                    r = gt_boxes[:, 2][None, None, :] - xx[..., None]
                    bot = gt_boxes[:, 3][None, None, :] - yy[..., None]
                    ltrb = torch.stack([l, t, r, bot], dim=-1)  # [H_l, W_l, N_gt, 4]

                    inside = ltrb.min(dim=-1).values > 0.0
                    max_dist = ltrb.max(dim=-1).values
                    min_s, max_s = self.fcos_scale_ranges[lvl_idx]
                    in_scale = (max_dist >= min_s) & (max_dist <= max_s)

                    areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
                    valid_mask = inside & in_scale
                    # Pick smallest-area GT box when multiple boxes overlap a grid cell
                    areas_grid = areas[None, None, :].expand(hl, wl, -1).clone()
                    areas_grid[~valid_mask] = 1e12
                    min_area, matched_gt = areas_grid.min(dim=-1)
                    pos_mask = min_area < 1e11

                    if pos_mask.any():
                        py, px = torch.where(pos_mask)
                        gt_idx = matched_gt[py, px]
                        cls_target[py, px] = 1.0

                        tgt_ltrb = ltrb[py, px, gt_idx]  # [P, 4]
                        pred_ltrb = reg_pred[:, py, px].permute(1, 0)  # [P, 4]

                        cx_p = xx[py, px]
                        cy_p = yy[py, px]
                        p_boxes = torch.stack([
                            cx_p - pred_ltrb[:, 0],
                            cy_p - pred_ltrb[:, 1],
                            cx_p + pred_ltrb[:, 2],
                            cy_p + pred_ltrb[:, 3],
                        ], dim=1)
                        t_boxes = gt_boxes[gt_idx]

                        # Centerness target (clamped safely before sqrt)
                        lr_min = torch.minimum(tgt_ltrb[:, 0], tgt_ltrb[:, 2])
                        lr_max = torch.maximum(tgt_ltrb[:, 0], tgt_ltrb[:, 2]) + 1e-6
                        tb_min = torch.minimum(tgt_ltrb[:, 1], tgt_ltrb[:, 3])
                        tb_max = torch.maximum(tgt_ltrb[:, 1], tgt_ltrb[:, 3]) + 1e-6
                        ctr_tgt = torch.sqrt(torch.clamp((lr_min / lr_max) * (tb_min / tb_max), min=0.0, max=1.0))

                        total_box_loss = total_box_loss + giou_loss_aligned(p_boxes, t_boxes) * py.numel()
                        total_ctr_loss = total_ctr_loss + F.binary_cross_entropy_with_logits(
                            ctr_pred[py, px], ctr_tgt, reduction="sum"
                        )
                        total_pos += py.numel()

                # Supervise background centerness toward 0.0 so unsupervised background locations
                # cannot stay near sigmoid(0)=0.5 and promote weak cls predictions
                bg_mask = ~pos_mask
                if bg_mask.any():
                    bg_logits = ctr_pred[bg_mask]
                    total_bg_ctr_loss = total_bg_ctr_loss + F.binary_cross_entropy_with_logits(
                        bg_logits, torch.zeros_like(bg_logits), reduction="mean"
                    )
                    total_bg_levels += 1

                total_cls_loss = total_cls_loss + sigmoid_focal_loss(cls_pred, cls_target, alpha=0.25, gamma=2.0).sum()

        pos_norm = max(1, total_pos)
        cls_term = total_cls_loss / pos_norm
        box_term = total_box_loss / pos_norm if total_pos > 0 else total_box_loss
        ctr_term = (total_ctr_loss / pos_norm if total_pos > 0 else total_ctr_loss) + (
            0.5 * (total_bg_ctr_loss / max(1, total_bg_levels))
        )
        return cls_term + box_term + ctr_term

    def forward(
        self,
        outputs: Dict[str, object],
        targets: Dict[str, object],
        return_dict_tensors: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        seg_logits = outputs["seg_logits"]           # [B, 13, H, W]
        seg_targets = targets["seg_masks"]           # [B, 13, H, W]
        seg_valid = targets["seg_valid_mask"]        # [B, 13]
        det_avail = targets["class_avail_mask"]      # [B, 13]
        image_hw = (seg_logits.shape[2], seg_logits.shape[3])

        # Execute all loss reductions in FP32 regardless of caller autocast context
        with torch.amp.autocast(device_type=seg_logits.device.type, enabled=False):
            loss_pp = self._masked_seg_loss_for_indices(
                seg_logits, seg_targets, seg_valid, HEAD_CLASS_INDICES["plant_parts"]
            )
            loss_ear_seg = self._masked_seg_loss_for_indices(
                seg_logits, seg_targets, seg_valid, HEAD_CLASS_INDICES["ear"]
            )
            loss_seed = self._masked_seg_loss_for_indices(
                seg_logits, seg_targets, seg_valid, HEAD_CLASS_INDICES["seed_regions"]
            )
            loss_path = self._masked_seg_loss_for_indices(
                seg_logits, seg_targets, seg_valid, HEAD_CLASS_INDICES["pathology"]
            )

            loss_ear_det = self._masked_fcos_loss(
                outputs["ear_det"],
                targets["ear_boxes"],
                det_avail[:, 1],
                image_hw,
            )
            loss_plant_det = (
                self._masked_fcos_loss(
                    outputs.get("plant_det"),
                    targets["plant_boxes"],
                    det_avail[:, 0],
                    image_hw,
                )
                if self.enable_plant_head and outputs.get("plant_det") is not None
                else torch.zeros((), device=seg_logits.device, dtype=torch.float32)
            )

            total = (
                self.weights["seg_plant_parts"] * loss_pp
                + self.weights["seg_ear"] * loss_ear_seg
                + self.weights["seg_seed_regions"] * loss_seed
                + self.weights["seg_pathology"] * loss_path
                + self.weights["det_ear"] * loss_ear_det
                + self.weights.get("det_plant", 0.0) * loss_plant_det
            )

        if return_dict_tensors:
            breakdown: Dict[str, Any] = {
                "total": total.detach(),
                "seg_plant_parts": loss_pp.detach(),
                "seg_ear": loss_ear_seg.detach(),
                "seg_seed_regions": loss_seed.detach(),
                "seg_pathology": loss_path.detach(),
                "det_ear": loss_ear_det.detach(),
                "det_plant": loss_plant_det.detach(),
            }
            return total, breakdown

        breakdown = {
            "total": float(total.detach().item()),
            "seg_plant_parts": float(loss_pp.detach().item()),
            "seg_ear": float(loss_ear_seg.detach().item()),
            "seg_seed_regions": float(loss_seed.detach().item()),
            "seg_pathology": float(loss_path.detach().item()),
            "det_ear": float(loss_ear_det.detach().item()),
            "det_plant": float(loss_plant_det.detach().item()),
        }
        return total, breakdown
