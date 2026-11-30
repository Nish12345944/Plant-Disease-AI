"""Pure-PyTorch YOLOX-S Detector and SimOTA Loss for Corn Cob Counting (Model 3.1).

Matches Megvii YOLOX-S parameter names so COCO-pretrained weights in
models/pretrained/yolox_s.pth load cleanly into backbone, FPN, stems,
classification/regression towers, reg_preds, and obj_preds.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, nms

logger = logging.getLogger(__name__)

DEFAULT_COB_TOMATO_CLASSES: Tuple[str, ...] = ("corn_cob", "tomato")
DEFAULT_MULTI_CROP_CLASSES: Tuple[str, ...] = ("corn_cob", "tomato", "apple")


def _get_activation(name: str = "silu") -> nn.Module:
    if name == "silu":
        return nn.SiLU(inplace=True)
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "lrelu":
        return nn.LeakyReLU(0.1, inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


class BaseConv(nn.Module):
    """Conv2d -> BatchNorm2d (eps=1e-3, momentum=0.03) -> SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ksize: int,
        stride: int,
        groups: int = 1,
        bias: bool = False,
        act: str = "silu",
    ) -> None:
        super().__init__()
        pad = (ksize - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=ksize,
            stride=stride,
            padding=pad,
            groups=groups,
            bias=bias,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.03)
        self.act = _get_activation(act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        expansion: float = 0.5,
        act: str = "silu",
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv2 = BaseConv(hidden_channels, out_channels, 3, stride=1, act=act)
        self.use_add = shortcut and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(x))
        return x + y if self.use_add else y


class CSPLayer(nn.Module):
    """CSP Bottleneck with 3 convolutions (matching Megvii CSPLayer keys)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        shortcut: bool = True,
        expansion: float = 0.5,
        act: str = "silu",
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv2 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.conv3 = BaseConv(2 * hidden_channels, out_channels, 1, stride=1, act=act)
        self.m = nn.Sequential(
            *[Bottleneck(hidden_channels, hidden_channels, shortcut, 1.0, act=act) for _ in range(n)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_1 = self.m(self.conv1(x))
        x_2 = self.conv2(x)
        return self.conv3(torch.cat((x_1, x_2), dim=1))


class SPPBottleneck(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: Tuple[int, ...] = (5, 9, 13),
        act: str = "silu",
    ) -> None:
        super().__init__()
        hidden_channels = in_channels // 2
        self.conv1 = BaseConv(in_channels, hidden_channels, 1, stride=1, act=act)
        self.m = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes]
        )
        conv2_channels = hidden_channels * (len(kernel_sizes) + 1)
        self.conv2 = BaseConv(conv2_channels, out_channels, 1, stride=1, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = torch.cat([x] + [m(x) for m in self.m], dim=1)
        return self.conv2(x)


class Focus(nn.Module):
    """Focus width-and-height slicing into channel dimension."""

    def __init__(self, in_channels: int, out_channels: int, ksize: int = 3, stride: int = 1, act: str = "silu") -> None:
        super().__init__()
        self.conv = BaseConv(in_channels * 4, out_channels, ksize, stride, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patch_top_left = x[..., 0::2, 0::2]
        patch_top_right = x[..., 0::2, 1::2]
        patch_bot_left = x[..., 1::2, 0::2]
        patch_bot_right = x[..., 1::2, 1::2]
        cat = torch.cat((patch_top_left, patch_bot_left, patch_top_right, patch_bot_right), dim=1)
        return self.conv(cat)


class CSPDarknet(nn.Module):
    def __init__(self, dep_mul: float = 0.33, wid_mul: float = 0.50, act: str = "silu") -> None:
        super().__init__()
        base_channels = int(wid_mul * 64)  # 32 for YOLOX-S
        base_depth = max(round(dep_mul * 3), 1)  # 1 for YOLOX-S

        self.stem = Focus(3, base_channels, ksize=3, act=act)
        self.dark2 = nn.Sequential(
            BaseConv(base_channels, base_channels * 2, 3, 2, act=act),
            CSPLayer(base_channels * 2, base_channels * 2, n=base_depth, act=act),
        )
        self.dark3 = nn.Sequential(
            BaseConv(base_channels * 2, base_channels * 4, 3, 2, act=act),
            CSPLayer(base_channels * 4, base_channels * 4, n=base_depth * 3, act=act),
        )
        self.dark4 = nn.Sequential(
            BaseConv(base_channels * 4, base_channels * 8, 3, 2, act=act),
            CSPLayer(base_channels * 8, base_channels * 8, n=base_depth * 3, act=act),
        )
        self.dark5 = nn.Sequential(
            BaseConv(base_channels * 8, base_channels * 16, 3, 2, act=act),
            SPPBottleneck(base_channels * 16, base_channels * 16, act=act),
            CSPLayer(base_channels * 16, base_channels * 16, n=base_depth, shortcut=False, act=act),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.dark2(x)
        x3 = self.dark3(x)
        x4 = self.dark4(x3)
        x5 = self.dark5(x4)
        return x3, x4, x5


class YOLOPAFPN(nn.Module):
    """YOLOX PAFPN neck matching Megvii backbone.* parameter hierarchy."""

    def __init__(
        self,
        depth: float = 0.33,
        width: float = 0.50,
        in_channels: Sequence[int] = (256, 512, 1024),
        act: str = "silu",
    ) -> None:
        super().__init__()
        self.backbone = CSPDarknet(dep_mul=depth, wid_mul=width, act=act)
        c3, c4, c5 = [int(c * width) for c in in_channels]
        n_bottlenecks = max(round(3 * depth), 1)

        self.lateral_conv0 = BaseConv(c5, c4, 1, 1, act=act)
        self.C3_p4 = CSPLayer(2 * c4, c4, n_bottlenecks, shortcut=False, act=act)

        self.reduce_conv1 = BaseConv(c4, c3, 1, 1, act=act)
        self.C3_p3 = CSPLayer(2 * c3, c3, n_bottlenecks, shortcut=False, act=act)

        self.bu_conv2 = BaseConv(c3, c3, 3, 2, act=act)
        self.C3_n3 = CSPLayer(2 * c3, c4, n_bottlenecks, shortcut=False, act=act)

        self.bu_conv1 = BaseConv(c4, c4, 3, 2, act=act)
        self.C3_n4 = CSPLayer(2 * c4, c5, n_bottlenecks, shortcut=False, act=act)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x3, x4, x5 = self.backbone(x)

        fpn_out0 = self.lateral_conv0(x5)
        f_out0 = F.interpolate(fpn_out0, size=x4.shape[-2:], mode="nearest")
        f_out0 = torch.cat([f_out0, x4], dim=1)
        f_out0 = self.C3_p4(f_out0)

        fpn_out1 = self.reduce_conv1(f_out0)
        f_out1 = F.interpolate(fpn_out1, size=x3.shape[-2:], mode="nearest")
        f_out1 = torch.cat([f_out1, x3], dim=1)
        pan_out2 = self.C3_p3(f_out1)

        p_out1 = self.bu_conv2(pan_out2)
        p_out1 = torch.cat([p_out1, fpn_out1], dim=1)
        pan_out1 = self.C3_n3(p_out1)

        p_out0 = self.bu_conv1(pan_out1)
        p_out0 = torch.cat([p_out0, fpn_out0], dim=1)
        pan_out0 = self.C3_n4(p_out0)

        return pan_out2, pan_out1, pan_out0


class YOLOXHead(nn.Module):
    """Decoupled anchor-free YOLOX detection head (strides [8, 16, 32])."""

    def __init__(
        self,
        num_classes: int = 1,
        width: float = 0.50,
        strides: Tuple[int, ...] = (8, 16, 32),
        in_channels: Sequence[int] = (256, 512, 1024),
        act: str = "silu",
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = strides
        self.stems = nn.ModuleList()
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()

        mid_c = int(256 * width)  # 128 for YOLOX-S
        for c in in_channels:
            in_c = int(c * width)
            self.stems.append(BaseConv(in_c, mid_c, ksize=1, stride=1, act=act))
            self.cls_convs.append(
                nn.Sequential(
                    BaseConv(mid_c, mid_c, ksize=3, stride=1, act=act),
                    BaseConv(mid_c, mid_c, ksize=3, stride=1, act=act),
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    BaseConv(mid_c, mid_c, ksize=3, stride=1, act=act),
                    BaseConv(mid_c, mid_c, ksize=3, stride=1, act=act),
                )
            )
            self.cls_preds.append(nn.Conv2d(mid_c, num_classes, kernel_size=1, stride=1, padding=0))
            self.reg_preds.append(nn.Conv2d(mid_c, 4, kernel_size=1, stride=1, padding=0))
            self.obj_preds.append(nn.Conv2d(mid_c, 1, kernel_size=1, stride=1, padding=0))

        self.initialize_biases(prior_prob=1e-2)

    def initialize_biases(self, prior_prob: float = 1e-2) -> None:
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        for conv in self.cls_preds:
            b = conv.bias.view(1, -1)
            b.data.fill_(bias_val)
            conv.bias = nn.Parameter(b.view(-1), requires_grad=True)
        for conv in self.obj_preds:
            b = conv.bias.view(1, -1)
            b.data.fill_(bias_val)
            conv.bias = nn.Parameter(b.view(-1), requires_grad=True)

    def forward(
        self, feats: Sequence[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        cls_outs: List[torch.Tensor] = []
        reg_outs: List[torch.Tensor] = []
        obj_outs: List[torch.Tensor] = []
        for idx, x in enumerate(feats):
            stem = self.stems[idx](x)
            cls_feat = self.cls_convs[idx](stem)
            reg_feat = self.reg_convs[idx](stem)
            cls_outs.append(self.cls_preds[idx](cls_feat))
            reg_outs.append(self.reg_preds[idx](reg_feat))
            obj_outs.append(self.obj_preds[idx](reg_feat))
        return cls_outs, reg_outs, obj_outs


class YOLOXCobDetector(nn.Module):
    """YOLOX-S detector supporting 1-class (corn_cob) or multi-class (corn_cob + tomato + apple) counting."""

    def __init__(self, num_classes: int = 1, depth: float = 0.33, width: float = 0.50) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = (8, 16, 32)
        self.backbone = YOLOPAFPN(depth=depth, width=width)
        self.head = YOLOXHead(num_classes=num_classes, width=width, strides=self.strides)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        feats = self.backbone(x)
        return self.head(feats)


def build_yolox_s_cob(num_classes: int = 1) -> YOLOXCobDetector:
    return YOLOXCobDetector(num_classes=num_classes, depth=0.33, width=0.50)


def load_yolox_coco_weights(
    model: YOLOXCobDetector,
    ckpt_path: str | Path,
    skip_cls_head_on_mismatch: bool = True,
) -> Dict[str, Any]:
    """Load YOLOX-S pretrained weights (COCO yolox_s.pth or Model 3.1 best_model.pt) into backbone/neck/head."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        state = ckpt.get("model_state", ckpt.get("model", ckpt))
    else:
        state = ckpt
    model_state = model.state_dict()
    matched: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []

    for k, v in state.items():
        if k in model_state and model_state[k].shape == v.shape:
            matched[k] = v
        else:
            if skip_cls_head_on_mismatch or "cls_preds" not in k:
                skipped.append(k)

    model.load_state_dict(matched, strict=False)
    logger.info(
        f"Loaded YOLOX pretrained weights from {Path(ckpt_path).name}: "
        f"matched={len(matched)}/{len(model_state)} tensors, skipped={len(skipped)} ({skipped[:6]})"
    )
    return {
        "matched_tensors": len(matched),
        "total_model_tensors": len(model_state),
        "skipped_keys": skipped,
    }


load_yolox_pretrained_weights = load_yolox_coco_weights


def _build_grid_and_strides(
    feat_shapes: Sequence[Tuple[int, int]],
    strides: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    grids = []
    expanded_strides = []
    for (fh, fw), st in zip(feat_shapes, strides):
        yv, xv = torch.meshgrid(
            torch.arange(fh, device=device, dtype=dtype),
            torch.arange(fw, device=device, dtype=dtype),
            indexing="ij",
        )
        grid = torch.stack((xv, yv), dim=-1).reshape(-1, 2)
        grids.append(grid)
        expanded_strides.append(torch.full((fh * fw, 1), float(st), device=device, dtype=dtype))
    return torch.cat(grids, dim=0), torch.cat(expanded_strides, dim=0)


def _decode_raw_boxes(
    reg_flat: torch.Tensor,
    grids: torch.Tensor,
    strides: torch.Tensor,
) -> torch.Tensor:
    """Decode [tx, ty, tw, th] -> [xmin, ymin, xmax, ymax] in input pixel coords."""
    cx = (grids[..., 0] + reg_flat[..., 0]) * strides[..., 0]
    cy = (grids[..., 1] + reg_flat[..., 1]) * strides[..., 0]
    bw = torch.exp(reg_flat[..., 2].clamp(-10.0, 10.0)) * strides[..., 0]
    bh = torch.exp(reg_flat[..., 3].clamp(-10.0, 10.0)) * strides[..., 0]
    x1 = cx - 0.5 * bw
    y1 = cy - 0.5 * bh
    x2 = cx + 0.5 * bw
    y2 = cy + 0.5 * bh
    return torch.stack((x1, y1, x2, y2), dim=-1)


def _pairwise_giou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute pairwise IoU and GIoU between boxes_a [N, 4] and boxes_b [M, 4] (xyxy)."""
    x1 = torch.max(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = torch.max(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = torch.min(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = torch.min(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0.0) * (boxes_a[:, 3] - boxes_a[:, 1]).clamp(min=0.0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0.0) * (boxes_b[:, 3] - boxes_b[:, 1]).clamp(min=0.0)
    union = (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-7)
    iou = inter / union

    cx1 = torch.min(boxes_a[:, None, 0], boxes_b[None, :, 0])
    cy1 = torch.min(boxes_a[:, None, 1], boxes_b[None, :, 1])
    cx2 = torch.max(boxes_a[:, None, 2], boxes_b[None, :, 2])
    cy2 = torch.max(boxes_a[:, None, 3], boxes_b[None, :, 3])
    c_area = ((cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0)).clamp(min=1e-7)
    giou = iou - (c_area - union) / c_area
    return iou, giou


def _elementwise_giou(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor) -> torch.Tensor:
    """Compute elementwise GIoU between paired [K, 4] boxes (xyxy)."""
    x1 = torch.max(pred_boxes[:, 0], gt_boxes[:, 0])
    y1 = torch.max(pred_boxes[:, 1], gt_boxes[:, 1])
    x2 = torch.min(pred_boxes[:, 2], gt_boxes[:, 2])
    y2 = torch.min(pred_boxes[:, 3], gt_boxes[:, 3])
    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)

    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0.0) * (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0.0)
    area_g = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=0.0) * (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=0.0)
    union = (area_p + area_g - inter).clamp(min=1e-7)
    iou = inter / union

    cx1 = torch.min(pred_boxes[:, 0], gt_boxes[:, 0])
    cy1 = torch.min(pred_boxes[:, 1], gt_boxes[:, 1])
    cx2 = torch.max(pred_boxes[:, 2], gt_boxes[:, 2])
    cy2 = torch.max(pred_boxes[:, 3], gt_boxes[:, 3])
    c_area = ((cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0)).clamp(min=1e-7)
    return iou - (c_area - union) / c_area


@torch.no_grad()
def _simota_assign(
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    pred_boxes: torch.Tensor,
    cls_logits: torch.Tensor,
    obj_logits: torch.Tensor,
    grids: torch.Tensor,
    strides: torch.Tensor,
    num_classes: int,
    center_radius: float = 1.7,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamic SimOTA positive anchor assignment for one image."""
    num_gt = gt_boxes.shape[0]
    num_anchors = grids.shape[0]
    if num_gt == 0:
        return (
            torch.zeros(num_anchors, dtype=torch.bool, device=grids.device),
            torch.zeros((0, num_classes), dtype=torch.float32, device=grids.device),
            torch.zeros((0, 4), dtype=torch.float32, device=grids.device),
            torch.zeros((0,), dtype=torch.float32, device=grids.device),
        )

    anchor_cx = (grids[:, 0] + 0.5) * strides[:, 0]
    anchor_cy = (grids[:, 1] + 0.5) * strides[:, 0]

    # Check anchors inside GT box OR within center_radius*stride of GT center
    in_box_l = anchor_cx[None, :] - gt_boxes[:, 0:1]
    in_box_r = gt_boxes[:, 2:3] - anchor_cx[None, :]
    in_box_t = anchor_cy[None, :] - gt_boxes[:, 1:2]
    in_box_b = gt_boxes[:, 3:4] - anchor_cy[None, :]
    is_in_boxes = torch.min(torch.stack((in_box_l, in_box_r, in_box_t, in_box_b), dim=-1), dim=-1)[0] > 0.0

    gt_cx = 0.5 * (gt_boxes[:, 0] + gt_boxes[:, 2])
    gt_cy = 0.5 * (gt_boxes[:, 1] + gt_boxes[:, 3])
    rad_x = center_radius * strides[:, 0][None, :]
    in_ctr = (torch.abs(anchor_cx[None, :] - gt_cx[:, None]) < rad_x) & (
        torch.abs(anchor_cy[None, :] - gt_cy[:, None]) < rad_x
    )

    is_in_all = is_in_boxes | in_ctr
    cand_mask = is_in_all.any(dim=0)
    cand_indices = torch.nonzero(cand_mask, as_tuple=False).squeeze(1)

    if cand_indices.numel() == 0:
        # Fallback: nearest anchor to each GT center
        dist = (anchor_cx[None, :] - gt_cx[:, None]) ** 2 + (anchor_cy[None, :] - gt_cy[:, None]) ** 2
        best_idx = torch.argmin(dist, dim=1)
        fg_mask = torch.zeros(num_anchors, dtype=torch.bool, device=grids.device)
        fg_mask[best_idx] = True
        matched_gt_idx = torch.arange(num_gt, device=grids.device)
        if best_idx.unique().numel() < num_gt:
            fg_idx = torch.nonzero(fg_mask, as_tuple=False).squeeze(1)
            fg_cx = anchor_cx[fg_idx]
            fg_cy = anchor_cy[fg_idx]
            d2 = (fg_cx[None, :] - gt_cx[:, None]) ** 2 + (fg_cy[None, :] - gt_cy[:, None]) ** 2
            matched_gt_idx = torch.argmin(d2, dim=0)
        fg_cls = F.one_hot(gt_labels[matched_gt_idx], num_classes=num_classes).float()
        return fg_mask, fg_cls, gt_boxes[matched_gt_idx], torch.ones_like(matched_gt_idx, dtype=torch.float32)

    cand_pred_boxes = pred_boxes[cand_indices]
    cand_cls_logits = cls_logits[cand_indices]
    cand_obj_logits = obj_logits[cand_indices]
    pair_wise_ious, _ = _pairwise_giou(gt_boxes, cand_pred_boxes)

    # Classification cost with combined score (binary log loss, autocast-safe)
    cls_prob = torch.sigmoid(cand_cls_logits) * torch.sigmoid(cand_obj_logits)
    gt_cls_onehot = F.one_hot(gt_labels, num_classes=num_classes).float()[:, None, :].expand(-1, cand_indices.numel(), -1)
    cls_prob_exp = cls_prob[None, :, :].expand(num_gt, -1, -1).clamp(1e-6, 1.0 - 1e-6)
    cls_cost = -(
        gt_cls_onehot * torch.log(cls_prob_exp)
        + (1.0 - gt_cls_onehot) * torch.log(1.0 - cls_prob_exp)
    ).sum(dim=-1)

    iou_cost = -torch.log(pair_wise_ious.clamp(min=1e-8))
    both_in = is_in_boxes[:, cand_indices] & in_ctr[:, cand_indices]
    cost = cls_cost + 3.0 * iou_cost + 100000.0 * (~both_in).float()

    # Dynamic k per GT using top-10 IoUs
    n_cand = cand_indices.numel()
    topk = min(10, n_cand)
    topk_ious, _ = torch.topk(pair_wise_ious, topk, dim=1)
    dynamic_ks = torch.clamp(topk_ious.sum(dim=1).int(), min=1)

    matching_matrix = torch.zeros((num_gt, n_cand), dtype=torch.long, device=grids.device)
    for gt_i in range(num_gt):
        k = int(dynamic_ks[gt_i].item())
        _, pos_idx = torch.topk(cost[gt_i], k=min(k, n_cand), largest=False)
        matching_matrix[gt_i, pos_idx] = 1

    # Resolve anchors matched to >1 GT by keeping lowest cost GT
    anchor_match_counts = matching_matrix.sum(dim=0)
    if (anchor_match_counts > 1).any():
        multi_cols = torch.nonzero(anchor_match_counts > 1, as_tuple=False).squeeze(1)
        best_gt_for_col = torch.argmin(cost[:, multi_cols], dim=0)
        matching_matrix[:, multi_cols] = 0
        matching_matrix[best_gt_for_col, multi_cols] = 1

    fg_in_cand = matching_matrix.sum(dim=0) > 0
    fg_mask = torch.zeros(num_anchors, dtype=torch.bool, device=grids.device)
    fg_mask[cand_indices[fg_in_cand]] = True

    matched_gt_indices = matching_matrix[:, fg_in_cand].argmax(dim=0)
    matched_ious = (pair_wise_ious[:, fg_in_cand] * matching_matrix[:, fg_in_cand]).sum(dim=0)

    fg_cls = F.one_hot(gt_labels[matched_gt_indices], num_classes=num_classes).float() * matched_ious.unsqueeze(-1)
    return fg_mask, fg_cls, gt_boxes[matched_gt_indices], matched_ious


def compute_yolox_loss(
    outputs: Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]],
    targets_boxes: List[torch.Tensor],
    targets_labels: List[torch.Tensor],
    strides: Tuple[int, ...] = (8, 16, 32),
    use_l1: bool = False,
    class_weights: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute YOLOX-S detection loss in FP32 with SimOTA matching and optional class balancing."""
    cls_outs, reg_outs, obj_outs = outputs
    bs = cls_outs[0].shape[0]
    device = cls_outs[0].device
    num_classes = cls_outs[0].shape[1]

    feat_shapes = [(c.shape[2], c.shape[3]) for c in cls_outs]
    grids, expanded_strides = _build_grid_and_strides(feat_shapes, strides, device=device, dtype=torch.float32)

    cls_cat = torch.cat([c.float().flatten(2).permute(0, 2, 1) for c in cls_outs], dim=1)
    reg_cat = torch.cat([r.float().flatten(2).permute(0, 2, 1) for r in reg_outs], dim=1)
    obj_cat = torch.cat([o.float().flatten(2).permute(0, 2, 1) for o in obj_outs], dim=1)

    pred_boxes_all = _decode_raw_boxes(reg_cat, grids.unsqueeze(0), expanded_strides.unsqueeze(0))

    cls_targets: List[torch.Tensor] = []
    reg_targets: List[torch.Tensor] = []
    obj_targets: List[torch.Tensor] = []
    fg_masks: List[torch.Tensor] = []
    num_fg = 0

    for b in range(bs):
        gt_b = targets_boxes[b].to(device=device, dtype=torch.float32)
        gt_l = targets_labels[b].to(device=device, dtype=torch.long)
        fg_mask, fg_cls, matched_gt_b, _ = _simota_assign(
            gt_boxes=gt_b,
            gt_labels=gt_l,
            pred_boxes=pred_boxes_all[b].detach(),
            cls_logits=cls_cat[b].detach(),
            obj_logits=obj_cat[b].detach(),
            grids=grids,
            strides=expanded_strides,
            num_classes=num_classes,
        )
        num_fg += int(fg_mask.sum().item())
        fg_masks.append(fg_mask)
        obj_targets.append(fg_mask.float().unsqueeze(-1))
        if fg_mask.any():
            cls_targets.append(fg_cls)
            reg_targets.append(matched_gt_b)

    num_fg_denom = max(float(num_fg), 1.0)
    obj_t_cat = torch.cat(obj_targets, dim=0)
    fg_m_cat = torch.cat(fg_masks, dim=0)

    obj_loss = F.binary_cross_entropy_with_logits(
        obj_cat.reshape(-1, 1), obj_t_cat, reduction="sum"
    ) / num_fg_denom

    if num_fg > 0:
        reg_t_cat = torch.cat(reg_targets, dim=0)
        cls_t_cat = torch.cat(cls_targets, dim=0)
        fg_pred_boxes = pred_boxes_all.reshape(-1, 4)[fg_m_cat]
        fg_cls_preds = cls_cat.reshape(-1, num_classes)[fg_m_cat]

        giou = _elementwise_giou(fg_pred_boxes, reg_t_cat)
        iou_loss = (1.0 - giou).sum() / num_fg_denom
        cls_elem = F.binary_cross_entropy_with_logits(
            fg_cls_preds, cls_t_cat, reduction="none"
        )
        if class_weights is not None and num_classes > 1:
            cw = class_weights.to(device=device, dtype=torch.float32).view(1, num_classes)
            # Upweight foreground anchors belonging to minority class
            fg_cls_idx = cls_t_cat.argmax(dim=-1)
            anchor_w = cw[0, fg_cls_idx].unsqueeze(-1)
            cls_loss = (cls_elem * anchor_w).sum() / num_fg_denom
        else:
            cls_loss = cls_elem.sum() / num_fg_denom

        if use_l1:
            fg_reg_raw = reg_cat.reshape(-1, 4)[fg_m_cat]
            fg_grids = grids.unsqueeze(0).expand(bs, -1, -1).reshape(-1, 2)[fg_m_cat]
            fg_strides = expanded_strides.unsqueeze(0).expand(bs, -1, -1).reshape(-1, 1)[fg_m_cat]
            gt_cx = 0.5 * (reg_t_cat[:, 0] + reg_t_cat[:, 2]) / fg_strides[:, 0] - fg_grids[:, 0]
            gt_cy = 0.5 * (reg_t_cat[:, 1] + reg_t_cat[:, 3]) / fg_strides[:, 0] - fg_grids[:, 1]
            gt_w = torch.log(((reg_t_cat[:, 2] - reg_t_cat[:, 0]) / fg_strides[:, 0]).clamp(min=1e-4))
            gt_h = torch.log(((reg_t_cat[:, 3] - reg_t_cat[:, 1]) / fg_strides[:, 0]).clamp(min=1e-4))
            gt_raw = torch.stack((gt_cx, gt_cy, gt_w, gt_h), dim=-1)
            l1_loss = F.l1_loss(fg_reg_raw, gt_raw, reduction="sum") / num_fg_denom
        else:
            l1_loss = torch.zeros((), device=device, dtype=torch.float32)
    else:
        iou_loss = torch.zeros((), device=device, dtype=torch.float32)
        cls_loss = torch.zeros((), device=device, dtype=torch.float32)
        l1_loss = torch.zeros((), device=device, dtype=torch.float32)

    total = 5.0 * iou_loss + obj_loss + cls_loss + l1_loss
    return {
        "total_loss": total,
        "iou_loss": iou_loss.detach(),
        "obj_loss": obj_loss.detach(),
        "cls_loss": cls_loss.detach(),
        "l1_loss": l1_loss.detach(),
        "num_fg": torch.tensor(num_fg, device=device),
    }


@torch.no_grad()
def decode_yolox_outputs(
    outputs: Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]],
    conf_thresh: float = 0.45,
    nms_iou: float = 0.45,
    strides: Sequence[int] = (8, 16, 32),
    max_dets: int = 100,
    orig_hw: Optional[Tuple[int, int]] = None,
    letterbox_scale: Optional[float] = None,
    letterbox_pad: Optional[Tuple[int, int]] = None,
) -> List[Dict[str, Any]]:
    """Decode raw YOLOX-S batch predictions with confidence filtering and NMS."""
    cls_outs, reg_outs, obj_outs = outputs
    bs = cls_outs[0].shape[0]
    device = cls_outs[0].device
    feat_shapes = [(c.shape[2], c.shape[3]) for c in cls_outs]
    grids, expanded_strides = _build_grid_and_strides(feat_shapes, strides, device=device, dtype=torch.float32)

    cls_cat = torch.cat([torch.sigmoid(c.float()).flatten(2).permute(0, 2, 1) for c in cls_outs], dim=1)
    obj_cat = torch.cat([torch.sigmoid(o.float()).flatten(2).permute(0, 2, 1) for o in obj_outs], dim=1)
    reg_cat = torch.cat([r.float().flatten(2).permute(0, 2, 1) for r in reg_outs], dim=1)

    boxes_all = _decode_raw_boxes(reg_cat, grids.unsqueeze(0), expanded_strides.unsqueeze(0))
    results: List[Dict[str, Any]] = []

    for b in range(bs):
        cls_conf, cls_pred = torch.max(cls_cat[b], dim=-1)
        scores = obj_cat[b, :, 0] * cls_conf
        keep = scores >= float(conf_thresh)
        if not keep.any():
            results.append({"boxes": [], "scores": [], "labels": []})
            continue

        b_boxes = boxes_all[b, keep]
        b_scores = scores[keep]
        b_labels = cls_pred[keep]

        # Pre-NMS top-k cap
        if b_scores.numel() > 400:
            top_idx = torch.topk(b_scores, 400).indices
            b_boxes = b_boxes[top_idx]
            b_scores = b_scores[top_idx]
            b_labels = b_labels[top_idx]

        nms_keep = nms(b_boxes, b_scores, float(nms_iou))[:max_dets]
        b_boxes = b_boxes[nms_keep].cpu()
        b_scores = b_scores[nms_keep].cpu()
        b_labels = b_labels[nms_keep].cpu()

        # Map from letterbox coords to original image pixel coords if specified
        if orig_hw is not None and letterbox_scale is not None:
            oh, ow = orig_hw
            px, py = letterbox_pad if letterbox_pad is not None else (0, 0)
            b_boxes[:, [0, 2]] = (b_boxes[:, [0, 2]] - float(px)) / float(letterbox_scale)
            b_boxes[:, [1, 3]] = (b_boxes[:, [1, 3]] - float(py)) / float(letterbox_scale)
            b_boxes[:, [0, 2]] = b_boxes[:, [0, 2]].clamp(0.0, float(ow))
            b_boxes[:, [1, 3]] = b_boxes[:, [1, 3]].clamp(0.0, float(oh))

        results.append({
            "boxes": b_boxes.tolist(),
            "scores": [float(s) for s in b_scores.tolist()],
            "labels": [int(l) for l in b_labels.tolist()],
        })
    return results


def merge_multiscale_detections(
    per_scale_results: Sequence[Dict[str, Any]],
    merge_iou: float = 0.45,
    max_dets: int = 120,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Merge detections across multiple input scales/tiles via class-aware NMS & containment filtering."""
    all_boxes: List[List[float]] = []
    all_scores: List[float] = []
    all_labels: List[int] = []
    for res in per_scale_results:
        boxes = res.get("boxes") or []
        scores = res.get("scores") or []
        labels = res.get("labels") or [0] * len(boxes)
        for bx, sc, lb in zip(boxes, scores, labels):
            if (bx[2] - bx[0]) > 2.0 and (bx[3] - bx[1]) > 2.0:
                all_boxes.append([float(v) for v in bx])
                all_scores.append(float(sc))
                all_labels.append(int(lb))

    if not all_boxes:
        return {"boxes": [], "scores": [], "labels": []}

    t_boxes = torch.tensor(all_boxes, dtype=torch.float32)
    t_scores = torch.tensor(all_scores, dtype=torch.float32)
    t_labels = torch.tensor(all_labels, dtype=torch.long)

    def _cls_name(cid: int) -> str:
        names = class_names if class_names is not None else DEFAULT_MULTI_CROP_CLASSES
        if 0 <= cid < len(names):
            return str(names[cid])
        return "corn_cob"

    # Tighter IoU NMS for clustered round fruits (0.38) vs corn_cob (merge_iou, default 0.45)
    kept_indices: List[int] = []
    for cid_t in torch.unique(t_labels):
        cid = int(cid_t.item())
        mask = t_labels == cid
        idxs = torch.nonzero(mask, as_tuple=False).squeeze(1)
        cname = _cls_name(cid)
        iou_thr = min(float(merge_iou), 0.38) if cname in ("tomato", "apple") else float(merge_iou)
        c_keep = nms(t_boxes[idxs], t_scores[idxs], iou_thr)
        kept_indices.extend(idxs[c_keep].tolist())

    kept_indices.sort(key=lambda k: float(t_scores[k].item()), reverse=True)
    kept_indices = kept_indices[:max_dets]
    kept_boxes = [t_boxes[k].tolist() for k in kept_indices]
    kept_scores = [float(t_scores[k].item()) for k in kept_indices]
    kept_labels = [int(t_labels[k].item()) for k in kept_indices]

    # Suppress lower-scoring same-class nested/tile-edge fragments & composite union halos
    final_idx: List[int] = []
    for i, bi in enumerate(kept_boxes):
        xi1, yi1, xi2, yi2 = bi
        li = kept_labels[i]
        cname = _cls_name(li)
        area_i = max(1.0, (xi2 - xi1) * (yi2 - yi1))
        is_duplicate_subpart = False
        contained_higher = 0
        for j in final_idx:
            if kept_labels[j] != li:
                continue
            bj = kept_boxes[j]
            area_j = max(1.0, (bj[2] - bj[0]) * (bj[3] - bj[1]))
            ix1 = max(xi1, bj[0])
            iy1 = max(yi1, bj[1])
            ix2 = min(xi2, bj[2])
            iy2 = min(yi2, bj[3])
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                min_area = min(area_i, area_j)
                max_area = max(area_i, area_j)
                ioa_min = inter / min_area
                conf_small_leq_large = (
                    (kept_scores[i] <= kept_scores[j]) if area_i <= area_j else (kept_scores[j] <= kept_scores[i])
                )
                if cname in ("tomato", "apple"):
                    # Eliminate partial tile-crop & overlapping nested duplicates on clustered fruits
                    if ioa_min >= 0.65 and conf_small_leq_large:
                        is_duplicate_subpart = True
                        break
                else:
                    # Only treat corn_cob overlap as nested subpart when < 40% of enclosing box area
                    if ioa_min >= 0.72 and (min_area / max_area) < 0.40:
                        is_duplicate_subpart = True
                        break
                if (inter / area_j) >= 0.55 and (area_j / area_i) < 0.45:
                    contained_higher += 1
        if is_duplicate_subpart or contained_higher >= 2:
            continue
        final_idx.append(i)

    return {
        "boxes": [kept_boxes[i] for i in final_idx],
        "scores": [kept_scores[i] for i in final_idx],
        "labels": [kept_labels[i] for i in final_idx],
    }
