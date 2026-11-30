"""Train, validate, tune, and evaluate Model 3.1 (YOLOX-S Corn Cob Detector).

Hardware target: NVIDIA RTX 3050 Laptop GPU (4 GB VRAM), 16 GB system RAM.
Dataset: corn_phenotyping/datasets/processed/corn_cob_detection_v1/
Pretrained backbone/neck: models/pretrained/yolox_s.pth
Outputs: models/model3_1_corn_cob_detection/
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.ops import batched_nms, box_iou

from corn_phenotyping.detection.yolox_cob import (
    DEFAULT_COB_TOMATO_CLASSES,
    DEFAULT_MULTI_CROP_CLASSES,
    YOLOXCobDetector,
    build_yolox_s_cob,
    compute_yolox_loss,
    decode_yolox_outputs,
    load_yolox_coco_weights,
)

ROOT = Path(r"c:\Users\vyasn\OneDrive\Desktop\Disease_prediction")
DATASET_DIR = ROOT / "corn_phenotyping" / "datasets" / "processed" / "corn_tomato_apple_detection_v1"
PRETRAINED_PATH = ROOT / "models" / "model3_1_corn_cob_detection" / "best_model.pt"
OUT_DIR = ROOT / "models" / "model3_1_corn_cob_detection" / "v4_corn_tomato_apple_run"


def letterbox_bgr(
    img: np.ndarray,
    boxes_xyxy: np.ndarray,
    target_size: int = 640,
    pad_val: int = 114,
) -> Tuple[np.ndarray, np.ndarray, float, Tuple[int, int]]:
    """Resize preserving aspect ratio with symmetric padding to (target_size, target_size)."""
    h, w = img.shape[:2]
    scale = min(target_size / h, target_size / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), pad_val, dtype=np.uint8)
    px = (target_size - nw) // 2
    py = (target_size - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized

    if boxes_xyxy.shape[0] > 0:
        out_boxes = boxes_xyxy.copy().astype(np.float32)
        out_boxes[:, [0, 2]] = out_boxes[:, [0, 2]] * scale + px
        out_boxes[:, [1, 3]] = out_boxes[:, [1, 3]] * scale + py
        out_boxes[:, [0, 2]] = np.clip(out_boxes[:, [0, 2]], 0.0, float(target_size))
        out_boxes[:, [1, 3]] = np.clip(out_boxes[:, [1, 3]], 0.0, float(target_size))
    else:
        out_boxes = np.zeros((0, 4), dtype=np.float32)
    return canvas, out_boxes, float(scale), (int(px), int(py))


def augment_hsv(img: np.ndarray, hgain: float = 0.015, sgain: float = 0.45, vgain: float = 0.35) -> np.ndarray:
    r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1.0
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=np.int16)
    lut_hue = ((x * r[0]) % 180).astype(np.uint8)
    lut_sat = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_val = np.clip(x * r[2], 0, 255).astype(np.uint8)
    hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def random_affine_boxes(
    img: np.ndarray,
    boxes: np.ndarray,
    target_size: int = 640,
    degrees: float = 35.0,
    translate: float = 0.08,
    scale_range: Tuple[float, float] = (0.72, 1.28),
    labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    h, w = img.shape[:2]
    center = np.eye(3, dtype=np.float32)
    center[0, 2] = -w / 2.0
    center[1, 2] = -h / 2.0

    ang = random.uniform(-degrees, degrees)
    sc = random.uniform(scale_range[0], scale_range[1])
    rot = np.eye(3, dtype=np.float32)
    rot[:2] = cv2.getRotationMatrix2D((0.0, 0.0), ang, sc)

    trans = np.eye(3, dtype=np.float32)
    trans[0, 2] = target_size / 2.0 + random.uniform(-translate, translate) * target_size
    trans[1, 2] = target_size / 2.0 + random.uniform(-translate, translate) * target_size

    M = trans @ rot @ center
    warped = cv2.warpAffine(img, M[:2], dsize=(target_size, target_size), borderValue=(114, 114, 114))

    if boxes.shape[0] == 0:
        empty_l = np.zeros((0,), dtype=np.int64) if labels is not None else None
        return warped, np.zeros((0, 4), dtype=np.float32), empty_l

    n = boxes.shape[0]
    xy = np.ones((n * 4, 3), dtype=np.float32)
    xy[:, :2] = boxes[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(n * 4, 2)
    xy = (xy @ M.T)[:, :2].reshape(n, 4, 2)
    x_coords = xy[:, :, 0]
    y_coords = xy[:, :, 1]
    new_boxes = np.stack((x_coords.min(1), y_coords.min(1), x_coords.max(1), y_coords.max(1)), axis=1)
    new_boxes[:, [0, 2]] = np.clip(new_boxes[:, [0, 2]], 0.0, float(target_size))
    new_boxes[:, [1, 3]] = np.clip(new_boxes[:, [1, 3]], 0.0, float(target_size))

    # Filter collapsed/tiny boxes after clipping
    orig_area = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) * (sc * sc)
    bw = new_boxes[:, 2] - new_boxes[:, 0]
    bh = new_boxes[:, 3] - new_boxes[:, 1]
    new_area = bw * bh
    valid = (bw >= 6.0) & (bh >= 6.0) & (new_area / np.maximum(1.0, orig_area) > 0.22)
    out_labels = labels[valid] if labels is not None else None
    return warped, new_boxes[valid], out_labels


class CornCobCocoDataset(Dataset):
    def __init__(
        self,
        split: str,
        img_size: int = 800,
        augment: bool = False,
        mosaic_prob: float = 0.0,
        data_dir: Path = DATASET_DIR,
    ) -> None:
        self.split = split
        self.img_size = img_size
        self.augment = augment
        self.mosaic_prob = mosaic_prob
        self.data_dir = Path(data_dir)
        self.img_dir = self.data_dir / "images" / split

        split_json = self.data_dir / f"{split}.json"
        if not split_json.exists():
            split_json = self.data_dir / f"annotations_{split}.json"
        ann_data = json.loads(split_json.read_text(encoding="utf-8"))

        cats = sorted(ann_data.get("categories", []), key=lambda c: int(c["id"]))
        if cats:
            self.class_names = [str(c["name"]) for c in cats]
            id_to_idx = {int(c["id"]): i for i, c in enumerate(cats)}
        else:
            self.class_names = ["corn_cob"]
            id_to_idx = {0: 0, 1: 0}

        anns_by_img: Dict[int, Tuple[List[List[float]], List[int]]] = defaultdict(lambda: ([], []))
        for ann in ann_data["annotations"]:
            x, y, w, h = ann["bbox"]
            if w >= 4.0 and h >= 4.0:
                raw_cid = int(ann.get("category_id", 0))
                cls_idx = id_to_idx.get(raw_cid, 0)
                b_list, l_list = anns_by_img[int(ann["image_id"])]
                b_list.append([float(x), float(y), float(x + w), float(y + h)])
                l_list.append(int(cls_idx))

        self.samples: List[Dict[str, Any]] = []
        self.single_cob_indices: List[int] = []
        for im_rec in ann_data["images"]:
            iid = int(im_rec["id"])
            b_list, l_list = anns_by_img[iid]
            boxes = np.array(b_list, dtype=np.float32).reshape(-1, 4)
            labels = np.array(l_list, dtype=np.int64).reshape(-1)
            rec_idx = len(self.samples)
            self.samples.append({
                "id": iid,
                "path": self.img_dir / im_rec["file_name"],
                "file_name": im_rec["file_name"],
                "orig_w": int(im_rec["width"]),
                "orig_h": int(im_rec["height"]),
                "domain": im_rec.get("domain", im_rec.get("source", "unknown")),
                "boxes": boxes,
                "labels": labels,
            })
            if boxes.shape[0] == 1 and labels[0] == 0 and "harvested" in str(im_rec.get("domain", "")):
                self.single_cob_indices.append(rec_idx)

    def _load_side_by_side_collage(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compose 2, 3, or 4 isolated harvested cob crops closely side by side or tilted."""
        s = self.img_size
        k = random.choice([2, 3, 4, 4])
        bg_val = random.randint(40, 225)
        canvas = np.full((s, s, 3), bg_val, dtype=np.uint8)
        noise = np.random.randint(-10, 11, size=(s, s, 3), dtype=np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        horizontal_strips = random.random() < 0.5
        margin = random.randint(18, 44)
        gap = random.randint(-6, 18)
        slot_boxes: List[List[float]] = []

        if horizontal_strips:
            usable_h = s - 2 * margin
            slot_h = max(48, (usable_h - (k - 1) * max(0, gap)) // k)
            for i in range(k):
                src_idx = random.choice(self.single_cob_indices)
                im, b, _ = self._load_raw(src_idx)
                x1, y1, x2, y2 = [int(round(v)) for v in b[0]]
                crop = im[max(0, y1):min(im.shape[0], y2), max(0, x1):min(im.shape[1], x2)]
                if crop.shape[0] < 16 or crop.shape[1] < 16:
                    continue
                if crop.shape[0] > crop.shape[1]:
                    crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE if random.random() < 0.5 else cv2.ROTATE_90_COUNTERCLOCKWISE)
                ch, cw = crop.shape[:2]
                max_w = s - 2 * margin
                sc = min(max_w / cw, slot_h / ch) * random.uniform(0.85, 0.98)
                nw, nh = max(16, int(round(cw * sc))), max(16, int(round(ch * sc)))
                rcrop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
                py = max(0, min(s - nh, margin + i * (slot_h + gap) + (slot_h - nh) // 2))
                px = max(0, min(s - nw, (s - nw) // 2 + random.randint(-24, 24)))
                canvas[py:py + nh, px:px + nw] = rcrop
                slot_boxes.append([float(px), float(py), float(px + nw), float(py + nh)])
        else:
            usable_w = s - 2 * margin
            slot_w = max(48, (usable_w - (k - 1) * max(0, gap)) // k)
            for i in range(k):
                src_idx = random.choice(self.single_cob_indices)
                im, b, _ = self._load_raw(src_idx)
                x1, y1, x2, y2 = [int(round(v)) for v in b[0]]
                crop = im[max(0, y1):min(im.shape[0], y2), max(0, x1):min(im.shape[1], x2)]
                if crop.shape[0] < 16 or crop.shape[1] < 16:
                    continue
                if crop.shape[1] > crop.shape[0]:
                    crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE if random.random() < 0.5 else cv2.ROTATE_90_COUNTERCLOCKWISE)
                ch, cw = crop.shape[:2]
                max_h = s - 2 * margin
                sc = min(slot_w / cw, max_h / ch) * random.uniform(0.82, 0.98)
                nw, nh = max(16, int(round(cw * sc))), max(16, int(round(ch * sc)))
                rcrop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
                px = max(0, min(s - nw, margin + i * (slot_w + gap) + (slot_w - nw) // 2))
                py = max(0, min(s - nh, (s - nh) // 2 + random.randint(-24, 24)))
                canvas[py:py + nh, px:px + nw] = rcrop
                slot_boxes.append([float(px), float(py), float(px + nw), float(py + nh)])

        boxes_arr = np.array(slot_boxes, dtype=np.float32).reshape(-1, 4)
        labels_arr = np.zeros((boxes_arr.shape[0],), dtype=np.int64)
        if boxes_arr.shape[0] > 0 and random.random() < 0.6:
            canvas, boxes_arr, labels_arr = random_affine_boxes(
                canvas, boxes_arr, target_size=s, degrees=38.0, translate=0.04, scale_range=(0.82, 1.05), labels=labels_arr
            )
        return canvas, boxes_arr, labels_arr

    def __len__(self) -> int:
        return len(self.samples)

    def _load_raw(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rec = self.samples[idx]
        arr = np.fromfile(str(rec["path"]), dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Failed to read {rec['path']}")
        return im, rec["boxes"].copy(), rec["labels"].copy()

    def _load_mosaic(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = self.img_size
        yc = int(random.uniform(s * 0.35, s * 0.65))
        xc = int(random.uniform(s * 0.35, s * 0.65))
        indices = [idx] + [random.randint(0, len(self.samples) - 1) for _ in range(3)]
        mosaic_img = np.full((s, s, 3), 114, dtype=np.uint8)
        mosaic_boxes: List[np.ndarray] = []
        mosaic_labels: List[np.ndarray] = []

        placements = [
            (0, 0, xc, yc),
            (xc, 0, s, yc),
            (0, yc, xc, s),
            (xc, yc, s, s),
        ]
        for k, (x1a, y1a, x2a, y2a) in enumerate(placements):
            im, boxes, labels = self._load_raw(indices[k])
            cell_w = x2a - x1a
            cell_h = y2a - y1a
            if cell_w <= 16 or cell_h <= 16:
                continue
            ih, iw = im.shape[:2]
            sc = min(cell_w / iw, cell_h / ih) * random.uniform(0.85, 1.05)
            nw, nh = max(2, int(round(iw * sc))), max(2, int(round(ih * sc)))
            rim = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)

            paste_w, paste_h = min(cell_w, nw), min(cell_h, nh)
            src_x0 = random.randint(0, max(0, nw - paste_w))
            src_y0 = random.randint(0, max(0, nh - paste_h))
            dst_x0 = x1a + random.randint(0, max(0, cell_w - paste_w))
            dst_y0 = y1a + random.randint(0, max(0, cell_h - paste_h))
            mosaic_img[dst_y0 : dst_y0 + paste_h, dst_x0 : dst_x0 + paste_w] = rim[
                src_y0 : src_y0 + paste_h, src_x0 : src_x0 + paste_w
            ]

            if boxes.shape[0] > 0:
                b = boxes.copy()
                b[:, [0, 2]] = b[:, [0, 2]] * sc - src_x0 + dst_x0
                b[:, [1, 3]] = b[:, [1, 3]] * sc - src_y0 + dst_y0
                b[:, [0, 2]] = np.clip(b[:, [0, 2]], dst_x0, dst_x0 + paste_w)
                b[:, [1, 3]] = np.clip(b[:, [1, 3]], dst_y0, dst_y0 + paste_h)
                bw = b[:, 2] - b[:, 0]
                bh = b[:, 3] - b[:, 1]
                keep = (bw >= 8.0) & (bh >= 8.0)
                if keep.any():
                    mosaic_boxes.append(b[keep])
                    mosaic_labels.append(labels[keep])

        if mosaic_boxes:
            all_b = np.concatenate(mosaic_boxes, axis=0)
            all_l = np.concatenate(mosaic_labels, axis=0)
        else:
            all_b = np.zeros((0, 4), dtype=np.float32)
            all_l = np.zeros((0,), dtype=np.int64)
        return mosaic_img, all_b, all_l

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.samples[idx]
        if self.augment and self.mosaic_prob > 0.0 and len(self.single_cob_indices) >= 8 and random.random() < 0.22:
            img, boxes, labels = self._load_side_by_side_collage()
            scale = 1.0
            pad = (0, 0)
        elif self.augment and random.random() < self.mosaic_prob:
            img, boxes, labels = self._load_mosaic(idx)
            scale = 1.0
            pad = (0, 0)
        else:
            raw_im, raw_boxes, raw_labels = self._load_raw(idx)
            if self.augment:
                img, boxes, labels = random_affine_boxes(raw_im, raw_boxes, target_size=self.img_size, labels=raw_labels)
                scale = 1.0
                pad = (0, 0)
            else:
                img, boxes, scale, pad = letterbox_bgr(raw_im, raw_boxes, target_size=self.img_size)
                labels = raw_labels

        if self.augment:
            if random.random() < 0.75:
                img = augment_hsv(img)
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
                if boxes.shape[0] > 0:
                    x1 = self.img_size - boxes[:, 2]
                    x2 = self.img_size - boxes[:, 0]
                    boxes[:, 0] = x1
                    boxes[:, 2] = x2
            if random.random() < 0.12:
                img = np.ascontiguousarray(img[::-1, :, :])
                if boxes.shape[0] > 0:
                    y1 = self.img_size - boxes[:, 3]
                    y2 = self.img_size - boxes[:, 1]
                    boxes[:, 1] = y1
                    boxes[:, 3] = y2

        # Filter tiny boxes keeping labels synchronized
        if boxes.shape[0] > 0:
            bw = boxes[:, 2] - boxes[:, 0]
            bh = boxes[:, 3] - boxes[:, 1]
            keep = (bw >= 4.0) & (bh >= 4.0)
            boxes = boxes[keep]
            labels = labels[keep]

        # Megvii YOLOX-S expects float32 BGR 0..255 (CHW)
        tensor = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()
        return {
            "image": tensor,
            "boxes": torch.from_numpy(boxes.astype(np.float32)),
            "labels": torch.from_numpy(labels.astype(np.int64)),
            "meta": {
                "id": rec["id"],
                "file_name": rec["file_name"],
                "orig_hw": (rec["orig_h"], rec["orig_w"]),
                "scale": scale,
                "pad": pad,
                "domain": rec["domain"],
                "raw_gt_boxes": rec["boxes"].tolist(),
                "raw_gt_labels": rec["labels"].tolist(),
            },
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "images": torch.stack([b["image"] for b in batch], dim=0),
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "meta": [b["meta"] for b in batch],
    }


def _voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


@torch.no_grad()
def collect_predictions(
    model: YOLOXCobDetector,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    score_floor: float = 0.15,
    nms_iou: float = 0.45,
) -> List[Dict[str, Any]]:
    """Run forward pass once and collect low-threshold pre-NMS predictions for fast sweep."""
    model.eval()
    collected: List[Dict[str, Any]] = []
    for batch in loader:
        imgs = batch["images"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(imgs)
        cls_outs, reg_outs, obj_outs = outputs
        from corn_phenotyping.detection.yolox_cob import _build_grid_and_strides, _decode_raw_boxes

        feat_shapes = [(c.shape[2], c.shape[3]) for c in cls_outs]
        grids, strides = _build_grid_and_strides(feat_shapes, model.strides, device=device, dtype=torch.float32)
        cls_cat = torch.cat([torch.sigmoid(c.float()).flatten(2).permute(0, 2, 1) for c in cls_outs], dim=1)
        obj_cat = torch.cat([torch.sigmoid(o.float()).flatten(2).permute(0, 2, 1) for o in obj_outs], dim=1)
        reg_cat = torch.cat([r.float().flatten(2).permute(0, 2, 1) for r in reg_outs], dim=1)
        boxes_all = _decode_raw_boxes(reg_cat, grids.unsqueeze(0), strides.unsqueeze(0))

        for b_i, meta in enumerate(batch["meta"]):
            cls_conf, cls_pred = torch.max(cls_cat[b_i], dim=-1)
            scores = obj_cat[b_i, :, 0] * cls_conf
            keep = scores >= score_floor
            raw_b = boxes_all[b_i, keep].cpu()
            raw_s = scores[keep].cpu()
            raw_l = cls_pred[keep].cpu()
            if raw_s.numel() > 400:
                idx = torch.topk(raw_s, 400).indices
                raw_b = raw_b[idx]
                raw_s = raw_s[idx]
                raw_l = raw_l[idx]

            oh, ow = meta["orig_hw"]
            sc = float(meta["scale"])
            px, py = meta["pad"]
            if raw_b.numel() > 0:
                raw_b[:, [0, 2]] = ((raw_b[:, [0, 2]] - px) / sc).clamp(0.0, float(ow))
                raw_b[:, [1, 3]] = ((raw_b[:, [1, 3]] - py) / sc).clamp(0.0, float(oh))

            collected.append({
                "file_name": meta["file_name"],
                "domain": meta["domain"],
                "orig_hw": (oh, ow),
                "gt_boxes": np.array(meta["raw_gt_boxes"], dtype=np.float32).reshape(-1, 4),
                "gt_labels": np.array(meta.get("raw_gt_labels", [0] * len(meta["raw_gt_boxes"])), dtype=np.int64).reshape(-1),
                "raw_boxes": raw_b,
                "raw_scores": raw_s,
                "raw_labels": raw_l,
            })
    return collected


def evaluate_collected(
    collected: List[Dict[str, Any]],
    conf_thresh: float = 0.45,
    nms_iou: float = 0.45,
    class_names: Tuple[str, ...] | List[str] = ("corn_cob",),
) -> Dict[str, Any]:
    """Evaluate class-aware mAP50, mAP50-95, P/R/F1, exact count accuracy, MAE, and per-class stats."""
    num_classes = len(class_names)
    thrs = np.linspace(0.50, 0.95, 10)
    cls_tp_scores: Dict[int, List[float]] = {c: [] for c in range(num_classes)}
    cls_tp_matches: Dict[int, Dict[float, List[int]]] = {c: {t: [] for t in thrs} for c in range(num_classes)}
    cls_gt_total: Dict[int, int] = {c: 0 for c in range(num_classes)}
    cls_op_stats: Dict[int, Dict[str, int]] = {c: {"tp": 0, "fp": 0, "fn": 0} for c in range(num_classes)}

    total_gt = 0
    total_tp_conf = 0
    total_fp_conf = 0
    total_fn_conf = 0

    abs_errs = []
    exact_hits = 0
    off_by_1_hits = 0
    neg_fp_images = 0
    neg_total_images = 0
    bucket_stats = defaultdict(lambda: {"n": 0, "exact": 0, "abs_err": 0.0, "tp": 0, "fp": 0, "fn": 0})
    domain_stats = defaultdict(lambda: {"n": 0, "exact": 0, "abs_err": 0.0})

    for item in collected:
        gt = torch.from_numpy(item["gt_boxes"])
        gt_lbl = torch.from_numpy(item.get("gt_labels", np.zeros((gt.shape[0],), dtype=np.int64)))
        n_gt = gt.shape[0]
        total_gt += n_gt

        rb = item["raw_boxes"]
        rs = item["raw_scores"]
        rl = item.get("raw_labels", torch.zeros((rb.shape[0],), dtype=torch.long))

        if rs.numel() > 0:
            nms_idx_all = batched_nms(rb, rs, rl, float(nms_iou))[:120]
            pb_all = rb[nms_idx_all]
            ps_all = rs[nms_idx_all]
            pl_all = rl[nms_idx_all]
        else:
            pb_all = torch.zeros((0, 4))
            ps_all = torch.zeros((0,))
            pl_all = torch.zeros((0,), dtype=torch.long)

        # Class-aware AP curve accumulation
        for c in range(num_classes):
            gt_c = gt[gt_lbl == c] if n_gt > 0 else torch.zeros((0, 4))
            cls_gt_total[c] += int(gt_c.shape[0])
            c_mask = pl_all == c
            if c_mask.any():
                pbc = pb_all[c_mask]
                psc = ps_all[c_mask]
                order = torch.argsort(psc, descending=True)
                pbc = pbc[order]
                psc = psc[order]
                ious = box_iou(pbc, gt_c) if gt_c.shape[0] > 0 else torch.zeros((pbc.shape[0], 0))
                for thr, mlist in cls_tp_matches[c].items():
                    matched_gt = set()
                    for pi in range(pbc.shape[0]):
                        bi, bgi = (ious[pi].max(0) if gt_c.shape[0] > 0 else (torch.tensor(0.0), torch.tensor(-1)))
                        if float(bi) >= float(thr) and int(bgi) not in matched_gt:
                            matched_gt.add(int(bgi))
                            mlist.append(1)
                        else:
                            mlist.append(0)
                cls_tp_scores[c].extend(psc.tolist())

        # Operating-point metrics at conf_thresh (class-aware TP/FP/FN)
        op_mask = ps_all >= float(conf_thresh)
        pb = pb_all[op_mask]
        pl = pl_all[op_mask]
        n_pred = pb.shape[0]

        if n_gt == 0:
            bkey = "0_neg"
        elif n_gt == 1:
            bkey = "1_obj"
        elif n_gt == 2:
            bkey = "2_obj"
        elif n_gt == 3:
            bkey = "3_obj"
        elif n_gt == 4:
            bkey = "4_obj"
        else:
            bkey = "5plus_obj"

        img_tp = 0
        img_fp = 0
        for c in range(num_classes):
            gt_c = gt[gt_lbl == c] if n_gt > 0 else torch.zeros((0, 4))
            pb_c = pb[pl == c] if n_pred > 0 else torch.zeros((0, 4))
            nc_pred, nc_gt = pb_c.shape[0], gt_c.shape[0]
            if nc_pred > 0 and nc_gt > 0:
                ious_op = box_iou(pb_c, gt_c)
                matched = set()
                c_tp = 0
                c_fp = 0
                for pi in range(nc_pred):
                    bi, bgi = ious_op[pi].max(0)
                    if float(bi) >= 0.50 and int(bgi) not in matched:
                        matched.add(int(bgi))
                        c_tp += 1
                    else:
                        c_fp += 1
                c_fn = nc_gt - c_tp
            else:
                c_tp = 0
                c_fp = nc_pred
                c_fn = nc_gt
            cls_op_stats[c]["tp"] += c_tp
            cls_op_stats[c]["fp"] += c_fp
            cls_op_stats[c]["fn"] += c_fn
            img_tp += c_tp
            img_fp += c_fp
        img_fn = n_gt - img_tp

        total_tp_conf += img_tp
        total_fp_conf += img_fp
        total_fn_conf += img_fn

        err = abs(n_pred - n_gt)
        abs_errs.append(err)
        if err == 0:
            exact_hits += 1
            bucket_stats[bkey]["exact"] += 1
            domain_stats[item["domain"]]["exact"] += 1
        if err <= 1:
            off_by_1_hits += 1
        if n_gt == 0:
            neg_total_images += 1
            if n_pred > 0:
                neg_fp_images += 1

        bucket_stats[bkey]["n"] += 1
        bucket_stats[bkey]["abs_err"] += err
        bucket_stats[bkey]["tp"] += img_tp
        bucket_stats[bkey]["fp"] += img_fp
        bucket_stats[bkey]["fn"] += img_fn

        domain_stats[item["domain"]]["n"] += 1
        domain_stats[item["domain"]]["abs_err"] += err

    # Compute macro AP50 & AP50-95 across classes present in GT
    per_class_metrics: Dict[str, Any] = {}
    cls_ap50s: List[float] = []
    cls_ap95s: List[float] = []
    for c in range(num_classes):
        cname = class_names[c]
        gt_cnt = cls_gt_total[c]
        c_aps: List[float] = []
        c_ap50 = 0.0
        if cls_tp_scores[c] and gt_cnt > 0:
            s_arr = np.array(cls_tp_scores[c])
            sort_idx = np.argsort(-s_arr)
            for thr, mlist in cls_tp_matches[c].items():
                m = np.array(mlist)[sort_idx]
                tp_cum = np.cumsum(m)
                fp_cum = np.cumsum(1 - m)
                rec = tp_cum / max(1, gt_cnt)
                prec = tp_cum / np.maximum(1e-8, tp_cum + fp_cum)
                ap = _voc_ap(rec, prec)
                c_aps.append(ap)
                if abs(float(thr) - 0.50) < 1e-6:
                    c_ap50 = ap
        c_ap95 = float(np.mean(c_aps)) if c_aps else 0.0
        if gt_cnt > 0:
            cls_ap50s.append(c_ap50)
            cls_ap95s.append(c_ap95)
        ctp, cfp, cfn = cls_op_stats[c]["tp"], cls_op_stats[c]["fp"], cls_op_stats[c]["fn"]
        cp = ctp / max(1, ctp + cfp)
        cr = ctp / max(1, ctp + cfn)
        cf1 = (2.0 * cp * cr / max(1e-8, cp + cr)) if (cp + cr) > 0 else 0.0
        per_class_metrics[cname] = {
            "gt_boxes": gt_cnt,
            "tp": ctp,
            "fp": cfp,
            "fn": cfn,
            "precision": round(float(cp), 4),
            "recall": round(float(cr), 4),
            "f1": round(float(cf1), 4),
            "AP50": round(float(c_ap50), 4),
            "AP50_95": round(float(c_ap95), 4),
        }

    ap50 = float(np.mean(cls_ap50s)) if cls_ap50s else 0.0
    ap50_95 = float(np.mean(cls_ap95s)) if cls_ap95s else 0.0

    precision = total_tp_conf / max(1, total_tp_conf + total_fp_conf)
    recall = total_tp_conf / max(1, total_tp_conf + total_fn_conf)
    f1 = (2.0 * precision * recall / max(1e-8, precision + recall)) if (precision + recall) > 0 else 0.0
    n_imgs = max(1, len(collected))

    bucket_summary = {}
    for bk, bv in sorted(bucket_stats.items()):
        bucket_summary[bk] = {
            "images": bv["n"],
            "exact_count_acc": round(bv["exact"] / max(1, bv["n"]), 4),
            "mae": round(bv["abs_err"] / max(1, bv["n"]), 4),
            "tp": bv["tp"],
            "fp": bv["fp"],
            "fn": bv["fn"],
        }
    domain_summary = {
        dk: {
            "images": dv["n"],
            "exact_count_acc": round(dv["exact"] / max(1, dv["n"]), 4),
            "mae": round(dv["abs_err"] / max(1, dv["n"]), 4),
        }
        for dk, dv in sorted(domain_stats.items())
    }

    return {
        "conf_thresh": round(float(conf_thresh), 3),
        "nms_iou": round(float(nms_iou), 3),
        "images": len(collected),
        "total_gt_boxes": total_gt,
        "tp": total_tp_conf,
        "fp": total_fp_conf,
        "fn": total_fn_conf,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "mAP50": round(float(ap50), 4),
        "mAP50_95": round(float(ap50_95), 4),
        "exact_count_acc": round(exact_hits / n_imgs, 4),
        "off_by_1_acc": round(off_by_1_hits / n_imgs, 4),
        "count_mae": round(float(np.mean(abs_errs)) if abs_errs else 0.0, 4),
        "neg_fp_rate": round(neg_fp_images / max(1, neg_total_images), 4),
        "per_class": per_class_metrics,
        "by_bucket": bucket_summary,
        "by_domain": domain_summary,
    }


def save_sample_predictions(
    model: YOLOXCobDetector,
    split: str,
    device: torch.device,
    use_amp: bool,
    conf_thresh: float,
    nms_iou: float,
    out_dir: Path,
    img_size: int = 800,
    data_dir: Path = DATASET_DIR,
    class_names: Tuple[str, ...] | List[str] = ("corn_cob", "tomato"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = CornCobCocoDataset(split=split, img_size=img_size, augment=False, mosaic_prob=0.0, data_dir=data_dir)
    chosen_idxs: List[int] = []
    buckets_seen: Dict[str, int] = defaultdict(int)
    for idx, s in enumerate(ds.samples):
        n = s["boxes"].shape[0]
        dom = s["domain"]
        key = f"{dom}_{min(n, 5)}"
        limit = 3 if dom else 1
        if buckets_seen[key] < limit:
            chosen_idxs.append(idx)
            buckets_seen[key] += 1
        if len(chosen_idxs) >= 20:
            break

    model.eval()
    for idx in chosen_idxs:
        rec = ds.samples[idx]
        arr = np.fromfile(str(rec["path"]), dtype=np.uint8)
        orig_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if orig_bgr is None:
            continue
        inp_img, _, sc, pad = letterbox_bgr(orig_bgr, np.zeros((0, 4)), target_size=img_size)
        ten = torch.from_numpy(np.ascontiguousarray(inp_img.transpose(2, 0, 1))).float().unsqueeze(0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            outs = model(ten)
        pred = decode_yolox_outputs(
            outs,
            conf_thresh=conf_thresh,
            nms_iou=nms_iou,
            orig_hw=(orig_bgr.shape[0], orig_bgr.shape[1]),
            letterbox_scale=sc,
            letterbox_pad=pad,
        )[0]

        vis = orig_bgr.copy()
        thick = max(2, min(vis.shape[0], vis.shape[1]) // 220)
        for bi, (box, score, lb) in enumerate(zip(pred["boxes"], pred["scores"], pred["labels"]), start=1):
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cname = class_names[lb] if 0 <= int(lb) < len(class_names) else "corn_cob"
            if cname == "apple":
                color, prefix = (94, 197, 34), "Apple"
            elif cname == "tomato":
                color, prefix = (68, 68, 239), "Tomato"
            else:
                color, prefix = (21, 204, 250), "Corn"
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
            lbl = f"{prefix} #{bi} {score:.2f}"
            cv2.putText(vis, lbl, (x1 + 3, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        header = f"GT={rec['boxes'].shape[0]} | Pred={len(pred['boxes'])} ({rec['domain']})"
        cv2.putText(vis, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 180), 2)
        cv2.imwrite(str(out_dir / f"pred_{rec['file_name']}"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 3.1 YOLOX-S Detector (corn_cob + tomato + apple)")
    parser.add_argument("--epochs", type=int, default=48)
    parser.add_argument("--img-size", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--pretrained", type=str, default=str(PRETRAINED_PATH))
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--data-dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    parser.add_argument("--dry-run", action="store_true", help="Run 2 train steps + 1 val step and report VRAM without saving checkpoints")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        handlers.insert(0, logging.FileHandler(out_dir / "training.log", encoding="utf-8"))
    csv_path = out_dir / "metrics.csv"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
        force=True,
    )
    log = logging.getLogger("train_model3_1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    log.info(
        f"Starting Model 3.1 YOLOX-S training on {device} (AMP={use_amp}, img_size={args.img_size}, "
        f"batch_size={args.batch_size}, grad_accum={args.grad_accum}, num_classes={args.num_classes}, "
        f"dry_run={args.dry_run}, data_dir={data_dir}, out_dir={out_dir})"
    )

    train_ds = CornCobCocoDataset("train", img_size=args.img_size, augment=True, mosaic_prob=0.55, data_dir=data_dir)
    val_ds = CornCobCocoDataset("val", img_size=args.img_size, augment=False, mosaic_prob=0.0, data_dir=data_dir)
    test_ds = CornCobCocoDataset("test", img_size=args.img_size, augment=False, mosaic_prob=0.0, data_dir=data_dir)

    eff_num_classes = max(int(args.num_classes), len(train_ds.class_names))
    if len(train_ds.class_names) == eff_num_classes:
        class_names = list(train_ds.class_names)
    elif eff_num_classes == 3:
        class_names = list(DEFAULT_MULTI_CROP_CLASSES)
    elif eff_num_classes == 2:
        class_names = list(DEFAULT_COB_TOMATO_CLASSES)
    else:
        class_names = ["corn_cob"]

    # Compute class balance across images & boxes for imbalanced sampling + BCE weighting
    cls_img_counts = np.zeros(eff_num_classes, dtype=np.float64)
    cls_box_counts = np.zeros(eff_num_classes, dtype=np.float64)
    for s in train_ds.samples:
        lbls = s["labels"]
        for c in range(eff_num_classes):
            c_cnt = int((lbls == c).sum())
            cls_box_counts[c] += c_cnt
            if c_cnt > 0:
                cls_img_counts[c] += 1.0

    max_img_c = max(1.0, float(cls_img_counts.max()))
    max_box_c = max(1.0, float(cls_box_counts.max()))
    cls_weights_list = [
        min(2.2, max(1.0, math.sqrt(max_box_c / max(1.0, float(cls_box_counts[c])))))
        for c in range(eff_num_classes)
    ]
    cls_weights_tensor = torch.tensor(cls_weights_list, dtype=torch.float32) if eff_num_classes > 1 else None
    log.info(
        f"Class distribution (train): classes={class_names}, imgs={cls_img_counts.tolist()}, "
        f"boxes={cls_box_counts.tolist()}, loss_weights={cls_weights_list}"
    )

    sample_weights = []
    for s in train_ds.samples:
        lbls = s["labels"]
        n = s["boxes"].shape[0]
        if lbls.size > 0 and eff_num_classes > 1:
            # Boost minority class images (corn_cob) inversely with sqrt image ratio
            img_w = max(math.sqrt(max_img_c / max(1.0, float(cls_img_counts[int(c)]))) for c in set(lbls.tolist()))
        else:
            img_w = 1.0
        if n == 4:
            img_w *= 1.3
        elif n == 0 and str(s["domain"]).startswith("negative_"):
            img_w *= 1.2
        sample_weights.append(float(img_w))

    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)
    eff_workers = 0 if args.dry_run else args.workers
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=collate_fn,
        num_workers=eff_workers,
        pin_memory=use_amp,
        persistent_workers=eff_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=eff_workers,
        pin_memory=use_amp,
        persistent_workers=eff_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=use_amp,
    )

    model = build_yolox_s_cob(num_classes=eff_num_classes).to(device)
    pretrained_p = Path(args.pretrained)
    if pretrained_p.exists():
        load_info = load_yolox_coco_weights(model, pretrained_p, skip_cls_head_on_mismatch=True)
        log.info(f"Warm-start pretrained weights loaded from {pretrained_p}: {load_info}")
    else:
        log.warning(f"Pretrained checkpoint {pretrained_p} not found; training with random initialization.")

    # Differential LR: higher on newly-initialized cls_preds head, gentle on warm-started backbone/neck
    head_cls_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "cls_preds" in name or "obj_preds" in name:
            head_cls_params.append(param)
        else:
            other_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": head_cls_params, "lr": args.lr * 3.0, "weight_decay": 1e-4},
        ]
    )
    warmup_epochs = 4
    no_mosaic_epochs = max(8, int(round(args.epochs * 0.25)))
    mosaic_cutoff = args.epochs - no_mosaic_epochs

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = float(epoch - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if args.dry_run:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        dry_losses = []
        for step_idx, batch in enumerate(train_loader):
            if step_idx >= 2:
                break
            imgs = batch["images"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outs = model(imgs)
            losses = compute_yolox_loss(
                outs,
                batch["boxes"],
                batch["labels"],
                strides=model.strides,
                use_l1=False,
                class_weights=cls_weights_tensor,
            )
            scaler.scale(losses["total_loss"] / float(args.grad_accum)).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            dry_losses.append(round(float(losses["total_loss"].item()), 4))
        model.eval()
        with torch.no_grad():
            for v_idx, v_batch in enumerate(val_loader):
                v_imgs = v_batch["images"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    v_outs = model(v_imgs)
                _ = decode_yolox_outputs(v_outs, conf_thresh=0.25, nms_iou=0.45)
                break
        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
        log.info(
            f"DRY-RUN PASSED: 2 train steps (losses={dry_losses}) + 1 val step succeeded. "
            f"Peak VRAM: {peak_mb:.2f} MB (checkpoints untouched)."
        )
        return

    start_epoch = 0
    best_score = -1.0
    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        start_epoch = int(ck["epoch"]) + 1
        best_score = float(ck.get("best_score", -1.0))
        log.info(f"Resumed from {args.resume} at epoch {start_epoch}")

    if not csv_path.exists() or start_epoch == 0:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "lr", "train_loss", "iou_loss", "obj_loss", "cls_loss",
                "val_mAP50", "val_mAP50_95", "val_f1", "val_precision", "val_recall",
                "val_exact_count_acc", "val_count_mae", "val_neg_fp_rate", "epoch_sec"
            ])

    best_ckpt = out_dir / "best_model.pt"
    last_ckpt = out_dir / "last_model.pt"
    min_best_epoch = 0 if args.epochs <= 8 else 8

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        in_stage2 = epoch >= mosaic_cutoff
        train_ds.mosaic_prob = 0.0 if in_stage2 else 0.55

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_tot = run_iou = run_obj = run_cls = 0.0
        steps = 0

        for step_idx, batch in enumerate(train_loader):
            imgs = batch["images"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outs = model(imgs)
            losses = compute_yolox_loss(
                outs,
                batch["boxes"],
                batch["labels"],
                strides=model.strides,
                use_l1=in_stage2,
                class_weights=cls_weights_tensor,
            )
            loss = losses["total_loss"] / float(args.grad_accum)

            scaler.scale(loss).backward()
            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            run_tot += float(losses["total_loss"].item())
            run_iou += float(losses["iou_loss"].item())
            run_obj += float(losses["obj_loss"].item())
            run_cls += float(losses["cls_loss"].item())
            steps += 1

        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        val_collected = collect_predictions(model, val_loader, device, use_amp=use_amp, score_floor=0.12)
        val_m = evaluate_collected(val_collected, conf_thresh=0.40, nms_iou=0.45, class_names=class_names)

        elapsed = time.time() - t0
        tr_tot = run_tot / max(1, steps)
        tr_iou = run_iou / max(1, steps)
        tr_obj = run_obj / max(1, steps)
        tr_cls = run_cls / max(1, steps)

        comp_score = (
            0.50 * val_m["mAP50"]
            + 0.25 * val_m["mAP50_95"]
            + 0.25 * val_m["exact_count_acc"]
            - 0.08 * val_m["neg_fp_rate"]
        )

        log.info(
            f"Epoch {epoch+1:02d}/{args.epochs} [{'S2-L1' if in_stage2 else 'S1-Mos'}] | "
            f"loss={tr_tot:.3f} (iou={tr_iou:.3f}, obj={tr_obj:.3f}, cls={tr_cls:.3f}) | "
            f"val_mAP50={val_m['mAP50']:.4f} mAP50-95={val_m['mAP50_95']:.4f} "
            f"F1={val_m['f1']:.4f} ExactCnt={val_m['exact_count_acc']:.4f} MAE={val_m['count_mae']:.3f} "
            f"NegFP={val_m['neg_fp_rate']:.3f} | lr={lr_now:.2e} ({elapsed:.1f}s)"
        )

        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1, round(lr_now, 7), round(tr_tot, 4), round(tr_iou, 4), round(tr_obj, 4), round(tr_cls, 4),
                val_m["mAP50"], val_m["mAP50_95"], val_m["f1"], val_m["precision"], val_m["recall"],
                val_m["exact_count_acc"], val_m["count_mae"], val_m["neg_fp_rate"], round(elapsed, 2),
            ])

        state_blob = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_score": best_score,
            "val_metrics": val_m,
            "img_size": args.img_size,
            "num_classes": eff_num_classes,
            "class_names": class_names,
        }
        torch.save(state_blob, last_ckpt)
        if comp_score > best_score and epoch >= min_best_epoch:
            best_score = comp_score
            state_blob["best_score"] = best_score
            torch.save(state_blob, best_ckpt)
            log.info(f"  -> Saved NEW BEST checkpoint (score={best_score:.4f}) at epoch {epoch+1}")

    eval_ckpt = best_ckpt if best_ckpt.exists() else last_ckpt
    best_blob = torch.load(eval_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_blob["model_state"])
    log.info(f"Loaded best checkpoint ({eval_ckpt.name}) from epoch {best_blob['epoch'] + 1} for val-only threshold tuning...")

    val_collected = collect_predictions(model, val_loader, device, use_amp=use_amp, score_floor=0.10)
    tuning_candidates = []
    for conf in [0.28, 0.32, 0.35, 0.38, 0.42, 0.46, 0.50, 0.55, 0.60]:
        for iou in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
            m = evaluate_collected(val_collected, conf_thresh=conf, nms_iou=iou, class_names=class_names)
            score = (
                0.45 * m["exact_count_acc"]
                + 0.30 * m["f1"]
                + 0.15 * (1.0 - min(1.0, m["count_mae"]))
                - 0.25 * m["neg_fp_rate"]
            )
            m["tuning_objective"] = round(score, 4)
            tuning_candidates.append(m)

    tuning_candidates.sort(key=lambda x: (x["tuning_objective"], x["exact_count_acc"], x["f1"]), reverse=True)
    best_cfg = tuning_candidates[0]
    (out_dir / "val_tuning_report.json").write_text(
        json.dumps({"best_config": best_cfg, "top10": tuning_candidates[:10]}, indent=2),
        encoding="utf-8",
    )
    log.info(
        f"Selected VAL-ONLY optimal thresholds: conf={best_cfg['conf_thresh']}, nms_iou={best_cfg['nms_iou']} -> "
        f"val ExactCnt={best_cfg['exact_count_acc']:.4f}, MAE={best_cfg['count_mae']:.4f}, "
        f"F1={best_cfg['f1']:.4f}, NegFP={best_cfg['neg_fp_rate']:.4f}"
    )

    cfg_json = {
        "model_name": "YOLOX-S Corn Cob, Tomato & Apple Detector (Model 3.1 v4)" if eff_num_classes > 1 else "YOLOX-S Corn Cob Detector (Model 3.1)",
        "architecture": "yolox_s",
        "num_classes": eff_num_classes,
        "class_names": class_names,
        "input_size": args.img_size,
        "input_format": "BGR_0_255",
        "conf_thresh": best_cfg["conf_thresh"],
        "nms_iou": best_cfg["nms_iou"],
        "best_epoch": int(best_blob["epoch"] + 1),
        "pretrained_from": str(pretrained_p.relative_to(ROOT)) if pretrained_p.is_relative_to(ROOT) else str(pretrained_p),
        "trained_at_utc": datetime.datetime.utcnow().isoformat() + "Z",
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_json, indent=2), encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_lat = []
    model.eval()
    for s in test_ds.samples[:25]:
        arr = np.fromfile(str(s["path"]), dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            continue
        inp, _, sc, pad = letterbox_bgr(im, np.zeros((0, 4)), target_size=args.img_size)
        ten = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1))).float().unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            o = model(ten)
            _ = decode_yolox_outputs(o, conf_thresh=best_cfg["conf_thresh"], nms_iou=best_cfg["nms_iou"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_lat.append((time.perf_counter() - ts) * 1000.0)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    )

    test_collected = collect_predictions(model, test_loader, device, use_amp=use_amp, score_floor=0.10)
    test_metrics = evaluate_collected(
        test_collected,
        conf_thresh=best_cfg["conf_thresh"],
        nms_iou=best_cfg["nms_iou"],
        class_names=class_names,
    )
    test_metrics["mean_latency_ms"] = round(float(np.mean(t_lat)) if t_lat else 0.0, 2)
    test_metrics["peak_inference_vram_mb"] = round(float(peak_vram_mb), 2)
    (out_dir / "test_evaluation_report.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    log.info(f"FINAL HELD-OUT TEST EVALUATION:\n{json.dumps(test_metrics, indent=2)}")

    save_sample_predictions(
        model,
        split="test",
        device=device,
        use_amp=use_amp,
        conf_thresh=best_cfg["conf_thresh"],
        nms_iou=best_cfg["nms_iou"],
        out_dir=out_dir / "sample_predictions",
        img_size=args.img_size,
        data_dir=data_dir,
        class_names=class_names,
    )
    log.info(f"Saved sample test predictions to {out_dir / 'sample_predictions'}")


if __name__ == "__main__":
    main()
