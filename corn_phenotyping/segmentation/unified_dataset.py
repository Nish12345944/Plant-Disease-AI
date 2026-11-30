"""
PyTorch Dataset Loader for Unified Corn Phenotyping Model 3.

Reads `corn_model3_unified_v1/{split}/annotations/*.json` and yields:
  - image tensor [3, H, W] (ImageNet normalized, aspect-preserving letterbox)
  - seg_masks [13, H, W]
  - class_avail_mask [13] (source-aware annotation availability)
  - seg_valid_mask [13]   (availability excluding bbox-only instances without polygons)
  - ear_boxes [N_ear, 4]  in pixel coordinates
  - plant_boxes [N_plant, 4] in pixel coordinates
"""

from __future__ import annotations

import json
import random
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from corn_phenotyping.segmentation.unified_model3 import UNIFIED_CLASSES

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_NORM_SCALE = (1.0 / (255.0 * IMAGENET_STD)).reshape(1, 1, 3).astype(np.float32)
_NORM_BIAS = (-IMAGENET_MEAN / IMAGENET_STD).reshape(1, 1, 3).astype(np.float32)


def letterbox_image(img: Image.Image, target_size: int) -> Tuple[np.ndarray, float, int, int]:
    """Resizes PIL image keeping aspect ratio into target_size x target_size padded canvas."""
    w, h = img.size
    scale = min(float(target_size) / float(w), float(target_size) / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.BILINEAR)

    pad_x = (target_size - nw) // 2
    pad_y = (target_size - nh) // 2

    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = np.asarray(resized, dtype=np.uint8)
    return canvas, scale, pad_x, pad_y


class UnifiedCornModel3Dataset(Dataset):
    """Dataset supporting partial-annotation availability masks for multi-head Model 3."""

    def __init__(
        self,
        dataset_root: str | Path,
        split: str = "train",
        image_size: int = 512,
        is_training: bool = True,
        cache_resized: bool = True,
        uint8_masks: bool = False,
    ):
        self.root = Path(dataset_root)
        self.split = split
        self.image_size = image_size
        self.is_training = is_training
        self.cache_resized = bool(cache_resized)
        self.uint8_masks = bool(uint8_masks)

        self.img_dir = self.root / split / "images"
        self.ann_dir = self.root / split / "annotations"
        if not self.ann_dir.exists():
            raise FileNotFoundError(f"Annotations directory not found: {self.ann_dir}")

        self.ann_files = sorted(self.ann_dir.glob("*.json"))
        if not self.ann_files:
            raise RuntimeError(f"No annotation JSON files found in {self.ann_dir}")

        # Pre-parse all annotations & precompute source-aware class masks ONCE in __init__
        self.class_support_counts = [0] * len(UNIFIED_CLASSES)
        self._records: List[Dict[str, Any]] = []
        # Per-worker lazy lossless compressed cache of letterboxed RGB crop (nw x nh x 3 uint8)
        self._resized_cache: Dict[int, Tuple[bytes, int, int, int, int, float, int, int]] = {}

        for af in self.ann_files:
            meta = json.loads(af.read_text(encoding="utf-8"))
            avail_dict = meta.get("annotated_classes_availability", {})
            class_avail = np.array(
                [float(avail_dict.get(c, 0)) for c in UNIFIED_CLASSES],
                dtype=np.float32,
            )
            seg_valid = class_avail.copy()
            classes_with_poly = set()
            classes_with_bbox_only = set()
            parsed_instances = []

            for inst in meta.get("instances", []):
                cid = int(inst["class_id"])
                if 0 <= cid < len(UNIFIED_CLASSES):
                    self.class_support_counts[cid] += 1
                bx1, by1, bx2, by2 = inst["bbox_xyxy_norm"]
                has_poly = bool(inst.get("has_polygon") and inst.get("polygons_norm"))
                polys_np = (
                    tuple(np.array(poly, dtype=np.float32).reshape(-1, 2) for poly in inst["polygons_norm"])
                    if has_poly
                    else ()
                )
                if has_poly:
                    classes_with_poly.add(cid)
                else:
                    classes_with_bbox_only.add(cid)
                parsed_instances.append((cid, float(bx1), float(by1), float(bx2), float(by2), polys_np))

            for cid in classes_with_bbox_only:
                if cid not in classes_with_poly:
                    seg_valid[cid] = 0.0

            self._records.append({
                "output_image": meta["output_image"],
                "source_dataset": meta["source_dataset"],
                "img_path": self.img_dir / meta["output_image"],
                "class_avail": class_avail,
                "seg_valid": seg_valid,
                "instances": tuple(parsed_instances),
            })

    def __len__(self) -> int:
        return len(self._records)

    def _load_resized_crop(self, idx: int, img_path: Path) -> Tuple[np.ndarray, int, int, float, int, int]:
        cached = self._resized_cache.get(idx)
        if cached is not None:
            comp, nh, nw, orig_w, orig_h, scale, pad_x, pad_y = cached
            resized_arr = np.frombuffer(zlib.decompress(comp), dtype=np.uint8).reshape((nh, nw, 3)).copy()
            return resized_arr, orig_w, orig_h, scale, pad_x, pad_y

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            orig_w, orig_h = im.size
            scale = min(float(self.image_size) / float(orig_w), float(self.image_size) / float(orig_h))
            nw_i = max(1, int(round(orig_w * scale)))
            nh_i = max(1, int(round(orig_h * scale)))
            resized = im.resize((nw_i, nh_i), Image.BILINEAR)
            resized_arr = np.asarray(resized, dtype=np.uint8).copy()

        pad_x = (self.image_size - nw_i) // 2
        pad_y = (self.image_size - nh_i) // 2

        if self.cache_resized:
            comp = zlib.compress(resized_arr.tobytes(), level=1)
            self._resized_cache[idx] = (comp, nh_i, nw_i, orig_w, orig_h, scale, pad_x, pad_y)
        return resized_arr, orig_w, orig_h, scale, pad_x, pad_y

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        record = self._records[idx]
        resized_arr, orig_w, orig_h, scale, pad_x, pad_y = self._load_resized_crop(idx, record["img_path"])
        nh_i, nw_i = resized_arr.shape[:2]

        # Apply photometric augmentations on already-resized <=512x512 crop (exact crop stats, avoids 50MP PIL work)
        if self.is_training and random.random() < 0.6:
            im_aug = Image.fromarray(resized_arr)
            im_aug = ImageEnhance.Brightness(im_aug).enhance(random.uniform(0.82, 1.18))
            im_aug = ImageEnhance.Contrast(im_aug).enhance(random.uniform(0.82, 1.18))
            im_aug = ImageEnhance.Color(im_aug).enhance(random.uniform(0.85, 1.15))
            resized_arr = np.asarray(im_aug, dtype=np.uint8)

        h_out = w_out = self.image_size
        canvas = np.zeros((h_out, w_out, 3), dtype=np.uint8)
        canvas[pad_y : pad_y + nh_i, pad_x : pad_x + nw_i] = resized_arr

        if self.is_training and random.random() < 0.25:
            # Mild motion/defocus blur robustness
            k = random.choice([3, 5])
            canvas = cv2.GaussianBlur(canvas, (k, k), 0)

        nw = orig_w * scale
        nh = orig_h * scale

        seg_masks = np.zeros((len(UNIFIED_CLASSES), h_out, w_out), dtype=np.uint8)
        class_avail = record["class_avail"].copy()
        seg_valid = record["seg_valid"].copy()

        ear_boxes: List[List[float]] = []
        plant_boxes: List[List[float]] = []

        for cid, bx1, by1, bx2, by2, polys_np in record["instances"]:
            px1 = float(min(max(bx1 * nw + pad_x, 0.0), w_out))
            py1 = float(min(max(by1 * nh + pad_y, 0.0), h_out))
            px2 = float(min(max(bx2 * nw + pad_x, 0.0), w_out))
            py2 = float(min(max(by2 * nh + pad_y, 0.0), h_out))

            if px2 - px1 > 2.0 and py2 - py1 > 2.0:
                if cid == 1:
                    ear_boxes.append([px1, py1, px2, py2])
                elif cid == 0:
                    plant_boxes.append([px1, py1, px2, py2])

            if polys_np:
                for poly in polys_np:
                    pts = poly.copy()
                    pts[:, 0] = np.clip(pts[:, 0] * nw + pad_x, 0, w_out - 1)
                    pts[:, 1] = np.clip(pts[:, 1] * nh + pad_y, 0, h_out - 1)
                    pts_int = np.round(pts).astype(np.int32)
                    if len(pts_int) >= 3:
                        cv2.fillPoly(seg_masks[cid], [pts_int], 1)

        # Synchronized horizontal flip augmentation
        if self.is_training and random.random() < 0.5:
            canvas = np.ascontiguousarray(canvas[:, ::-1, :])
            seg_masks = np.ascontiguousarray(seg_masks[:, :, ::-1])
            ear_boxes = [[w_out - b[2], b[1], w_out - b[0], b[3]] for b in ear_boxes]
            plant_boxes = [[w_out - b[2], b[1], w_out - b[0], b[3]] for b in plant_boxes]

        img_norm = canvas.astype(np.float32) * _NORM_SCALE + _NORM_BIAS
        img_tensor = torch.from_numpy(np.ascontiguousarray(img_norm.transpose(2, 0, 1))).float()
        seg_mask_t = torch.from_numpy(seg_masks)
        if not self.uint8_masks:
            seg_mask_t = seg_mask_t.float()

        return {
            "image": img_tensor,
            "seg_masks": seg_mask_t,
            "class_avail_mask": torch.from_numpy(class_avail).float(),
            "seg_valid_mask": torch.from_numpy(seg_valid).float(),
            "ear_boxes": torch.tensor(ear_boxes, dtype=torch.float32) if ear_boxes else torch.zeros((0, 4), dtype=torch.float32),
            "plant_boxes": torch.tensor(plant_boxes, dtype=torch.float32) if plant_boxes else torch.zeros((0, 4), dtype=torch.float32),
            "meta": {
                "image_name": record["output_image"],
                "source_dataset": record["source_dataset"],
            },
        }


def unified_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "seg_masks": torch.stack([b["seg_masks"] for b in batch], dim=0),
        "class_avail_mask": torch.stack([b["class_avail_mask"] for b in batch], dim=0),
        "seg_valid_mask": torch.stack([b["seg_valid_mask"] for b in batch], dim=0),
        "ear_boxes": [b["ear_boxes"] for b in batch],
        "plant_boxes": [b["plant_boxes"] for b in batch],
        "meta": [b["meta"] for b in batch],
    }
