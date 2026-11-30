#!/usr/bin/env python3
"""Train Cob-Fill v2 4-Class Segmentation Model into models/model3_cob_fill_v2.

Classes:
  0: background
  1: filled_region
  2: empty_region
  3: diseased_region

Evaluates held-out test split (per-class IoU/Dice + % filled/empty/diseased MAE)
and compares side-by-side against existing frozen `corn_model3_unified_best.pt`.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(r"c:\Users\vyasn\OneDrive\Desktop\Disease_prediction")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corn_phenotyping.segmentation.cob_fill_net import (
    COB_FILL_CLASSES,
    CobFillSegNet,
    warm_start_from_unified_model3,
)
from corn_phenotyping.segmentation.unified_dataset import IMAGENET_MEAN, IMAGENET_STD, letterbox_image
from corn_phenotyping.segmentation.unified_model3 import UnifiedCornPhenotypingNet, apply_seed_mutual_exclusion

DEFAULT_DATA_DIR = ROOT / "corn_phenotyping" / "datasets" / "processed" / "cob_fill_v2"
DEFAULT_OUT_DIR = ROOT / "models" / "model3_cob_fill_v2"
UNIFIED_M3_CKPT = ROOT / "corn_phenotyping" / "segmentation" / "checkpoints" / "run_v1_retrain_20261125" / "corn_model3_unified_best.pt"


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _augment_pair(img_rgb: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    h, w = img_rgb.shape[:2]
    if random.random() < 0.5:
        img_rgb = np.ascontiguousarray(img_rgb[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if random.random() < 0.25:
        img_rgb = np.ascontiguousarray(img_rgb[::-1, :])
        mask = np.ascontiguousarray(mask[::-1, :])

    if random.random() < 0.70:
        ang = random.uniform(-24.0, 24.0)
        sc = random.uniform(0.82, 1.22)
        tx = random.uniform(-0.07, 0.07) * w
        ty = random.uniform(-0.07, 0.07) * h
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, sc)
        M[0, 2] += tx
        M[1, 2] += ty
        img_rgb = cv2.warpAffine(img_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

    if random.random() < 0.65:
        alpha = random.uniform(0.86, 1.15)
        beta = random.uniform(-16.0, 16.0)
        img_rgb = np.clip(img_rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.88, 1.14), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.88, 1.12), 0, 255)
        img_rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    return img_rgb, mask


class CobFillV2Dataset(Dataset):
    def __init__(self, data_dir: Path, split: str, image_size: int = 512, augment: bool = False) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.image_size = int(image_size)
        self.augment = bool(augment)

        df = pd.read_csv(self.data_dir / "manifest.csv")
        sdf = df[df["split"] == split].reset_index(drop=True)
        self.records: List[Dict[str, Any]] = []
        for _, row in sdf.iterrows():
            self.records.append({
                "img_path": self.data_dir / "images" / split / str(row["image_file"]),
                "mask_path": self.data_dir / "masks" / split / str(row["mask_file"]),
                "image_file": str(row["image_file"]),
                "has_filled": int(row["has_filled"]),
                "has_empty": int(row["has_empty"]),
                "has_diseased": int(row["has_diseased"]),
            })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        arr_i = np.fromfile(str(rec["img_path"]), dtype=np.uint8)
        bgr = cv2.imdecode(arr_i, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        arr_m = np.fromfile(str(rec["mask_path"]), dtype=np.uint8)
        mask = cv2.imdecode(arr_m, cv2.IMREAD_UNCHANGED)
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        pil_img = Image.fromarray(rgb)
        canvas_img, scale, pad_x, pad_y = letterbox_image(pil_img, self.image_size)
        h0, w0 = mask.shape[:2]
        nw = max(1, int(round(w0 * scale)))
        nh = max(1, int(round(h0 * scale)))
        resized_m = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        canvas_mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        canvas_mask[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized_m

        if self.augment:
            canvas_img, canvas_mask = _augment_pair(canvas_img, canvas_mask)

        img_f = canvas_img.astype(np.float32) / 255.0
        img_norm = (img_f - IMAGENET_MEAN) / IMAGENET_STD
        tensor_img = torch.from_numpy(np.ascontiguousarray(img_norm.transpose(2, 0, 1))).float()
        tensor_mask = torch.from_numpy(np.ascontiguousarray(canvas_mask)).long()
        return {
            "image": tensor_img,
            "mask": tensor_mask,
            "image_file": rec["image_file"],
            "pad": (int(pad_x), int(pad_y), int(nw), int(nh)),
        }


def compute_cob_fill_loss(logits: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
    """FP32 Class-Weighted Focal Cross-Entropy + Soft Macro Dice over foreground classes 1..3."""
    logits_f = logits.float()
    class_weights = torch.tensor([0.45, 1.0, 4.0, 1.8], device=logits_f.device, dtype=torch.float32)

    ce = F.cross_entropy(logits_f, targets, weight=class_weights, reduction="none")
    probs = torch.softmax(logits_f, dim=1)
    pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
    focal_ce = (((1.0 - pt) ** 1.5) * ce).mean()

    # Batch-level Soft Dice averaged over foreground classes present in batch (with extra weight on empty/diseased)
    fg_weights = {1: 1.0, 2: 1.5, 3: 1.2}
    dice_terms: List[torch.Tensor] = []
    w_sum = 0.0
    for cid in (1, 2, 3):
        gt_c = (targets == cid).float()
        if float(gt_c.sum().item()) < 1.0:
            continue
        p_c = probs[:, cid]
        inter = (p_c * gt_c).sum()
        denom = p_c.sum() + gt_c.sum() + 1e-5
        d_loss = 1.0 - (2.0 * inter + 1e-5) / denom
        w = fg_weights[cid]
        dice_terms.append(d_loss * w)
        w_sum += w

    dice_loss = (sum(dice_terms) / max(1e-5, w_sum)) if dice_terms else torch.zeros((), device=logits_f.device)
    total = focal_ce + 1.2 * dice_loss
    return total, {"focal_ce": float(focal_ce.detach()), "dice_loss": float(dice_loss.detach())}


@torch.no_grad()
def evaluate_cob_fill_predictions(
    pred_masks: List[np.ndarray],
    gt_masks: List[np.ndarray],
) -> Dict[str, Any]:
    """Compute per-class IoU/Dice and image-level % filled/empty/diseased MAE."""
    inter = {c: 0 for c in (1, 2, 3)}
    union = {c: 0 for c in (1, 2, 3)}
    pred_px_tot = {c: 0 for c in (1, 2, 3)}
    gt_px_tot = {c: 0 for c in (1, 2, 3)}

    err_filled: List[float] = []
    err_empty: List[float] = []
    err_diseased: List[float] = []

    for pm, gm in zip(pred_masks, gt_masks):
        for c in (1, 2, 3):
            p_c = (pm == c)
            g_c = (gm == c)
            inter[c] += int((p_c & g_c).sum())
            union[c] += int((p_c | g_c).sum())
            pred_px_tot[c] += int(p_c.sum())
            gt_px_tot[c] += int(g_c.sum())

        gt_cob = int((gm > 0).sum())
        if gt_cob > 0:
            gt_f = 100.0 * float((gm == 1).sum()) / float(gt_cob)
            gt_e = 100.0 * float((gm == 2).sum()) / float(gt_cob)
            gt_d = 100.0 * float((gm == 3).sum()) / float(gt_cob)

            pred_cob = int((pm > 0).sum())
            if pred_cob > 0:
                pr_f = 100.0 * float((pm == 1).sum()) / float(pred_cob)
                pr_e = 100.0 * float((pm == 2).sum()) / float(pred_cob)
                pr_d = 100.0 * float((pm == 3).sum()) / float(pred_cob)
            else:
                pr_f = pr_e = pr_d = 0.0

            err_filled.append(abs(pr_f - gt_f))
            err_empty.append(abs(pr_e - gt_e))
            err_diseased.append(abs(pr_d - gt_d))

    per_class: Dict[str, Dict[str, float]] = {}
    dice_list: List[float] = []
    iou_list: List[float] = []
    for c, name in ((1, "filled_region"), (2, "empty_region"), (3, "diseased_region")):
        i_val = float(inter[c])
        u_val = float(union[c])
        p_val = float(pred_px_tot[c])
        g_val = float(gt_px_tot[c])
        iou = i_val / u_val if u_val > 0 else 0.0
        dice = (2.0 * i_val) / (p_val + g_val) if (p_val + g_val) > 0 else 0.0
        per_class[name] = {"iou": round(iou, 4), "dice": round(dice, 4)}
        dice_list.append(dice)
        iou_list.append(iou)

    mae_f = float(np.mean(err_filled)) if err_filled else 0.0
    mae_e = float(np.mean(err_empty)) if err_empty else 0.0
    mae_d = float(np.mean(err_diseased)) if err_diseased else 0.0
    mean_mae = (mae_f + mae_e + mae_d) / 3.0

    return {
        "images": len(gt_masks),
        "per_class": per_class,
        "mean_fg_dice": round(float(np.mean(dice_list)), 4),
        "mean_fg_iou": round(float(np.mean(iou_list)), 4),
        "pct_mae": {
            "filled_pct_mae": round(mae_f, 2),
            "empty_pct_mae": round(mae_e, 2),
            "diseased_pct_mae": round(mae_d, 2),
            "mean_pct_mae": round(mean_mae, 2),
        },
    }


@torch.no_grad()
def run_cob_fill_eval(
    model: CobFillSegNet,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Any]:
    model.eval()
    preds: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    latencies: List[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        masks_gt = batch["mask"].numpy()
        pads = batch["pad"]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(imgs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append(((time.perf_counter() - t0) * 1000.0) / max(1, imgs.shape[0]))
        pred_batch = torch.argmax(logits.float(), dim=1).cpu().numpy().astype(np.uint8)

        for bi in range(pred_batch.shape[0]):
            px, py, nw, nh = [int(pads[k][bi]) for k in range(4)]
            preds.append(pred_batch[bi, py : py + nh, px : px + nw])
            gts.append(masks_gt[bi, py : py + nh, px : px + nw].astype(np.uint8))

    res = evaluate_cob_fill_predictions(preds, gts)
    res["mean_latency_ms"] = round(float(np.mean(latencies)) if latencies else 0.0, 2)
    res["peak_inference_vram_mb"] = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    return res


@torch.no_grad()
def evaluate_baseline_unified_model3_on_test(
    test_ds: CobFillV2Dataset,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Any]:
    """Benchmark existing frozen `corn_model3_unified_best.pt` on exact same test split."""
    if not UNIFIED_M3_CKPT.exists():
        return {"status": "checkpoint_missing"}

    ck = torch.load(str(UNIFIED_M3_CKPT), map_location=device, weights_only=False)
    arch = ck.get("config", {}).get("architecture", {}) if isinstance(ck, dict) else {}
    m3 = UnifiedCornPhenotypingNet(
        fpn_channels=int(arch.get("fpn_channels", 128)),
        pretrained=False,
        fcos_strides=tuple(arch.get("fcos_strides", [8, 16, 32])),
        enable_plant_head=bool(ck.get("enable_plant_head", arch.get("enable_plant_head", False))),
    )
    m3.load_state_dict(ck.get("model_state_dict", ck))
    m3.to(device).eval()

    loader = DataLoader(test_ds, batch_size=2, shuffle=False, num_workers=0)
    preds: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        masks_gt = batch["mask"].numpy()
        pads = batch["pad"]
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = m3(imgs)
        probs = torch.sigmoid(out["seg_logits"].float())
        bin_masks = apply_seed_mutual_exclusion(probs, default_threshold=0.45).cpu().numpy()  # [B, 13, H, W]
        for bi in range(bin_masks.shape[0]):
            px, py, nw, nh = [int(pads[k][bi]) for k in range(4)]
            bm = bin_masks[bi, :, py : py + nh, px : px + nw]
            # Map unified classes -> canonical 0..3 (filled=2->1, empty=3->2, damaged|disease=(6|7)->3)
            mapped = np.zeros((nh, nw), dtype=np.uint8)
            mapped[bm[2] > 0] = 1
            mapped[bm[3] > 0] = 2
            mapped[(bm[6] > 0) | (bm[7] > 0)] = 3
            preds.append(mapped)
            gts.append(masks_gt[bi, py : py + nh, px : px + nw].astype(np.uint8))

    res = evaluate_cob_fill_predictions(preds, gts)
    res["checkpoint"] = str(UNIFIED_M3_CKPT.name)
    del m3
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Cob-Fill v2 Segmentation Model")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _set_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "training.log"
    csv_path = out_dir / "metrics.csv"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )
    log = logging.getLogger("train_cob_fill_v2")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    log.info(f"Training Model 3 Cob-Fill v2 on {device} (AMP={use_amp}, img_size={args.img_size}, data={data_dir})")

    train_ds = CobFillV2Dataset(data_dir, "train", image_size=args.img_size, augment=True)
    val_ds = CobFillV2Dataset(data_dir, "val", image_size=args.img_size, augment=False)
    test_ds = CobFillV2Dataset(data_dir, "test", image_size=args.img_size, augment=False)

    sample_weights = []
    for rec in train_ds.records:
        if rec["has_empty"]:
            w = 3.2
        elif rec["has_diseased"]:
            w = 1.4
        else:
            w = 1.0
        sample_weights.append(w)

    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=use_amp,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_amp,
        persistent_workers=args.workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_amp,
    )

    model = CobFillSegNet(fpn_channels=128, num_classes=4, pretrained=True).to(device)
    warm_info = warm_start_from_unified_model3(model, UNIFIED_M3_CKPT)
    log.info(f"Warm-started from Unified Model 3: {warm_info}")

    head_params = list(model.cob_seg_head.parameters())
    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("cob_seg_head.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr * 0.5, "weight_decay": 1e-4},
            {"params": head_params, "lr": args.lr, "weight_decay": 1e-4},
        ]
    )
    warmup_epochs = 3

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        prog = float(ep - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "epoch", "lr", "train_loss", "focal_ce", "dice_loss",
            "val_dice_filled", "val_dice_empty", "val_dice_diseased", "val_mean_dice",
            "val_filled_mae", "val_empty_mae", "val_diseased_mae", "val_mean_pct_mae", "epoch_sec",
        ])

    best_score = -999.0
    best_epoch = 0
    best_ckpt = out_dir / "best_model.pt"
    last_ckpt = out_dir / "last_model.pt"

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tot_l = ce_l = dc_l = 0.0
        steps = 0

        for step_idx, batch in enumerate(train_loader):
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
            loss, parts = compute_cob_fill_loss(logits, masks)
            scaler.scale(loss / float(args.grad_accum)).backward()
            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            tot_l += float(loss.item())
            ce_l += parts["focal_ce"]
            dc_l += parts["dice_loss"]
            steps += 1

        scheduler.step()
        lr_now = optimizer.param_groups[1]["lr"]
        val_m = run_cob_fill_eval(model, val_loader, device, use_amp=use_amp)
        elapsed = time.time() - t0

        pc = val_m["per_class"]
        pmae = val_m["pct_mae"]
        val_score = float(val_m["mean_fg_dice"]) - 0.005 * float(pmae["mean_pct_mae"])

        log.info(
            f"Epoch {epoch+1:02d}/{args.epochs} | loss={tot_l/max(1,steps):.3f} | "
            f"val_Dice[F={pc['filled_region']['dice']:.4f} E={pc['empty_region']['dice']:.4f} D={pc['diseased_region']['dice']:.4f}] "
            f"meanDice={val_m['mean_fg_dice']:.4f} meanMAE={pmae['mean_pct_mae']:.2f}% ({elapsed:.1f}s)"
        )

        with csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch + 1, round(lr_now, 7), round(tot_l / max(1, steps), 4),
                round(ce_l / max(1, steps), 4), round(dc_l / max(1, steps), 4),
                pc["filled_region"]["dice"], pc["empty_region"]["dice"], pc["diseased_region"]["dice"],
                val_m["mean_fg_dice"], pmae["filled_pct_mae"], pmae["empty_pct_mae"],
                pmae["diseased_pct_mae"], pmae["mean_pct_mae"], round(elapsed, 2),
            ])

        blob = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "fpn_channels": 128,
            "num_classes": 4,
            "class_names": list(COB_FILL_CLASSES),
            "image_size": args.img_size,
            "val_metrics": val_m,
            "val_score": round(val_score, 4),
        }
        torch.save(blob, last_ckpt)
        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch + 1
            torch.save(blob, best_ckpt)
            log.info(f"  -> Saved NEW BEST checkpoint (score={best_score:.4f}) at epoch {best_epoch}")

    # Load best checkpoint and evaluate on untouched held-out test set
    best_blob = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_blob["model_state_dict"])
    v2_test_metrics = run_cob_fill_eval(model, test_loader, device, use_amp=use_amp)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    baseline_test_metrics = evaluate_baseline_unified_model3_on_test(test_ds, device, use_amp=use_amp)

    config_json = {
        "model_name": "Cob-Fill v2 Segmentation Model (Model 3 Cob-Fill)",
        "architecture": "EfficientNetB0_FPN_MultiScaleSegFusion",
        "fpn_channels": 128,
        "num_classes": 4,
        "class_names": list(COB_FILL_CLASSES),
        "image_size": args.img_size,
        "best_epoch": best_epoch,
        "warm_started_from": str(UNIFIED_M3_CKPT.relative_to(ROOT)),
        "trained_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (out_dir / "config.json").write_text(json.dumps(config_json, indent=2), encoding="utf-8")

    report = {
        "best_epoch": best_epoch,
        "best_val_metrics": best_blob["val_metrics"],
        "cob_fill_v2_test": v2_test_metrics,
        "baseline_unified_model3_test": baseline_test_metrics,
    }
    (out_dir / "test_evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info(f"TEST EVALUATION & BASELINE COMPARISON:\n{json.dumps(report, indent=2)}")


if __name__ == "__main__":
    main()
