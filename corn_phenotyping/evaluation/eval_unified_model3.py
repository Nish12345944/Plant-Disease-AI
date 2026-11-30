#!/usr/bin/env python3
"""
Evaluation Module for Integrated Corn Phenotyping Model 3.

Evaluates:
  - Source-aware masked class-wise segmentation IoU and Dice (ignoring unannotated classes).
  - Ear instance detection Precision, Recall, F1, and AP@0.50 (strictly on ear-annotated samples).
  - Seed-fill percentage MAE on assessable ground-truth seed images.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from corn_phenotyping.segmentation.unified_dataset import UnifiedCornModel3Dataset, unified_collate_fn
from corn_phenotyping.segmentation.unified_losses import SourceAwareMaskedLoss
from corn_phenotyping.segmentation.unified_model3 import (
    UNIFIED_CLASSES,
    UnifiedCornPhenotypingNet,
    apply_seed_mutual_exclusion,
)


def compute_box_iou_matrix(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """Computes [N, M] IoU matrix between two x1,y1,x2,y2 tensors."""
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=torch.float32)

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0) * (boxes_a[:, 3] - boxes_a[:, 1]).clamp(min=0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0) * (boxes_b[:, 3] - boxes_b[:, 1]).clamp(min=0)

    lt = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area_a[:, None] + area_b[None, :] - inter + 1e-6
    return inter / union


def compute_ap50(pred_records: List[Tuple[float, bool]], total_gt: int) -> float:
    """Computes VOC-style AP@0.50 over sorted prediction confidence records."""
    if total_gt == 0 or not pred_records:
        return 0.0
    pred_records_sorted = sorted(pred_records, key=lambda x: -x[0])
    tp_cum = np.cumsum([1.0 if r[1] else 0.0 for r in pred_records_sorted])
    fp_cum = np.cumsum([0.0 if r[1] else 1.0 for r in pred_records_sorted])
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


@torch.no_grad()
def evaluate_model(
    model: UnifiedCornPhenotypingNet,
    loader: DataLoader,
    criterion: Optional[SourceAwareMaskedLoss],
    device: torch.device,
    seg_threshold: float = 0.45,
    ear_det_threshold: float = 0.42,
    ear_nms_iou: float = 0.25,
    ear_min_cls_score: float = 0.40,
    seed_mutual_exclusion: bool = True,
    seed_thresholds: Optional[Dict[str, float]] = None,
    excluded_headline_classes: Sequence[str] = ("plant", "kernel"),
    use_amp: bool = False,
) -> Dict[str, Any]:
    model.eval()
    num_classes = len(UNIFIED_CLASSES)
    excluded_set = set(excluded_headline_classes)
    plant_enabled = bool(getattr(model, "enable_plant_head", False))

    inter_sum = np.zeros(num_classes, dtype=np.float64)
    union_sum = np.zeros(num_classes, dtype=np.float64)
    pred_sum = np.zeros(num_classes, dtype=np.float64)
    gt_sum = np.zeros(num_classes, dtype=np.float64)
    valid_sample_counts = np.zeros(num_classes, dtype=np.int64)
    pos_sample_counts = np.zeros(num_classes, dtype=np.int64)

    # Separate damage tracking by source domain (cob kernel vs foliar/stem)
    damage_domains: Dict[str, Dict[str, float]] = {
        "cob_seed_domain": {"eval_samples": 0, "pos_samples": 0, "inter": 0.0, "pred": 0.0, "gt": 0.0, "union": 0.0},
        "foliar_stem_domain": {"eval_samples": 0, "pos_samples": 0, "inter": 0.0, "pred": 0.0, "gt": 0.0, "union": 0.0},
    }

    # Ear detection accumulators
    ear_eval_images = 0
    ear_total_gt = 0
    ear_tp = 0
    ear_fp = 0
    ear_fn = 0
    ear_ap_records: List[Tuple[float, bool]] = []

    # Paired ear-boundary + seed-fill percentage error (only when both are jointly annotated)
    paired_ear_seed_samples = 0
    seed_fill_abs_errors: List[float] = []

    loss_accum: Dict[str, float] = {}
    num_batches = 0

    non_blocking = (device.type == "cuda")
    for batch in loader:
        images = batch["image"].to(device, non_blocking=non_blocking)
        seg_masks = batch["seg_masks"].to(device, non_blocking=non_blocking).float()
        class_avail = batch["class_avail_mask"].to(device, non_blocking=non_blocking)
        seg_valid = batch["seg_valid_mask"].to(device, non_blocking=non_blocking)
        metas = batch.get("meta", [{}] * images.shape[0])

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)

        if criterion is not None:
            targets = {
                "seg_masks": seg_masks,
                "class_avail_mask": class_avail,
                "seg_valid_mask": seg_valid,
                "ear_boxes": batch["ear_boxes"],
                "plant_boxes": batch["plant_boxes"],
            }
            _, bd = criterion(outputs, targets)
            for k, v in bd.items():
                loss_accum[k] = loss_accum.get(k, 0.0) + v
            num_batches += 1

        seg_probs = torch.sigmoid(outputs["seg_logits"].float())
        if seed_mutual_exclusion:
            seg_preds = apply_seed_mutual_exclusion(
                seg_probs,
                default_threshold=seg_threshold,
                seed_thresholds=seed_thresholds,
            ).float()
        else:
            seg_preds = (seg_probs >= seg_threshold).float()

        # Source-aware masked segmentation stats
        b_size = images.shape[0]
        for b in range(b_size):
            src_name = str(metas[b].get("source_dataset", ""))
            dmg_dom = "cob_seed_domain" if "corn seed" in src_name.lower() else "foliar_stem_domain"

            for c in range(num_classes):
                if seg_valid[b, c] < 0.5:
                    continue
                valid_sample_counts[c] += 1
                p = seg_preds[b, c]
                g = seg_masks[b, c]
                p_area = float(p.sum().item())
                g_area = float(g.sum().item())
                if g_area > 0:
                    pos_sample_counts[c] += 1
                inter = float((p * g).sum().item())
                inter_sum[c] += inter
                pred_sum[c] += p_area
                gt_sum[c] += g_area
                union_sum[c] += p_area + g_area - inter

                if c == 6:  # damaged_region domain split
                    dd = damage_domains[dmg_dom]
                    dd["eval_samples"] += 1
                    if g_area > 0:
                        dd["pos_samples"] += 1
                    dd["inter"] += inter
                    dd["pred"] += p_area
                    dd["gt"] += g_area
                    dd["union"] += p_area + g_area - inter

            # Seed-fill MAE evaluated strictly when paired ear boundaries AND seed annotations coexist
            has_paired = (
                class_avail[b, 1] > 0.5
                and seg_valid[b, 1] > 0.5
                and seg_valid[b, 2] > 0.5
                and seg_valid[b, 3] > 0.5
                and seg_valid[b, 4] > 0.5
            )
            if has_paired:
                paired_ear_seed_samples += 1
                gt_ear_area = float(seg_masks[b, 1].sum().item())
                pr_ear_area = float(seg_preds[b, 1].sum().item())
                if gt_ear_area >= 150.0 and pr_ear_area >= 150.0:
                    gt_f = float((seg_masks[b, 2] * seg_masks[b, 1]).sum().item())
                    pr_f = float((seg_preds[b, 2] * seg_preds[b, 1]).sum().item())
                    gt_pct = min(100.0, 100.0 * gt_f / gt_ear_area)
                    pr_pct = min(100.0, 100.0 * pr_f / pr_ear_area)
                    seed_fill_abs_errors.append(abs(pr_pct - gt_pct))

        # Ear detection evaluation (strictly on ear-annotated samples)
        dets = model.decode_detections(
            outputs["ear_det"],
            image_hw=(images.shape[2], images.shape[3]),
            score_thresh=ear_det_threshold,
            nms_iou=ear_nms_iou,
            min_cls_score=ear_min_cls_score,
        )
        for b in range(b_size):
            if class_avail[b, 1] < 0.5:
                continue
            ear_eval_images += 1
            gt_b = batch["ear_boxes"][b].cpu()
            pr_b = dets[b]["boxes"].cpu()
            pr_s = dets[b]["scores"].cpu()

            n_gt = gt_b.shape[0]
            n_pr = pr_b.shape[0]
            ear_total_gt += n_gt

            if n_gt == 0:
                ear_fp += n_pr
                for sc in pr_s.tolist():
                    ear_ap_records.append((sc, False))
                continue
            if n_pr == 0:
                ear_fn += n_gt
                continue

            iou_mat = compute_box_iou_matrix(pr_b, gt_b)
            order = torch.argsort(pr_s, descending=True)
            matched_gt = set()
            for pi in order.tolist():
                best_gi = int(torch.argmax(iou_mat[pi]).item())
                best_iou = float(iou_mat[pi, best_gi].item())
                sc = float(pr_s[pi].item())
                if best_iou >= 0.50 and best_gi not in matched_gt:
                    matched_gt.add(best_gi)
                    ear_tp += 1
                    ear_ap_records.append((sc, True))
                else:
                    ear_fp += 1
                    ear_ap_records.append((sc, False))
            ear_fn += (n_gt - len(matched_gt))

    per_class_metrics: Dict[str, Dict[str, Any]] = {}
    active_dices: List[float] = []
    active_ious: List[float] = []

    for c, cname in enumerate(UNIFIED_CLASSES):
        if cname == "plant" and not plant_enabled:
            per_class_metrics[cname] = {
                "status": "disabled_no_annotations",
                "claim_eligible": False,
                "eval_samples": int(valid_sample_counts[c]),
                "pos_samples": int(pos_sample_counts[c]),
                "iou": None,
                "dice": None,
            }
            continue
        if valid_sample_counts[c] == 0 or pos_sample_counts[c] == 0:
            per_class_metrics[cname] = {
                "status": "not_available_no_positive_support",
                "claim_eligible": False,
                "eval_samples": int(valid_sample_counts[c]),
                "pos_samples": int(pos_sample_counts[c]),
                "iou": None,
                "dice": None,
            }
            continue
        iou = float(inter_sum[c] / max(union_sum[c], 1e-8))
        dice = float((2.0 * inter_sum[c]) / max(pred_sum[c] + gt_sum[c], 1e-8))
        is_claim_eligible = cname not in excluded_set
        entry = {
            "status": "evaluated_auxiliary_only" if not is_claim_eligible else "evaluated",
            "claim_eligible": is_claim_eligible,
            "eval_samples": int(valid_sample_counts[c]),
            "pos_samples": int(pos_sample_counts[c]),
            "iou": round(iou, 4),
            "dice": round(dice, 4),
        }
        if cname == "damaged_region":
            entry["status"] = "evaluated_domain_limited"
            entry["domain_limitation"] = (
                "Cob kernel damage and foliar/stem damage are tracked separately in damage_domain_breakdown; "
                "combined metric does not establish reliable general damage detection."
            )
        per_class_metrics[cname] = entry
        if is_claim_eligible:
            active_dices.append(dice)
            active_ious.append(iou)

    damage_domain_breakdown: Dict[str, Any] = {}
    for dom_name, dd in damage_domains.items():
        if dd["eval_samples"] == 0 or dd["pos_samples"] == 0:
            damage_domain_breakdown[dom_name] = {
                "status": "not_available_no_positive_support",
                "eval_samples": int(dd["eval_samples"]),
                "pos_samples": int(dd["pos_samples"]),
                "iou": None,
                "dice": None,
            }
        else:
            d_iou = float(dd["inter"] / max(dd["union"], 1e-8))
            d_dice = float((2.0 * dd["inter"]) / max(dd["pred"] + dd["gt"], 1e-8))
            damage_domain_breakdown[dom_name] = {
                "status": "evaluated_domain_limited",
                "eval_samples": int(dd["eval_samples"]),
                "pos_samples": int(dd["pos_samples"]),
                "iou": round(d_iou, 4),
                "dice": round(d_dice, 4),
            }

    ear_prec = float(ear_tp / max(1, ear_tp + ear_fp)) if ear_eval_images > 0 else 0.0
    ear_rec = float(ear_tp / max(1, ear_tp + ear_fn)) if ear_total_gt > 0 else 0.0
    ear_f1 = float(2 * ear_prec * ear_rec / max(1e-8, ear_prec + ear_rec))
    ear_ap50 = compute_ap50(ear_ap_records, ear_total_gt)

    mean_dice = float(np.mean(active_dices)) if active_dices else 0.0
    mean_iou = float(np.mean(active_ious)) if active_ious else 0.0
    val_score = 0.60 * mean_dice + 0.40 * ear_f1

    losses = {k: round(v / max(1, num_batches), 5) for k, v in loss_accum.items()}

    seed_fill_status = "available" if paired_ear_seed_samples > 0 and seed_fill_abs_errors else "per_ear_fill_not_assessable"

    return {
        "losses": losses,
        "mean_active_dice": round(mean_dice, 4),
        "mean_active_iou": round(mean_iou, 4),
        "ear_detection": {
            "eval_images": ear_eval_images,
            "total_gt_ears": ear_total_gt,
            "tp": ear_tp,
            "fp": ear_fp,
            "fn": ear_fn,
            "precision": round(ear_prec, 4),
            "recall": round(ear_rec, 4),
            "f1": round(ear_f1, 4),
            "ap50": round(ear_ap50, 4),
            "settings": {
                "score_thresh": ear_det_threshold,
                "nms_iou": ear_nms_iou,
                "min_cls_score": ear_min_cls_score,
            },
        },
        "seed_fill_eval_status": seed_fill_status,
        "paired_ear_seed_samples": paired_ear_seed_samples,
        "seed_fill_mae_pct": round(float(np.mean(seed_fill_abs_errors)), 2) if seed_fill_abs_errors else None,
        "damage_domain_breakdown": damage_domain_breakdown,
        "composite_val_score": round(val_score, 4),
        "per_class_segmentation": per_class_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Integrated Corn Phenotyping Model 3")
    parser.add_argument("--config", default="corn_phenotyping/configs/model3_unified.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--baseline", action="store_true", help="Evaluate using preserved baseline_inference settings")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = repo_root / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_root = Path(cfg["dataset"]["root"])
    if not ds_root.is_absolute():
        ds_root = repo_root / ds_root
    ds = UnifiedCornModel3Dataset(
        dataset_root=ds_root,
        split=args.split,
        image_size=int(cfg["dataset"]["image_size"]),
        is_training=False,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=unified_collate_fn)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = repo_root / ckpt_path
    ckpt = torch.load(ckpt_path, map_location=device)
    arch_cfg = cfg["architecture"]
    enable_plant_head = bool(ckpt.get("enable_plant_head", arch_cfg.get("enable_plant_head", False)))

    model = UnifiedCornPhenotypingNet(
        fpn_channels=int(arch_cfg["fpn_channels"]),
        pretrained=False,
        fcos_strides=tuple(arch_cfg["fcos_strides"]),
        enable_plant_head=enable_plant_head,
    )
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.to(device)

    criterion = SourceAwareMaskedLoss(
        fcos_strides=tuple(arch_cfg["fcos_strides"]),
        fcos_scale_ranges=tuple(tuple(r) for r in arch_cfg["fcos_scale_ranges"]),
        loss_weights=cfg["loss_weights"],
        enable_plant_head=enable_plant_head,
    )
    inf_key = "baseline_inference" if args.baseline else "inference"
    inf_cfg = cfg.get(inf_key, cfg.get("inference", {}))
    eval_cfg = cfg.get("evaluation", {})
    excluded_claims = tuple(eval_cfg.get("exclude_from_headline_metrics", ["plant", "kernel"]))
    report = evaluate_model(
        model,
        loader,
        criterion,
        device,
        seg_threshold=float(inf_cfg.get("seg_threshold", 0.45)),
        ear_det_threshold=float(inf_cfg.get("ear_det_threshold", 0.42)),
        ear_nms_iou=float(inf_cfg.get("ear_nms_iou", 0.25)),
        ear_min_cls_score=float(inf_cfg.get("ear_min_cls_score", 0.40)),
        seed_mutual_exclusion=bool(inf_cfg.get("seed_mutual_exclusion", True)),
        seed_thresholds=inf_cfg.get("seed_thresholds"),
        excluded_headline_classes=excluded_claims,
        use_amp=bool(cfg.get("training", {}).get("amp", True)) and device.type == "cuda",
    )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
