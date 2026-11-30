#!/usr/bin/env python3
"""
Generate a Management Visual Evaluation & Demonstration Package for Corn Model 3.

Produces side-by-side 4-panel visual comparisons, per-image prediction CSV metrics,
inference latency benchmarks, a concise executive HTML report, and a reproducible
README inside `management_demo_v1/` without altering weights, thresholds, or datasets.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import html
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from corn_phenotyping.evaluation.eval_unified_model3 import compute_box_iou_matrix, evaluate_model
from corn_phenotyping.phenotyping.unified_inference import UnifiedCornModel3Predictor
from corn_phenotyping.segmentation.unified_dataset import UnifiedCornModel3Dataset, unified_collate_fn
from corn_phenotyping.segmentation.unified_losses import SourceAwareMaskedLoss
from corn_phenotyping.segmentation.unified_model3 import (
    UNIFIED_CLASSES,
    UnifiedCornPhenotypingNet,
    apply_seed_mutual_exclusion,
)

# 9 supported segmentation classes with executive-readable high-contrast RGB palette
SUPPORTED_CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "ear": (34, 197, 94),            # emerald green
    "filled_region": (250, 204, 21),  # warm gold
    "empty_region": (249, 115, 22),   # bright orange
    "leaf": (16, 185, 129),           # teal green
    "stem": (6, 182, 212),            # cyan
    "silk": (236, 72, 153),           # magenta
    "husk": (139, 92, 246),           # violet
    "tassel": (59, 130, 246),         # royal blue
    "disease_region": (239, 68, 68),  # crimson red
}

SUPPORTED_CLASS_NAMES: Tuple[str, ...] = tuple(SUPPORTED_CLASS_COLORS.keys())
SUPPORTED_CLASS_IDS: Tuple[int, ...] = tuple(UNIFIED_CLASSES.index(name) for name in SUPPORTED_CLASS_NAMES)

# Curated 15 representative test images across all 5 sources & all 9 supported classes
CURATED_TEST_STEMS: Tuple[str, ...] = (
    "test_00000",  # corn seed 1: filled_region, husk
    "test_00003",  # corn seed 1: filled, empty, disease, husk (+ damaged GT)
    "test_00011",  # corn seed 1: filled, empty
    "test_00014",  # corn seed 1: filled, husk, disease
    "test_00030",  # corn seed 1: filled, empty
    "test_00009",  # corn seed 2: filled, disease
    "test_00012",  # corn seed 2: filled, empty
    "test_00032",  # corn seed 2: filled, empty, husk
    "test_00055",  # corn seed 2: filled, empty, husk
    "test_00016",  # corn with leave: ear (2), silk, leaf
    "test_00041",  # corn with leave: dense canopy ear (5), silk, stem, leaf
    "test_00028",  # corn stem: stem, leaf (0 ears -> non-assessable cob check)
    "test_00037",  # corn stem: multi-ear (4), silk, stem, leaf
    "test_00023",  # full corn coco: ear (4), silk, tassel (6), leaf
    "test_00046",  # full corn coco: tassel (4), ear (4), silk, leaf, stem
)


def resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def select_representative_test_indices(
    dataset: UnifiedCornModel3Dataset,
    num_samples: int = 15,
) -> List[int]:
    """Selects deterministic representative indices from the held-out test dataset."""
    stem_to_idx = {af.stem: i for i, af in enumerate(dataset.ann_files)}
    selected: List[int] = []
    for stem in CURATED_TEST_STEMS:
        if stem in stem_to_idx:
            selected.append(stem_to_idx[stem])
        if len(selected) >= num_samples:
            break

    if len(selected) < num_samples:
        seen = set(selected)
        for idx in range(len(dataset)):
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
            if len(selected) >= num_samples:
                break
    return selected


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _letterbox_raw_uint8(img_path: Path, target_size: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        orig_w, orig_h = im.size
        scale = min(float(target_size) / float(orig_w), float(target_size) / float(orig_h))
        nw = max(1, int(round(orig_w * scale)))
        nh = max(1, int(round(orig_h * scale)))
        resized = im.resize((nw, nh), Image.BILINEAR)
        pad_x = (target_size - nw) // 2
        pad_y = (target_size - nh) // 2
        canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = np.asarray(resized, dtype=np.uint8)
    return canvas, {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "scale": scale,
        "pad_x": pad_x,
        "pad_y": pad_y,
    }


def _overlay_supported_masks(
    base_rgb: np.ndarray,
    masks_13ch: np.ndarray,
    active_filter: Optional[np.ndarray] = None,
    alpha: float = 0.50,
    roi_bounds: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Overlays ONLY supported segmentation classes onto a letterboxed RGB image.
    Blends overlapping masks via per-pixel color averaging (never painting letterbox padding).
    Returns (composited_rgb_uint8, list_of_present_supported_class_names).
    """
    h_img, w_img = base_rgb.shape[:2]
    if roi_bounds is not None:
        rx1, ry1, rx2, ry2 = roi_bounds
        roi_mask = np.zeros((h_img, w_img), dtype=bool)
        roi_mask[max(0, ry1) : min(h_img, ry2), max(0, rx1) : min(w_img, rx2)] = True
    else:
        roi_mask = np.ones((h_img, w_img), dtype=bool)

    color_accum = np.zeros((h_img, w_img, 3), dtype=np.float32)
    class_counts = np.zeros((h_img, w_img), dtype=np.float32)
    present_names: List[str] = []
    contour_layers: List[Tuple[np.ndarray, Tuple[int, int, int]]] = []

    for cid, cname in zip(SUPPORTED_CLASS_IDS, SUPPORTED_CLASS_NAMES):
        if active_filter is not None and active_filter[cid] < 0.5:
            continue
        mask = (masks_13ch[cid] > 0.5) & roi_mask
        if not np.any(mask):
            continue
        present_names.append(cname)
        color = np.array(SUPPORTED_CLASS_COLORS[cname], dtype=np.float32)
        color_accum[mask] += color
        class_counts[mask] += 1.0
        contour_layers.append((mask.astype(np.uint8), SUPPORTED_CLASS_COLORS[cname]))

    overlay = base_rgb.astype(np.float32).copy()
    fg = class_counts > 0
    if np.any(fg):
        mean_color = color_accum[fg] / class_counts[fg, None]
        overlay[fg] = (1.0 - alpha) * overlay[fg] + alpha * mean_color

    for mask_u8, color_tup in contour_layers:
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, tuple(int(c) for c in color_tup), thickness=1)

    return np.clip(np.round(overlay), 0, 255).astype(np.uint8), present_names


def _compute_image_ear_matches(
    gt_boxes: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    iou_thresh: float = 0.50,
) -> Tuple[int, int, int]:
    n_gt = int(gt_boxes.shape[0])
    n_pr = int(pred_boxes.shape[0])
    if n_gt == 0:
        return 0, n_pr, 0
    if n_pr == 0:
        return 0, 0, n_gt

    iou_mat = compute_box_iou_matrix(pred_boxes, gt_boxes)
    order = torch.argsort(pred_scores, descending=True)
    matched_gt = set()
    tp = 0
    fp = 0
    for pi in order.tolist():
        best_gi = int(torch.argmax(iou_mat[pi]).item())
        best_iou = float(iou_mat[pi, best_gi].item())
        if best_iou >= iou_thresh and best_gi not in matched_gt:
            matched_gt.add(best_gi)
            tp += 1
        else:
            fp += 1
    fn = n_gt - len(matched_gt)
    return tp, fp, fn


def _compute_image_supported_metrics(
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    seg_valid: np.ndarray,
) -> Tuple[Dict[str, str], Optional[float], Optional[float]]:
    """
    Computes source-aware per-supported-class Dice strings and image mean Dice/IoU
    strictly over annotated supported classes with positive GT pixels.
    """
    per_cls_dice: Dict[str, str] = {}
    dices: List[float] = []
    ious: List[float] = []

    for cid, cname in zip(SUPPORTED_CLASS_IDS, SUPPORTED_CLASS_NAMES):
        if seg_valid[cid] < 0.5:
            per_cls_dice[cname] = "not_annotated"
            continue
        g = gt_masks[cid] > 0.5
        p = pred_masks[cid] > 0.5
        g_area = int(g.sum())
        p_area = int(p.sum())
        if g_area == 0 and p_area == 0:
            per_cls_dice[cname] = "no_gt_0_pred"
            continue
        inter = int((g & p).sum())
        union = g_area + p_area - inter
        dice = (2.0 * inter) / max(1, p_area + g_area)
        iou = inter / max(1, union)
        per_cls_dice[cname] = f"{dice:.4f}"
        if g_area > 0:
            dices.append(dice)
            ious.append(iou)

    mean_d = round(float(np.mean(dices)), 4) if dices else None
    mean_i = round(float(np.mean(ious)), 4) if ious else None
    return per_cls_dice, mean_d, mean_i


def render_comparison_figure(
    out_path: Path,
    image_id: str,
    source_dataset: str,
    canvas_rgb: np.ndarray,
    roi_bounds: Tuple[int, int, int, int],
    gt_masks: np.ndarray,
    pred_masks: np.ndarray,
    seg_valid: np.ndarray,
    ear_annotated: bool,
    gt_ear_boxes: np.ndarray,
    pred_ear_boxes: np.ndarray,
    pred_ear_scores: np.ndarray,
    ear_tp_fp_fn: Optional[Tuple[int, int, int]],
    inference_ms: float,
    mean_dice: Optional[float],
    mean_iou: Optional[float],
    cob_fill: Dict[str, Any],
    gt_omitted_classes: List[str],
) -> None:
    """Renders a clean 4-panel executive comparison PNG and saves to disk."""
    gt_overlay, gt_present = _overlay_supported_masks(
        canvas_rgb, gt_masks, active_filter=seg_valid, alpha=0.52, roi_bounds=roi_bounds
    )
    # Render predictions within the source-annotated evaluated classes cleanly (avoiding OOD cross-domain washout)
    pred_overlay, pred_present = _overlay_supported_masks(
        canvas_rgb, pred_masks, active_filter=seg_valid, alpha=0.52, roi_bounds=roi_bounds
    )

    fig, axes = plt.subplots(1, 4, figsize=(18.4, 5.4), dpi=140, facecolor="#F8FAFC")
    plt.subplots_adjust(left=0.015, right=0.985, top=0.82, bottom=0.17, wspace=0.06)

    # Panel 1: Original
    axes[0].imshow(canvas_rgb)
    axes[0].set_title("1. Original Input (512x512)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=8)

    # Panel 2: Ground-Truth Segmentation
    axes[1].imshow(gt_overlay)
    gt_lbl = ", ".join(gt_present) if gt_present else "None in GT"
    axes[1].set_title(f"2. Ground Truth (Supported)\n[{gt_lbl}]", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)

    # Panel 3: Predicted Segmentation
    axes[2].imshow(pred_overlay)
    pr_lbl = ", ".join(pred_present[:4]) + ("..." if len(pred_present) > 4 else "") if pred_present else "None predicted"
    axes[2].set_title(f"3. Predicted Seg (Evaluated Domain)\n[{pr_lbl}]", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)

    # Panel 4: Ear Detections & Confidence Scores
    axes[3].imshow(canvas_rgb)
    if ear_annotated:
        for gx1, gy1, gx2, gy2 in gt_ear_boxes:
            rect_gt = patches.Rectangle(
                (gx1, gy1),
                max(1.0, gx2 - gx1),
                max(1.0, gy2 - gy1),
                linewidth=1.8,
                edgecolor="#38BDF8",
                facecolor="none",
                linestyle="--",
            )
            axes[3].add_patch(rect_gt)
    placed_labels: List[Tuple[float, float]] = []
    for idx, ((px1, py1, px2, py2), sc) in enumerate(zip(pred_ear_boxes, pred_ear_scores), start=1):
        rect_pr = patches.Rectangle(
            (px1, py1),
            max(1.0, px2 - px1),
            max(1.0, py2 - py1),
            linewidth=2.2,
            edgecolor="#22C55E",
            facecolor="none",
        )
        axes[3].add_patch(rect_pr)
        lx = max(2.0, min(420.0, px1 + 2.0))
        ly = max(16.0, py1 - 5.0)
        for prev_x, prev_y in placed_labels:
            if abs(lx - prev_x) < 95.0 and abs(ly - prev_y) < 18.0:
                ly = max(16.0, prev_y - 19.0)
        placed_labels.append((lx, ly))
        axes[3].text(
            lx,
            ly,
            f"Ear #{idx} ({sc:.2f})",
            fontsize=8.0,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#15803D", edgecolor="none", alpha=0.88),
        )

    if ear_annotated and ear_tp_fp_fn is not None:
        tp, fp, fn = ear_tp_fp_fn
        det_sub = f"GT={len(gt_ear_boxes)} | Pred={len(pred_ear_boxes)} | TP={tp} FP={fp} FN={fn}"
    else:
        det_sub = f"Pred={len(pred_ear_boxes)} | Ear GT: Not Annotated (seed source)"
    axes[3].set_title(f"4. Ear Detection (thresh=0.42)\n{det_sub}", fontsize=9.5, fontweight="bold", color="#0F172A", pad=8)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(1.0)

    # Header bar
    dice_str = f"{mean_dice:.4f}" if mean_dice is not None else "N/A"
    iou_str = f"{mean_iou:.4f}" if mean_iou is not None else "N/A"
    if cob_fill.get("assessable"):
        cob_str = (
            f"Approx Cob Fill: {cob_fill['filled_pct']:.1f}% filled | "
            f"{cob_fill['empty_pct']:.1f}% empty"
        )
    else:
        cob_str = "Cob Fill: not_assessable"

    fig.suptitle(
        f"{image_id}  |  Source: {source_dataset}  |  Latency: {inference_ms:.1f} ms  |  "
        f"Supported Mean Dice: {dice_str} (IoU: {iou_str})  |  {cob_str}",
        fontsize=11.0,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )

    # Color legend for active supported classes + explicit Box legend
    legend_classes = sorted(set(gt_present) | set(pred_present), key=lambda x: SUPPORTED_CLASS_NAMES.index(x))
    legend_handles = [
        patches.Patch(
            facecolor=tuple(c / 255.0 for c in SUPPORTED_CLASS_COLORS[cname]),
            edgecolor="#334155",
            label=cname,
        )
        for cname in legend_classes
    ]
    if ear_annotated:
        legend_handles.append(patches.Patch(facecolor="none", edgecolor="#38BDF8", linestyle="--", linewidth=1.8, label="Ear GT Box"))
    legend_handles.append(patches.Patch(facecolor="none", edgecolor="#22C55E", linewidth=2.0, label="Ear Pred Box"))

    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.055),
            ncol=min(len(legend_handles), 8),
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
            fontsize=8.5,
        )

    omitted_note = (
        f"Weak/limited GT labels present in raw file but excluded from reliable claims: {', '.join(gt_omitted_classes)}."
        if gt_omitted_classes
        else ""
    )
    fig.text(
        0.5,
        0.014,
        "Scope Guardrail: per_ear_seed_fill=not_assessable (no paired ear+seed GT)  |  whole_plant_det=disabled (0 GT)  |  "
        f"underdeveloped/damaged omitted from supported claims. {omitted_note}",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_html_report(
    out_path: Path,
    test_eval: Dict[str, Any],
    timing_stats: Dict[str, Any],
    sample_rows: List[Dict[str, Any]],
    checkpoint_rel: str,
    config_rel: str,
) -> None:
    """Builds a clean, self-contained executive HTML demonstration report."""
    ear_det = test_eval["ear_detection"]
    per_cls = test_eval["per_class_segmentation"]
    dmg_dom = test_eval["damage_domain_breakdown"]

    supported_rows_html = []
    for cname in SUPPORTED_CLASS_NAMES:
        m = per_cls[cname]
        swatch = _rgb_to_hex(SUPPORTED_CLASS_COLORS[cname])
        dice_v = f"{m['dice']:.4f}" if m.get("dice") is not None else "N/A"
        iou_v = f"{m['iou']:.4f}" if m.get("iou") is not None else "N/A"
        supported_rows_html.append(
            f"<tr>"
            f"<td><span class='swatch' style='background:{swatch}'></span><code>{html.escape(cname)}</code></td>"
            f"<td><strong>{dice_v}</strong></td>"
            f"<td>{iou_v}</td>"
            f"<td>{m['pos_samples']} / {m['eval_samples']}</td>"
            f"<td><span class='badge badge-ok'>{html.escape(m['status'])}</span></td>"
            f"</tr>"
        )

    limited_items = [
        (
            "underdeveloped_region",
            per_cls["underdeveloped_region"].get("dice"),
            per_cls["underdeveloped_region"].get("iou"),
            f"{per_cls['underdeveloped_region']['pos_samples']} / {per_cls['underdeveloped_region']['eval_samples']}",
            "Weak / Sparse Class (Not Reliable)",
            "Excluded from supported capability claims (0.0010 test Dice due to class imbalance and overlapping polygons).",
        ),
        (
            "damaged_region (cob_seed_domain)",
            dmg_dom["cob_seed_domain"].get("dice"),
            dmg_dom["cob_seed_domain"].get("iou"),
            f"{dmg_dom['cob_seed_domain']['pos_samples']} / {dmg_dom['cob_seed_domain']['eval_samples']}",
            "Domain-Limited (Weak)",
            "Low positive support and merged cob/foliar supervision in v1 weights.",
        ),
        (
            "damaged_region (foliar_stem_domain)",
            dmg_dom["foliar_stem_domain"].get("dice"),
            dmg_dom["foliar_stem_domain"].get("iou"),
            f"{dmg_dom['foliar_stem_domain']['pos_samples']} / {dmg_dom['foliar_stem_domain']['eval_samples']}",
            "Not Available (0 Test Positives)",
            "0 positive foliar/stem damage annotations in held-out test split.",
        ),
        (
            "kernel (generic)",
            per_cls["kernel"].get("dice"),
            per_cls["kernel"].get("iou"),
            f"{per_cls['kernel']['pos_samples']} / {per_cls['kernel']['eval_samples']}",
            "Auxiliary Only (Excluded)",
            "0 positive test instances; kept strictly separate from filled_region.",
        ),
        (
            "plant (whole-plant seg & det)",
            None,
            None,
            "0 / 0",
            "Disabled (0 Annotations)",
            "Supervised plant head disabled across all splits (plant_detection_status=disabled_no_annotations).",
        ),
        (
            "per_ear_seed_fill (% per ear)",
            None,
            None,
            "0 paired",
            "Not Assessable",
            "Existing v1 dataset lacks paired ear-boundary and seed-region annotations; reports per_ear_fill_not_assessable.",
        ),
    ]

    limited_rows_html = []
    for name, d_val, i_val, supp, badge, note in limited_items:
        d_s = f"{d_val:.4f}" if d_val is not None else "N/A"
        i_s = f"{i_val:.4f}" if i_val is not None else "N/A"
        limited_rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(name)}</code></td>"
            f"<td>{d_s}</td>"
            f"<td>{i_s}</td>"
            f"<td>{supp}</td>"
            f"<td><span class='badge badge-warn'>{html.escape(badge)}</span></td>"
            f"<td class='muted'>{html.escape(note)}</td>"
            f"</tr>"
        )

    cards_html = []
    for row in sample_rows:
        cob_badge = (
            f"<span class='badge badge-info'>Approx Cob Surface: {row['approx_filled_pct']}% filled / "
            f"{row['approx_empty_pct']}% empty (approx, non-paired)</span>"
            if row["visible_cob_surface_fill_status"] == "approximate_visible_cob_surface"
            else "<span class='badge badge-muted'>Cob Surface Fill: not_assessable</span>"
        )
        ear_eval_txt = (
            f"GT Ears: {row['gt_ear_count']} | Pred Ears: {row['pred_ear_count']} "
            f"(TP={row['ear_tp_iou50']}, FP={row['ear_fp']}, FN={row['ear_fn']})"
            if row["ear_annotated"]
            else f"Pred Ears: {row['pred_ear_count']} (Ear GT not annotated in seed source)"
        )
        dice_txt = f"{row['image_mean_supported_dice']:.4f}" if row["image_mean_supported_dice"] is not None else "N/A"
        iou_txt = f"{row['image_mean_supported_iou']:.4f}" if row["image_mean_supported_iou"] is not None else "N/A"
        cards_html.append(
            f"""
            <div class="sample-card">
              <div class="sample-header">
                <div>
                  <strong>{html.escape(row['image_id'])}</strong>
                  <span class="pill">{html.escape(row['source_dataset'])}</span>
                </div>
                <div class="sample-metrics">
                  <span>Supported Dice: <strong>{dice_txt}</strong></span>
                  <span>IoU: <strong>{iou_txt}</strong></span>
                  <span>Latency: <strong>{row['inference_ms']:.1f} ms</strong></span>
                </div>
              </div>
              <img src="visualizations/{html.escape(row['figure_name'])}" alt="{html.escape(row['image_id'])} comparison" loading="lazy" />
              <div class="sample-meta">
                <div><strong>Ear Detection:</strong> {html.escape(ear_eval_txt)} {(' | Conf: ' + html.escape(row['ear_confidences'])) if row['ear_confidences'] else ''}</div>
                <div>{cob_badge} <span class="badge badge-warn">per_ear_seed_fill: {html.escape(row['per_ear_seed_fill_status'])}</span> <span class="badge badge-warn">plant_det: {html.escape(row['plant_detection_status'])}</span></div>
                <div class="obs"><strong>Observation:</strong> {html.escape(row['top_observation'])}</div>
              </div>
            </div>
            """
        )

    generated_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Corn Phenotyping Model 3 — Management Visual Evaluation (v1)</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --text: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --accent: #0f766e;
  }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    margin: 0;
    padding: 28px;
    line-height: 1.5;
  }}
  .container {{ max-width: 1320px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #0f172a, #134e4a);
    color: #fff;
    padding: 26px 30px;
    border-radius: 12px;
    margin-bottom: 22px;
  }}
  .hero h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  .hero p {{ margin: 0; color: #cbd5e1; font-size: 14px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }}
  .kpi .label {{ font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: var(--text); margin-top: 4px; }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .panel {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 20px 22px;
    margin-bottom: 22px;
  }}
  .panel h2 {{ margin: 0 0 12px 0; font-size: 18px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
  .warning-box {{
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-left: 5px solid #d97706;
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 22px;
    font-size: 13.5px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  .swatch {{ display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 7px; vertical-align: middle; border: 1px solid #334155; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }}
  .badge-ok {{ background: #dcfce7; color: #166534; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .badge-info {{ background: #e0f2fe; color: #075985; }}
  .badge-muted {{ background: #f1f5f9; color: #475569; }}
  .pill {{ background: #e2e8f0; color: #1e293b; padding: 2px 8px; border-radius: 6px; font-size: 12px; margin-left: 8px; }}
  .muted {{ color: var(--muted); font-size: 12.5px; }}
  .sample-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 18px;
  }}
  .sample-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 10px;
  }}
  .sample-metrics {{ display: flex; gap: 16px; font-size: 13px; color: #334155; }}
  .sample-card img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--border); }}
  .sample-meta {{ margin-top: 10px; font-size: 13px; display: grid; gap: 6px; }}
  .obs {{ color: #334155; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12.5px; }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <h1>Corn Phenotyping Model 3 — Held-Out Test Evaluation &amp; Visual Demonstration</h1>
    <p>Checkpoint: <code>{html.escape(checkpoint_rel)}</code> (Epoch 20 Best) &nbsp;|&nbsp; Config: <code>{html.escape(config_rel)}</code> &nbsp;|&nbsp; Generated: {generated_ts}</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">Held-Out Test Headline Dice</div>
      <div class="val">{test_eval['mean_active_dice']:.4f}</div>
      <div class="sub">Mean Active IoU: {test_eval['mean_active_iou']:.4f} (108 test images)</div>
    </div>
    <div class="kpi">
      <div class="label">Ear Detection (Test Split)</div>
      <div class="val">F1 {ear_det['f1']:.4f}</div>
      <div class="sub">P={ear_det['precision']:.4f} | R={ear_det['recall']:.4f} | AP50={ear_det['ap50']:.4f}</div>
    </div>
    <div class="kpi">
      <div class="label">Filled Seed Region Dice</div>
      <div class="val">{per_cls['filled_region']['dice']:.4f}</div>
      <div class="sub">IoU: {per_cls['filled_region']['iou']:.4f} (46/51 positive images)</div>
    </div>
    <div class="kpi">
      <div class="label">Inference Speed ({html.escape(timing_stats['device'].upper())})</div>
      <div class="val">{timing_stats['mean_ms']:.1f} ms</div>
      <div class="sub">Median {timing_stats['median_ms']:.1f} ms | Min {timing_stats['min_ms']:.1f} / Max {timing_stats['max_ms']:.1f} ms</div>
    </div>
  </div>

  <div class="warning-box">
    <strong>Explicit Capability Boundaries &amp; Limitations:</strong>
    Model weights and frozen inference thresholds (<code>ear_det=0.42</code>, <code>nms_iou=0.25</code>, <code>min_cls=0.40</code>, mutual exclusion across seed classes) were used unmodified without tuning on test data.
    <strong>Do not present as reliable capabilities:</strong>
    (1) <code>per_ear_seed_fill</code> (always <code>per_ear_fill_not_assessable</code> — zero paired ear-boundary + seed-region annotations in v1);
    (2) whole-plant detection <code>plant</code> (disabled, 0 annotations across all splits);
    (3) <code>underdeveloped_region</code> (0.0010 test Dice);
    (4) <code>damaged_region</code> (0.0848 combined test Dice, domain-limited across cob vs. foliar/stem); and
    (5) generic <code>kernel</code> (0 test positive support).
    Whole-image approximate <code>visible_cob_surface_fill</code> is reported only when a contiguous cob region satisfies dominance (&ge;0.70), area (&ge;2000 px), seed-pixel (&ge;500 px), and confidence (&ge;0.55) checks; otherwise <code>not_assessable</code>.
  </div>

  <div class="panel">
    <h2>Held-Out Test Split — Supported Classes (108 Images)</h2>
    <table>
      <thead>
        <tr><th>Supported Class</th><th>Test Dice</th><th>Test IoU</th><th>Pos / Eval Images</th><th>Evaluation Status</th></tr>
      </thead>
      <tbody>
        {''.join(supported_rows_html)}
      </tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Weak, Domain-Limited &amp; Unsupported Capabilities</h2>
    <table>
      <thead>
        <tr><th>Capability / Class</th><th>Test Dice</th><th>Test IoU</th><th>Test Support</th><th>Status</th><th>Limitation</th></tr>
      </thead>
      <tbody>
        {''.join(limited_rows_html)}
      </tbody>
    </table>
  </div>

  <div class="panel">
    <h2>Representative Held-Out Test Visual Comparisons ({len(sample_rows)} Samples)</h2>
    <p class="muted">Panels show: (1) Original 512&times;512 letterboxed image, (2) Supported Ground-Truth segmentation, (3) Supported Predicted segmentation, and (4) Ear detection bounding boxes + confidence scores. Full per-image CSV metrics are saved in <code>per_image_predictions.csv</code>.</p>
    {''.join(cards_html)}
  </div>
</div>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Management Visual Demo for Corn Model 3")
    parser.add_argument("--config", default="corn_phenotyping/configs/model3_unified.yaml")
    parser.add_argument(
        "--checkpoint",
        default="corn_phenotyping/segmentation/checkpoints/run_v1_retrain_20261125/corn_model3_unified_best.pt",
    )
    parser.add_argument(
        "--test-eval-json",
        default="logs/model3_unified/run_v1_retrain_20261125/test_evaluation.json",
    )
    parser.add_argument("--output-dir", default="management_demo_v1")
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-samples", type=int, default=15)
    args = parser.parse_args()

    cfg_path = resolve_repo_path(args.config)
    ckpt_path = resolve_repo_path(args.checkpoint)
    test_eval_path = resolve_repo_path(args.test_eval_json)
    out_dir = resolve_repo_path(args.output_dir)
    vis_dir = out_dir / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ds_root = resolve_repo_path(cfg["dataset"]["root"])
    test_ds = UnifiedCornModel3Dataset(
        dataset_root=ds_root,
        split="test",
        image_size=int(cfg["dataset"]["image_size"]),
        is_training=False,
    )

    predictor = UnifiedCornModel3Predictor(
        config_path=cfg_path,
        checkpoint_path=ckpt_path,
        device=args.device,
    )
    if not predictor.is_ready or predictor.model is None:
        raise RuntimeError(f"Checkpoint unavailable for management demo: {ckpt_path}")

    # Load existing aggregate test evaluation report (or compute read-only if absent)
    if test_eval_path.exists():
        test_eval = json.loads(test_eval_path.read_text(encoding="utf-8"))
    else:
        from torch.utils.data import DataLoader

        loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=0, collate_fn=unified_collate_fn)
        arch_cfg = cfg["architecture"]
        inf_cfg = cfg["inference"]
        eval_cfg = cfg.get("evaluation", {})
        criterion = SourceAwareMaskedLoss(
            fcos_strides=tuple(arch_cfg["fcos_strides"]),
            fcos_scale_ranges=tuple(tuple(r) for r in arch_cfg["fcos_scale_ranges"]),
            loss_weights=cfg["loss_weights"],
            enable_plant_head=predictor.model.enable_plant_head,
        )
        test_eval = evaluate_model(
            predictor.model,
            loader,
            criterion,
            predictor.device,
            seg_threshold=float(inf_cfg.get("seg_threshold", 0.45)),
            ear_det_threshold=float(inf_cfg.get("ear_det_threshold", 0.42)),
            ear_nms_iou=float(inf_cfg.get("ear_nms_iou", 0.25)),
            ear_min_cls_score=float(inf_cfg.get("ear_min_cls_score", 0.40)),
            seed_mutual_exclusion=bool(inf_cfg.get("seed_mutual_exclusion", True)),
            seed_thresholds=inf_cfg.get("seed_thresholds"),
            excluded_headline_classes=tuple(eval_cfg.get("exclude_from_headline_metrics", ["plant", "kernel"])),
            use_amp=(predictor.device.type == "cuda" and bool(cfg.get("training", {}).get("amp", True))),
        )

    selected_indices = select_representative_test_indices(test_ds, num_samples=args.num_samples)

    # Warmup (2 calls excluded from timing statistics)
    first_img_path = test_ds._records[selected_indices[0]]["img_path"]
    for _ in range(2):
        _ = predictor.analyze_image(first_img_path)
    if predictor.device.type == "cuda":
        torch.cuda.synchronize()

    inf_cfg = predictor.inf_cfg
    seg_thresh = float(inf_cfg.get("seg_threshold", 0.45))
    seed_mutual = bool(inf_cfg.get("seed_mutual_exclusion", True))
    seed_thresholds = inf_cfg.get("seed_thresholds")
    ear_thresh = float(inf_cfg.get("ear_det_threshold", 0.42))
    ear_nms = float(inf_cfg.get("ear_nms_iou", 0.25))
    ear_min_cls = float(inf_cfg.get("ear_min_cls_score", 0.40))

    sample_rows: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    for idx in selected_indices:
        rec = test_ds._records[idx]
        sample = test_ds[idx]
        img_path: Path = rec["img_path"]
        image_id = test_ds.ann_files[idx].stem

        if predictor.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = predictor.analyze_image(img_path)
        if predictor.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        # Render exact canvas-aligned segmentation masks & boxes using the exact predictor config
        canvas_rgb, lb_meta = _letterbox_raw_uint8(img_path, predictor.image_size)
        nw_i = max(1, int(round(lb_meta["orig_w"] * lb_meta["scale"])))
        nh_i = max(1, int(round(lb_meta["orig_h"] * lb_meta["scale"])))
        roi_bounds = (
            lb_meta["pad_x"],
            lb_meta["pad_y"],
            lb_meta["pad_x"] + nw_i,
            lb_meta["pad_y"] + nh_i,
        )
        with torch.no_grad():
            pil_img = Image.open(img_path).convert("RGB")
            tensor, _ = predictor._preprocess(pil_img)
            outputs = predictor.model(tensor)
            seg_probs_t = torch.sigmoid(outputs["seg_logits"].float())
            if seed_mutual:
                seg_masks_t = apply_seed_mutual_exclusion(
                    seg_probs_t, default_threshold=seg_thresh, seed_thresholds=seed_thresholds
                )
            else:
                seg_masks_t = (seg_probs_t >= seg_thresh).to(dtype=torch.uint8)
            e_dets = predictor.model.decode_detections(
                outputs["ear_det"],
                image_hw=(predictor.image_size, predictor.image_size),
                score_thresh=ear_thresh,
                nms_iou=ear_nms,
                min_cls_score=ear_min_cls,
            )[0]

        pred_masks_np = seg_masks_t.squeeze(0).cpu().numpy().astype(np.float32)
        gt_masks_np = sample["seg_masks"].cpu().numpy()
        seg_valid_np = sample["seg_valid_mask"].cpu().numpy()
        avail_np = sample["class_avail_mask"].cpu().numpy()

        gt_ear_boxes_t = sample["ear_boxes"]
        pred_ear_boxes_t = e_dets["boxes"].cpu()
        pred_ear_scores_t = e_dets["scores"].cpu()

        ear_annotated = bool(avail_np[1] > 0.5)
        ear_tp_fp_fn = (
            _compute_image_ear_matches(gt_ear_boxes_t, pred_ear_boxes_t, pred_ear_scores_t)
            if ear_annotated
            else None
        )

        per_cls_dice, mean_d, mean_i = _compute_image_supported_metrics(gt_masks_np, pred_masks_np, seg_valid_np)

        # Note any weak/excluded GT labels present in raw file so viewers are never misled
        gt_omitted: List[str] = []
        for ex_name in ("underdeveloped_region", "damaged_region", "kernel"):
            ex_id = UNIFIED_CLASSES.index(ex_name)
            if seg_valid_np[ex_id] > 0.5 and gt_masks_np[ex_id].sum() > 0:
                gt_omitted.append(ex_name)

        fig_name = f"{image_id}_comparison.png"
        cob_fill = result["visible_cob_surface_fill"]
        render_comparison_figure(
            out_path=vis_dir / fig_name,
            image_id=image_id,
            source_dataset=rec["source_dataset"],
            canvas_rgb=canvas_rgb,
            roi_bounds=roi_bounds,
            gt_masks=gt_masks_np,
            pred_masks=pred_masks_np,
            seg_valid=seg_valid_np,
            ear_annotated=ear_annotated,
            gt_ear_boxes=gt_ear_boxes_t.numpy(),
            pred_ear_boxes=pred_ear_boxes_t.numpy(),
            pred_ear_scores=pred_ear_scores_t.numpy(),
            ear_tp_fp_fn=ear_tp_fp_fn,
            inference_ms=elapsed_ms,
            mean_dice=mean_d,
            mean_iou=mean_i,
            cob_fill=cob_fill,
            gt_omitted_classes=gt_omitted,
        )

        ear_confs = ";".join(f"{float(s):.3f}" for s in pred_ear_scores_t.tolist())
        gt_supported_present = [
            cname for cid, cname in zip(SUPPORTED_CLASS_IDS, SUPPORTED_CLASS_NAMES)
            if seg_valid_np[cid] > 0.5 and gt_masks_np[cid].sum() > 0
        ]
        pred_supported_present = [
            cname for cid, cname in zip(SUPPORTED_CLASS_IDS, SUPPORTED_CLASS_NAMES)
            if pred_masks_np[cid].sum() > 0
        ]

        row: Dict[str, Any] = {
            "image_id": image_id,
            "image_file": rec["output_image"],
            "source_dataset": rec["source_dataset"],
            "inference_ms": round(elapsed_ms, 2),
            "gt_supported_classes": "|".join(gt_supported_present),
            "pred_supported_classes": "|".join(pred_supported_present),
            "ear_annotated": ear_annotated,
            "gt_ear_count": int(gt_ear_boxes_t.shape[0]) if ear_annotated else "not_annotated",
            "pred_ear_count": int(pred_ear_boxes_t.shape[0]),
            "ear_confidences": ear_confs,
            "ear_tp_iou50": ear_tp_fp_fn[0] if ear_tp_fp_fn is not None else "not_annotated",
            "ear_fp": ear_tp_fp_fn[1] if ear_tp_fp_fn is not None else "not_annotated",
            "ear_fn": ear_tp_fp_fn[2] if ear_tp_fp_fn is not None else "not_annotated",
            "per_ear_seed_fill_status": result["per_ear_seed_fill_status"],
            "visible_cob_surface_fill_status": cob_fill["status"],
            "approx_filled_pct": cob_fill["filled_pct"] if cob_fill.get("assessable") else "not_assessable",
            "approx_empty_pct": cob_fill["empty_pct"] if cob_fill.get("assessable") else "not_assessable",
            "approx_underdeveloped_pct_unreliable": cob_fill["underdeveloped_pct"] if cob_fill.get("assessable") else "not_assessable",
            "plant_detection_status": result["plant_detection_status"],
            "image_mean_supported_dice": mean_d,
            "image_mean_supported_iou": mean_i,
            "figure_name": fig_name,
            "top_observation": " | ".join(result.get("observations", [])[:3]),
        }
        for cname in SUPPORTED_CLASS_NAMES:
            row[f"dice_{cname}"] = per_cls_dice[cname]
        sample_rows.append(row)

    # Save CSV
    csv_fields = [
        "image_id",
        "image_file",
        "source_dataset",
        "inference_ms",
        "gt_supported_classes",
        "pred_supported_classes",
        "ear_annotated",
        "gt_ear_count",
        "pred_ear_count",
        "ear_confidences",
        "ear_tp_iou50",
        "ear_fp",
        "ear_fn",
        "per_ear_seed_fill_status",
        "visible_cob_surface_fill_status",
        "approx_filled_pct",
        "approx_empty_pct",
        "approx_underdeveloped_pct_unreliable",
        "plant_detection_status",
        "image_mean_supported_dice",
        "image_mean_supported_iou",
        *[f"dice_{cname}" for cname in SUPPORTED_CLASS_NAMES],
        "top_observation",
        "figure_name",
    ]
    csv_path = out_dir / "per_image_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in sample_rows:
            writer.writerow({k: ("" if r[k] is None else r[k]) for k in csv_fields})

    timing_stats = {
        "device": str(predictor.device),
        "warmup_runs_excluded": 2,
        "num_timed_images": len(latencies_ms),
        "mean_ms": round(float(np.mean(latencies_ms)), 2),
        "median_ms": round(float(np.median(latencies_ms)), 2),
        "min_ms": round(float(np.min(latencies_ms)), 2),
        "max_ms": round(float(np.max(latencies_ms)), 2),
    }

    summary_payload = {
        "checkpoint": str(ckpt_path.relative_to(REPO_ROOT)),
        "config": str(cfg_path.relative_to(REPO_ROOT)),
        "timing_stats": timing_stats,
        "aggregate_test_evaluation": test_eval,
        "selected_image_ids": [r["image_id"] for r in sample_rows],
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    _render_html_report(
        out_path=out_dir / "index.html",
        test_eval=test_eval,
        timing_stats=timing_stats,
        sample_rows=sample_rows,
        checkpoint_rel=str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        config_rel=str(cfg_path.relative_to(REPO_ROOT)).replace("\\", "/"),
    )

    readme_text = f"""# Corn Phenotyping Model 3 — Management Visual Demonstration (`management_demo_v1`)

Generated using the Epoch 20 trained checkpoint without modifying model weights, frozen validation-tuned thresholds, datasets, Model 1, Model 2, or baseline evaluation reports.

## Contents
- `index.html` — Executive visual report with aggregate held-out test metrics (108 images), class-wise Dice/IoU, explicit limitations, inference latency summary, and all 15 side-by-side comparisons.
- `per_image_predictions.csv` — Per-image inference outputs, latencies (`ms`), source-aware ear TP/FP/FN, approximate cob-surface fill status, and per-class Dice scores for the 15 test images.
- `summary_metrics.json` — Machine-readable aggregate test report and inference timing summary.
- `visualizations/*.png` — 15 four-panel comparison figures (`Original | Ground Truth | Predicted Segmentation | Ear Detection + Confidence`).

## Exact Commands to Reproduce
Run from the project root (`c:\\Users\\vyasn\\OneDrive\\Desktop\\Disease_prediction`):

```powershell
# 1. Regenerate the complete visual demonstration package (uses RTX 3050 CUDA if available)
venv\\Scripts\\python.exe corn_phenotyping/evaluation/generate_management_demo.py `
  --config corn_phenotyping/configs/model3_unified.yaml `
  --checkpoint corn_phenotyping/segmentation/checkpoints/run_v1_retrain_20261125/corn_model3_unified_best.pt `
  --test-eval-json logs/model3_unified/run_v1_retrain_20261125/test_evaluation.json `
  --output-dir management_demo_v1

# 2. (Optional) Re-run full held-out test split evaluation independently
venv\\Scripts\\python.exe corn_phenotyping/evaluation/eval_unified_model3.py `
  --config corn_phenotyping/configs/model3_unified.yaml `
  --checkpoint corn_phenotyping/segmentation/checkpoints/run_v1_retrain_20261125/corn_model3_unified_best.pt `
  --split test `
  --out-json logs/model3_unified/run_v1_retrain_20261125/test_evaluation.json

# 3. Verify automated Model 3 test suite
python -m pytest corn_phenotyping/tests/test_unified_model3.py -v
```

## Provenance & Capability Scope
- **Checkpoint:** `{str(ckpt_path.relative_to(REPO_ROOT)).replace(chr(92), '/')}` (`Epoch 20`, `composite_val_score=0.4657`)
- **Inference Config:** `{str(cfg_path.relative_to(REPO_ROOT)).replace(chr(92), '/')}` (`ear_det_threshold=0.42`, `ear_nms_iou=0.25`, `ear_min_cls_score=0.40`, `seed_mutual_exclusion=true`)
- **Supported Classes Shown:** `ear`, `filled_region`, `empty_region`, `leaf`, `stem`, `silk`, `husk`, `tassel`, `disease_region`
- **Excluded / Marked Non-Assessable:** `plant` (`disabled_no_annotations`), `per_ear_seed_fill` (`per_ear_fill_not_assessable` — 0 paired ear+seed labels), `underdeveloped_region` (`0.0010` test Dice), `damaged_region` (`0.0848` domain-limited test Dice), `kernel` (`0` test positive instances).
"""
    (out_dir / "README.md").write_text(readme_text, encoding="utf-8")

    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "visualizations_generated": len(sample_rows),
                "timing_stats": timing_stats,
                "csv_path": str(csv_path),
                "html_path": str(out_dir / "index.html"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
