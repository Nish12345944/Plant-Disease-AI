#!/usr/bin/env python3
"""
Corn Plant Phenotyping - Phase 3B: Tassel Segmentation Evaluation
Evaluates the best trained LightweightTasselUNet checkpoint on:
  1. MTC-303 Validation Set (61 samples)
  2. Untouched maize-Redmi-61 External Test Set (61 samples)

Generates quantitative metrics (Dice, IoU, Precision, Recall) and qualitative overlays.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import torch
import torchvision.transforms.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from corn_phenotyping.segmentation.model import LightweightTasselUNet
from corn_phenotyping.segmentation.metrics import compute_binary_metrics


def evaluate_dataset(model, manifest_path: str, device, target_size: int = 256, threshold: float = 0.5):
    df = pd.read_csv(manifest_path)
    records = df.to_dict("records")

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)

    per_image_results = []
    qualitative_samples = []

    model.eval()
    with torch.no_grad():
        for idx, rec in enumerate(records):
            img_p = Path(rec["relative_image_path"])
            mask_p = Path(rec["relative_mask_path"])

            img_pil = Image.open(img_p).convert("RGB")
            mask_pil = Image.open(mask_p).convert("L")

            orig_w, orig_h = img_pil.size

            img_resized = img_pil.resize((target_size, target_size), Image.BILINEAR)
            mask_resized = mask_pil.resize((target_size, target_size), Image.NEAREST)

            img_np = np.array(img_resized, dtype=np.float32) / 255.0
            mask_np = (np.array(mask_resized, dtype=np.uint8) > 127).astype(np.float32)

            img_t = torch.from_numpy(img_np).permute(2, 0, 1).to(device)
            mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(device)

            img_norm = (img_t - mean) / std

            logits = model(img_norm.unsqueeze(0))
            probs = torch.sigmoid(logits).squeeze(0)  # [1, H, W]

            metrics = compute_binary_metrics(probs, mask_t, threshold=threshold)
            metrics["image_id"] = rec["image_id"]
            metrics["filename"] = rec.get("filename", Path(rec["relative_image_path"]).name)
            metrics["original_resolution"] = f"{orig_w}x{orig_h}"

            per_image_results.append(metrics)

            # Keep sample for visualization (e.g. every 15th sample)
            if idx in [0, 15, 30, 45, 60] or len(qualitative_samples) < 5:
                pred_binary_np = (probs.squeeze(0).cpu().numpy() >= threshold).astype(np.uint8) * 255
                qualitative_samples.append({
                    "image_id": rec["image_id"],
                    "img_resized": img_resized,
                    "gt_mask": mask_resized,
                    "pred_mask": Image.fromarray(pred_binary_np, mode="L"),
                    "dice": metrics["dice"],
                    "iou": metrics["iou"]
                })

    # Compute aggregate statistics
    dices = [m["dice"] for m in per_image_results]
    ious = [m["iou"] for m in per_image_results]
    precs = [m["precision"] for m in per_image_results]
    recs = [m["recall"] for m in per_image_results]
    fg_props = [m["foreground_proportion"] for m in per_image_results]

    summary = {
        "sample_count": len(records),
        "dice": {
            "mean": float(np.mean(dices)),
            "std": float(np.std(dices)),
            "median": float(np.median(dices)),
            "min": float(np.min(dices)),
            "max": float(np.max(dices))
        },
        "iou": {
            "mean": float(np.mean(ious)),
            "std": float(np.std(ious)),
            "median": float(np.median(ious)),
            "min": float(np.min(ious)),
            "max": float(np.max(ious))
        },
        "precision": {
            "mean": float(np.mean(precs)),
            "std": float(np.std(precs)),
            "median": float(np.median(precs))
        },
        "recall": {
            "mean": float(np.mean(recs)),
            "std": float(np.std(recs)),
            "median": float(np.median(recs))
        },
        "foreground_proportion": {
            "mean": float(np.mean(fg_props)),
            "min": float(np.min(fg_props)),
            "max": float(np.max(fg_props))
        }
    }

    return summary, per_image_results, qualitative_samples


def create_overlay_contact_sheet(samples, output_path: str, title: str):
    """
    Creates a visual contact sheet with columns:
    [Image] [Ground Truth Mask] [Predicted Mask] [Overlay]
    """
    row_height = 256
    col_width = 256
    num_samples = len(samples)
    header_height = 40
    sheet_w = col_width * 4
    sheet_h = header_height + num_samples * row_height

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(30, 30, 30))
    draw = ImageDraw.Draw(sheet)

    # Headers
    headers = ["1. Original Image", "2. Ground Truth Mask", "3. Predicted Mask", "4. Overlay (Green=Pred, Red=GT)"]
    for c, h_text in enumerate(headers):
        draw.text((c * col_width + 10, 10), h_text, fill=(240, 240, 240))

    for r_idx, s in enumerate(samples):
        y_offset = header_height + r_idx * row_height

        img = s["img_resized"]
        gt = s["gt_mask"].convert("RGB")
        pred = s["pred_mask"].convert("RGB")

        # Create colored overlay:
        # Green = Predicted foreground, Red = GT foreground, Yellow = True Positive
        img_np = np.array(img).astype(np.float32)
        gt_arr = np.array(s["gt_mask"]) > 127
        pred_arr = np.array(s["pred_mask"]) > 127

        overlay_np = img_np.copy()
        # False Positive (pred only) -> Blue/Cyan
        overlay_np[pred_arr & ~gt_arr] = [0, 220, 255]
        # False Negative (gt only) -> Red
        overlay_np[gt_arr & ~pred_arr] = [255, 60, 60]
        # True Positive (both) -> Lime Green
        overlay_np[pred_arr & gt_arr] = [50, 255, 50]

        overlay_img = Image.fromarray(np.uint8(overlay_np))

        sheet.paste(img, (0 * col_width, y_offset))
        sheet.paste(gt, (1 * col_width, y_offset))
        sheet.paste(pred, (2 * col_width, y_offset))
        sheet.paste(overlay_img, (3 * col_width, y_offset))

        # Add metric tag on image
        tag_text = f"Dice: {s['dice']:.3f} | IoU: {s['iou']:.3f}"
        draw.text((10, y_offset + 10), tag_text, fill=(255, 255, 0))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    print(f"Saved qualitative overlay sheet to {output_path}")


def main():
    print("=" * 70)
    print("Corn Plant Phenotyping - Phase 3B: Tassel Segmentation Evaluation")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoint_path = Path("corn_phenotyping/segmentation/checkpoints/tassel_unet_best.pt")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = LightweightTasselUNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Loaded model from epoch {checkpoint.get('epoch', 'N/A')} with train-best Dice: {checkpoint.get('best_metrics', {}).get('val_dice', 'N/A'):.4f}")

    # 1. Evaluate on MTC-303 Validation Set
    val_manifest = "corn_phenotyping/datasets/splits/tassel_mtc303_val.csv"
    print(f"\nEvaluating MTC-303 Validation Set ({val_manifest})...")
    mtc_summary, mtc_per_image, mtc_samples = evaluate_dataset(model, val_manifest, device)

    # 2. Evaluate on untouched maize-Redmi-61 External Test Set
    redmi_manifest = "corn_phenotyping/datasets/splits/tassel_redmi61_external_test.csv"
    print(f"\nEvaluating maize-Redmi-61 External Test Set ({redmi_manifest})...")
    redmi_summary, redmi_per_image, redmi_samples = evaluate_dataset(model, redmi_manifest, device)

    # Save visual overlays
    figures_dir = Path("corn_phenotyping/reports/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)
    create_overlay_contact_sheet(mtc_samples[:4], str(figures_dir / "tassel_mtc303_val_overlays.png"), "MTC-303 Validation")
    create_overlay_contact_sheet(redmi_samples[:4], str(figures_dir / "tassel_redmi61_overlays.png"), "Redmi-61 External Test")

    # Save full evaluation JSON
    eval_results = {
        "evaluation_timestamp": "2026-11-19",
        "checkpoint": str(checkpoint_path),
        "best_epoch": checkpoint.get("epoch"),
        "mtc303_validation": mtc_summary,
        "redmi61_external_test": redmi_summary
    }

    eval_json_path = Path("corn_phenotyping/reports/tassel_evaluation_results.json")
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)

    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"MTC-303 Validation (61 images):")
    print(f"  Dice:      {mtc_summary['dice']['mean']:.4f} +/- {mtc_summary['dice']['std']:.4f} (median: {mtc_summary['dice']['median']:.4f})")
    print(f"  IoU:       {mtc_summary['iou']['mean']:.4f} +/- {mtc_summary['iou']['std']:.4f} (median: {mtc_summary['iou']['median']:.4f})")
    print(f"  Precision: {mtc_summary['precision']['mean']:.4f}")
    print(f"  Recall:    {mtc_summary['recall']['mean']:.4f}")
    print(f"  Foreground Proportion: {mtc_summary['foreground_proportion']['mean']*100:.2f}%")

    print(f"\nmaize-Redmi-61 External Test (61 images - UNTOUCHED DOMAIN):")
    print(f"  Dice:      {redmi_summary['dice']['mean']:.4f} +/- {redmi_summary['dice']['std']:.4f} (median: {redmi_summary['dice']['median']:.4f})")
    print(f"  IoU:       {redmi_summary['iou']['mean']:.4f} +/- {redmi_summary['iou']['std']:.4f} (median: {redmi_summary['iou']['median']:.4f})")
    print(f"  Precision: {redmi_summary['precision']['mean']:.4f}")
    print(f"  Recall:    {redmi_summary['recall']['mean']:.4f}")
    print(f"  Foreground Proportion: {redmi_summary['foreground_proportion']['mean']*100:.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
