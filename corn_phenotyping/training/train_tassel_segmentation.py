#!/usr/bin/env python3
"""
Corn Plant Phenotyping - Phase 3B: Train Tassel Semantic Segmentation Baseline
Trains LightweightTasselUNet on MTC-303 and evaluates on the validation split.
"""

import os
import sys
import json
import time
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from corn_phenotyping.segmentation.model import LightweightTasselUNet
from corn_phenotyping.segmentation.dataset import TasselSegmentationDataset
from corn_phenotyping.segmentation.metrics import CombinedBCEDiceLoss, compute_binary_metrics


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    num_batches = len(loader)

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(1, num_batches)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_metrics = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += loss.item()

            probs = torch.sigmoid(logits)

            # Compute metrics per sample in the batch
            for b in range(images.size(0)):
                m = compute_binary_metrics(probs[b], masks[b])
                all_metrics.append(m)

    avg_loss = total_loss / max(1, len(loader))
    avg_dice = float(np.mean([m["dice"] for m in all_metrics]))
    avg_iou = float(np.mean([m["iou"] for m in all_metrics]))
    avg_prec = float(np.mean([m["precision"] for m in all_metrics]))
    avg_rec = float(np.mean([m["recall"] for m in all_metrics]))
    avg_fg = float(np.mean([m["foreground_proportion"] for m in all_metrics]))

    return {
        "val_loss": avg_loss,
        "dice": avg_dice,
        "iou": avg_iou,
        "precision": avg_prec,
        "recall": avg_rec,
        "foreground_proportion": avg_fg
    }


def main():
    print("=" * 70)
    print("Corn Plant Phenotyping - Phase 3B: Tassel Segmentation Baseline Training")
    print("=" * 70)

    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {device}")

    # Paths
    train_manifest = "corn_phenotyping/datasets/splits/tassel_mtc303_train.csv"
    val_manifest = "corn_phenotyping/datasets/splits/tassel_mtc303_val.csv"
    checkpoint_dir = Path("corn_phenotyping/segmentation/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_checkpoint_path = checkpoint_dir / "tassel_unet_best.pt"
    history_path = checkpoint_dir / "tassel_training_history.json"

    # Datasets and Loaders
    train_ds = TasselSegmentationDataset(train_manifest, target_size=256, is_training=True, in_memory=True)
    val_ds = TasselSegmentationDataset(val_manifest, target_size=256, is_training=False, in_memory=True)

    batch_size = 16
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    print(f"Training samples: {len(train_ds)}, Batches per epoch: {len(train_loader)}")
    print(f"Validation samples: {len(val_ds)}, Batches: {len(val_loader)}")

    # Model, Loss, Optimizer, Scheduler
    model = LightweightTasselUNet(in_channels=3, out_channels=1).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    criterion = CombinedBCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    epochs = 15
    lr = 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_dice": [],
        "val_iou": [],
        "val_precision": [],
        "val_recall": [],
        "learning_rates": []
    }

    best_val_dice = -1.0
    best_epoch = -1
    best_metrics = {}

    start_time = time.time()

    print("\nStarting training loop...")
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        curr_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_res = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        ep_time = time.time() - ep_start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_res["val_loss"])
        history["val_dice"].append(val_res["dice"])
        history["val_iou"].append(val_res["iou"])
        history["val_precision"].append(val_res["precision"])
        history["val_recall"].append(val_res["recall"])
        history["learning_rates"].append(curr_lr)

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({ep_time:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_res['val_loss']:.4f} | "
            f"Val Dice: {val_res['dice']:.4f} | "
            f"Val IoU: {val_res['iou']:.4f} | "
            f"Val Prec: {val_res['precision']:.4f} | "
            f"Val Rec: {val_res['recall']:.4f}"
        )

        # Checkpoint selection
        if val_res["dice"] > best_val_dice:
            best_val_dice = val_res["dice"]
            best_epoch = epoch
            best_metrics = {
                "epoch": epoch,
                "val_dice": val_res["dice"],
                "val_iou": val_res["iou"],
                "val_precision": val_res["precision"],
                "val_recall": val_res["recall"],
                "val_loss": val_res["val_loss"],
                "foreground_proportion": val_res["foreground_proportion"]
            }

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_metrics": best_metrics,
                "model_config": {
                    "architecture": "LightweightTasselUNet",
                    "in_channels": 3,
                    "out_channels": 1,
                    "target_size": 256,
                    "total_parameters": total_params
                }
            }, best_checkpoint_path)
            print(f"  -> Saved new best checkpoint to {best_checkpoint_path} (Dice: {best_val_dice:.4f})")

    total_training_time = time.time() - start_time

    # Save history
    history_record = {
        "dataset": "MTC-303",
        "total_epochs": epochs,
        "total_training_time_seconds": total_training_time,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "epoch_history": history
    }

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_record, f, indent=2)

    print("\n" + "=" * 70)
    print(f"Training Complete in {total_training_time:.1f}s ({total_training_time/60:.2f} mins)")
    print(f"Best Validation Epoch: {best_epoch} with Dice: {best_val_dice:.4f}")
    print(f"Best Metrics: IoU={best_metrics['val_iou']:.4f}, Prec={best_metrics['val_precision']:.4f}, Rec={best_metrics['val_recall']:.4f}")
    print(f"Checkpoint: {best_checkpoint_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
