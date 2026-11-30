#!/usr/bin/env python3
"""
Training Pipeline for Integrated Corn Phenotyping Model 3.

Features:
  - Source-aware masked multi-task training (unannotated classes never penalize predictions).
  - Reproducible config (`corn_phenotyping/configs/model3_unified.yaml`) & deterministic seed.
  - RTX 3050 4GB VRAM friendly: EfficientNet-B0+FPN, 512x512, batch_size=4, grad_accum=2, FP16 AMP.
  - Live timestamped `.log` file and epoch-wise `.csv` metrics.
  - Best-checkpoint saving based on composite validation score (seg Dice + ear det F1).
  - Full checkpoint resume support (`--resume`).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from corn_phenotyping.evaluation.eval_unified_model3 import evaluate_model
from corn_phenotyping.segmentation.unified_dataset import UnifiedCornModel3Dataset, unified_collate_fn
from corn_phenotyping.segmentation.unified_losses import SourceAwareMaskedLoss
from corn_phenotyping.segmentation.unified_model3 import UNIFIED_CLASSES, UnifiedCornPhenotypingNet


def resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FlushingFileHandler(logging.FileHandler):
    """FileHandler that flushes and fsyncs every record so live logs persist on crash/interrupt."""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()
        if self.stream is not None and not self.stream.closed:
            try:
                os.fsync(self.stream.fileno())
            except OSError:
                pass


def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("train_unified_model3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = FlushingFileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _get_gpu_mem_mb(device: torch.device, peak: bool = True) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    val = torch.cuda.max_memory_allocated(device) if peak else torch.cuda.memory_allocated(device)
    return round(float(val) / (1024.0 * 1024.0), 1)


def train_one_epoch(
    model: UnifiedCornPhenotypingNet,
    loader: DataLoader,
    criterion: SourceAwareMaskedLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int,
    logger: Optional[logging.Logger] = None,
    epoch: int = 1,
    total_epochs: int = 1,
    lr_now: float = 0.0,
    run_start_time: Optional[float] = None,
    log_interval: int = 50,
) -> Dict[str, float]:
    model.train()
    accum_tensors: Dict[str, torch.Tensor] = {}
    num_batches = len(loader)
    non_blocking = (device.type == "cuda")
    optimizer.zero_grad(set_to_none=True)
    if non_blocking and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    for step_idx, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=non_blocking)
        targets = {
            "seg_masks": batch["seg_masks"].to(device, non_blocking=non_blocking),
            "class_avail_mask": batch["class_avail_mask"].to(device, non_blocking=non_blocking),
            "seg_valid_mask": batch["seg_valid_mask"].to(device, non_blocking=non_blocking),
            "ear_boxes": batch["ear_boxes"],
            "plant_boxes": batch["plant_boxes"],
        }

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss, breakdown_t = criterion(outputs, targets, return_dict_tensors=True)
            loss_scaled = loss / float(grad_accum_steps)

        scaler.scale(loss_scaled).backward()

        is_update_step = ((step_idx + 1) % grad_accum_steps == 0) or (step_idx + 1 == num_batches)
        if is_update_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        for k, v_t in breakdown_t.items():
            accum_tensors[k] = accum_tensors[k] + v_t if k in accum_tensors else v_t

        if logger is not None and (
            (step_idx + 1) == 1
            or (step_idx + 1) % max(1, log_interval) == 0
            or (step_idx + 1) == num_batches
        ):
            running_total = float(accum_tensors["total"].item()) / float(step_idx + 1)
            gpu_mb = _get_gpu_mem_mb(device, peak=True)
            elapsed_s = (time.perf_counter() - run_start_time) if run_start_time is not None else 0.0
            logger.info(
                f"Epoch {epoch:03d}/{total_epochs:03d} | Batch {step_idx + 1:03d}/{num_batches:03d} | "
                f"lr={lr_now:.2e} | train_loss={running_total:.4f} | "
                f"gpu_mem={gpu_mb:.1f}MB | elapsed={elapsed_s:.1f}s"
            )

    return {k: round(float(v_t.item()) / max(1, num_batches), 5) for k, v_t in accum_tensors.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Integrated Corn Phenotyping Model 3")
    parser.add_argument("--config", default="corn_phenotyping/configs/model3_unified.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--run-id", default=None, help="Explicit run identifier (isolates log dir and default ckpt subdir)")
    parser.add_argument("--checkpoint-dir", default=None, help="Explicit directory to store checkpoints for this run")
    parser.add_argument("--dry-run", action="store_true", help="Verify 1 batch forward/backward without full training")
    args = parser.parse_args()

    cfg_path = resolve_repo_path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Training config not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    train_cfg = cfg["training"]

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(train_cfg.get("cudnn_benchmark", True))
    epochs = int(args.epochs or train_cfg.get("epochs", 50))
    batch_size = int(args.batch_size or train_cfg.get("batch_size", 4))
    grad_accum = int(train_cfg.get("grad_accum_steps", 2))
    num_workers = int(train_cfg.get("num_workers", 4)) if device.type == "cuda" else 0
    prefetch_factor = int(train_cfg.get("prefetch_factor", 4))
    persistent_workers = bool(train_cfg.get("persistent_workers", True)) and num_workers > 0
    activation_checkpointing = bool(train_cfg.get("activation_checkpointing", True)) and device.type == "cuda"
    patience = int(train_cfg.get("early_stopping_patience", 12))

    run_ts = args.run_id if args.run_id else datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_log_dir = resolve_repo_path(train_cfg.get("log_dir", "logs/model3_unified"))
    log_dir = base_log_dir / f"run_{run_ts}"

    if args.dry_run:
        logger = logging.getLogger("train_unified_model3_dryrun")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.addHandler(logging.StreamHandler(sys.stdout))
    else:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"train_{run_ts}.log"
        csv_file = log_dir / "epoch_metrics.csv"
        logger = setup_logger(log_file)

    default_ckpt_root = resolve_repo_path(train_cfg.get("checkpoint_dir", "corn_phenotyping/segmentation/checkpoints"))
    if args.checkpoint_dir:
        ckpt_dir = resolve_repo_path(args.checkpoint_dir)
    elif args.run_id:
        ckpt_dir = default_ckpt_root / f"run_{run_ts}"
    else:
        ckpt_dir = default_ckpt_root
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / train_cfg.get("best_checkpoint_name", "corn_model3_unified_best.pt")
    last_ckpt_path = ckpt_dir / train_cfg.get("last_checkpoint_name", "corn_model3_unified_last.pt")

    dataset_root = resolve_repo_path(cfg["dataset"]["root"])

    logger.info("=" * 72)
    logger.info("Integrated Corn Phenotyping Model 3 Training")
    logger.info(
        f"Run ID: {run_ts} | Device: {device} | AMP FP16: {use_amp} | Image Size: {cfg['dataset']['image_size']} | "
        f"cudnn_benchmark={torch.backends.cudnn.benchmark if device.type == 'cuda' else False} | "
        f"grad_ckpt={activation_checkpointing}"
    )
    logger.info(
        f"Batch Size: {batch_size} x GradAccum {grad_accum} = Effective {batch_size * grad_accum} | "
        f"workers={num_workers} persistent={persistent_workers} prefetch={prefetch_factor if num_workers > 0 else 0}"
    )
    logger.info(f"Config: {cfg_path} | Dataset: {dataset_root}")
    if not args.dry_run:
        logger.info(f"Log: {log_file} | CSV: {csv_file}")
        logger.info(f"Best Ckpt: {best_ckpt_path} | Last Ckpt: {last_ckpt_path}")
    logger.info("=" * 72)

    train_ds = UnifiedCornModel3Dataset(
        dataset_root=dataset_root,
        split="train",
        image_size=int(cfg["dataset"]["image_size"]),
        is_training=True,
        uint8_masks=True,
    )
    val_ds = UnifiedCornModel3Dataset(
        dataset_root=dataset_root,
        split="val",
        image_size=int(cfg["dataset"]["image_size"]),
        is_training=False,
        uint8_masks=True,
    )

    train_loader_kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "collate_fn": unified_collate_fn,
    }
    if num_workers > 0:
        train_loader_kwargs["persistent_workers"] = persistent_workers
        train_loader_kwargs["prefetch_factor"] = prefetch_factor

    # Keep validation in main process so 2 additional ~1.3GB Windows worker processes are not spawned
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=unified_collate_fn,
    )

    train_loader = DataLoader(train_ds, **train_loader_kwargs)

    logger.info(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")
    logger.info(f"Train class instance support: {dict(zip(UNIFIED_CLASSES, train_ds.class_support_counts))}")

    arch_cfg = cfg["architecture"]
    enable_plant_head = bool(arch_cfg.get("enable_plant_head", False))
    logger.info(f"Plant head enabled: {enable_plant_head}")

    model = UnifiedCornPhenotypingNet(
        fpn_channels=int(arch_cfg.get("fpn_channels", 128)),
        pretrained=(False if args.resume else bool(arch_cfg.get("pretrained", True))),
        fcos_strides=tuple(arch_cfg.get("fcos_strides", [8, 16, 32])),
        enable_plant_head=enable_plant_head,
        activation_checkpointing=activation_checkpointing,
    ).to(device)
    model.set_trained_class_support(train_ds.class_support_counts)

    criterion = SourceAwareMaskedLoss(
        fcos_strides=tuple(arch_cfg.get("fcos_strides", [8, 16, 32])),
        fcos_scale_ranges=tuple(tuple(r) for r in arch_cfg.get("fcos_scale_ranges", [[0, 112], [112, 240], [240, 100000]])),
        loss_weights=cfg.get("loss_weights"),
        enable_plant_head=enable_plant_head,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    warmup_epochs = max(1, int(train_cfg.get("warmup_epochs", 3)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs + 1), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu", enabled=use_amp)

    start_epoch = 1
    best_score = -1.0
    epochs_no_improve = 0

    if args.resume:
        res_path = resolve_repo_path(args.resume)
        if not res_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {res_path}")
        ckpt = torch.load(res_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            scheduler.T_max = max(1, epochs - warmup_epochs + 1)
        if "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"] is not None and use_amp:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_val_score", -1.0))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        logger.info(
            f"Resumed from {res_path} at epoch {start_epoch} "
            f"(best_val_score={best_score:.4f}, epochs_no_improve={epochs_no_improve}, T_max={scheduler.T_max})"
        )
        if start_epoch > epochs:
            logger.info(f"Checkpoint already reached epoch {start_epoch - 1} >= target epochs ({epochs}). Exiting cleanly.")
            return

    if args.dry_run:
        logger.info("Executing --dry-run (1 batch forward/backward smoke test)...")
        batch = next(iter(train_loader))
        images = batch["image"].to(device)
        targets = {
            "seg_masks": batch["seg_masks"].to(device),
            "class_avail_mask": batch["class_avail_mask"].to(device),
            "seg_valid_mask": batch["seg_valid_mask"].to(device),
            "ear_boxes": batch["ear_boxes"],
            "plant_boxes": batch["plant_boxes"],
        }
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss, bd = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        logger.info(f"Dry-run passed! Loss breakdown: {bd}")
        return

    # Save resolved config copy in run dir
    (log_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    csv_fields = [
        "epoch",
        "lr",
        "gpu_mem_mb",
        "elapsed_sec",
        "train_total",
        "train_seg_plant_parts",
        "train_seg_ear",
        "train_seg_seed",
        "train_seg_pathology",
        "train_det_ear",
        "val_total",
        "val_mean_dice",
        "val_mean_iou",
        "val_ear_prec",
        "val_ear_rec",
        "val_ear_f1",
        "val_ear_ap50",
        "val_seed_fill_mae_pct",
        "val_composite_score",
        "is_best",
    ]
    if not (args.resume and csv_file.exists()):
        with csv_file.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=csv_fields).writeheader()
            f.flush()
            os.fsync(f.fileno())

    inf_cfg = cfg.get("inference", {})
    eval_cfg = cfg.get("evaluation", {})
    excluded_claims = tuple(eval_cfg.get("exclude_from_headline_metrics", ["plant", "kernel"]))
    run_start_time = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        epoch_start_time = time.perf_counter()
        # Warmup LR adjustment
        base_lr = float(train_cfg.get("learning_rate", 3e-4))
        if epoch <= warmup_epochs:
            lr_now = base_lr * (epoch / float(warmup_epochs))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
        else:
            scheduler.step()
            lr_now = optimizer.param_groups[0]["lr"]

        tr_losses = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
            grad_accum,
            logger=logger,
            epoch=epoch,
            total_epochs=epochs,
            lr_now=lr_now,
            run_start_time=run_start_time,
            log_interval=int(train_cfg.get("log_interval", 50)),
        )
        val_report = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
            seg_threshold=float(inf_cfg.get("seg_threshold", 0.45)),
            ear_det_threshold=float(inf_cfg.get("ear_det_threshold", 0.42)),
            ear_nms_iou=float(inf_cfg.get("ear_nms_iou", 0.25)),
            ear_min_cls_score=float(inf_cfg.get("ear_min_cls_score", 0.40)),
            seed_mutual_exclusion=bool(inf_cfg.get("seed_mutual_exclusion", True)),
            seed_thresholds=inf_cfg.get("seed_thresholds"),
            excluded_headline_classes=excluded_claims,
            use_amp=use_amp,
        )

        val_score = val_report["composite_val_score"]
        is_best = val_score > best_score
        if is_best:
            best_score = val_score
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        gpu_mem_mb = _get_gpu_mem_mb(device, peak=True)
        epoch_dur_s = round(time.perf_counter() - epoch_start_time, 1)
        elapsed_sec = round(time.perf_counter() - run_start_time, 1)
        ear_m = val_report["ear_detection"]
        row = {
            "epoch": epoch,
            "lr": round(lr_now, 7),
            "gpu_mem_mb": gpu_mem_mb,
            "elapsed_sec": elapsed_sec,
            "train_total": tr_losses["total"],
            "train_seg_plant_parts": tr_losses["seg_plant_parts"],
            "train_seg_ear": tr_losses["seg_ear"],
            "train_seg_seed": tr_losses["seg_seed_regions"],
            "train_seg_pathology": tr_losses["seg_pathology"],
            "train_det_ear": tr_losses["det_ear"],
            "val_total": val_report["losses"].get("total", 0.0),
            "val_mean_dice": val_report["mean_active_dice"],
            "val_mean_iou": val_report["mean_active_iou"],
            "val_ear_prec": ear_m["precision"],
            "val_ear_rec": ear_m["recall"],
            "val_ear_f1": ear_m["f1"],
            "val_ear_ap50": ear_m["ap50"],
            "val_seed_fill_mae_pct": val_report["seed_fill_mae_pct"] if val_report["seed_fill_mae_pct"] is not None else "",
            "val_composite_score": val_score,
            "is_best": int(is_best),
        }
        with csv_file.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=csv_fields).writerow(row)
            f.flush()
            os.fsync(f.fileno())

        logger.info(
            f"Epoch {epoch:03d}/{epochs:03d} | lr={lr_now:.2e} | "
            f"train_loss={tr_losses['total']:.4f} | val_loss={val_report['losses'].get('total', 0.0):.4f} | "
            f"val_dice={val_report['mean_active_dice']:.4f} | ear_F1={ear_m['f1']:.4f} (AP50={ear_m['ap50']:.4f}) | "
            f"gpu_mem={gpu_mem_mb:.1f}MB | epoch_time={epoch_dur_s:.1f}s | elapsed={elapsed_sec:.1f}s | "
            f"score={val_score:.4f} {'[BEST]' if is_best else ''}"
        )

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "best_val_score": best_score,
            "epochs_no_improve": epochs_no_improve,
            "enable_plant_head": enable_plant_head,
            "val_report": val_report,
            "config": cfg,
            "classes": UNIFIED_CLASSES,
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if is_best:
            torch.save(ckpt_payload, best_ckpt_path)
            (log_dir / "best_val_report.json").write_text(json.dumps(val_report, indent=2), encoding="utf-8")

        if epochs_no_improve >= patience:
            logger.info(f"Early stopping triggered after {patience} epochs without improvement.")
            break

    logger.info(f"Training complete. Best validation score: {best_score:.4f} saved to {best_ckpt_path}")


if __name__ == "__main__":
    main()
