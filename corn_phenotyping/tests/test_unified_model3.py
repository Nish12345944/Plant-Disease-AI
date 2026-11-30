"""
Essential Automated Checks for Unified Corn Phenotyping Model 3 Dataset, Architecture,
Source-Aware Masked Loss, and Video/Image Inference Interface.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from corn_phenotyping.phenotyping.unified_inference import UnifiedCornModel3Predictor
from corn_phenotyping.segmentation.unified_dataset import UnifiedCornModel3Dataset
from corn_phenotyping.segmentation.unified_losses import SourceAwareMaskedLoss
from corn_phenotyping.segmentation.unified_model3 import (
    UNIFIED_CLASSES,
    UnifiedCornPhenotypingNet,
    apply_seed_mutual_exclusion,
)

DATASET_ROOT = Path("corn_phenotyping/datasets/processed/corn_model3_unified_v1")


def test_unified_dataset_manifest_no_duplicate_leakage():
    manifest_path = DATASET_ROOT / "manifest.csv"
    assert manifest_path.exists(), "manifest.csv must exist"
    assert (DATASET_ROOT / "data.yaml").exists()
    assert (DATASET_ROOT / "build_report.txt").exists()

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 716
    split_hashes = {"train": set(), "val": set(), "test": set()}
    for r in rows:
        split_hashes[r["split"]].add(r["sha256"])
        # Seed datasets must NOT mark ear/leaf as available; stem datasets must NOT mark filled_region
        if "corn seed" in r["source_dataset"]:
            assert r["avail_ear"] == "0"
            assert r["avail_leaf"] == "0"
            assert r["avail_filled_region"] == "1"
        if "corn stem" in r["source_dataset"] or "corn with leave" in r["source_dataset"]:
            assert r["avail_ear"] == "1"
            assert r["avail_filled_region"] == "0"

    assert len(split_hashes["train"] & split_hashes["val"]) == 0
    assert len(split_hashes["train"] & split_hashes["test"]) == 0
    assert len(split_hashes["val"] & split_hashes["test"]) == 0


def test_unified_dataset_loader_and_kernel_separation():
    ds = UnifiedCornModel3Dataset(DATASET_ROOT, split="train", image_size=256, is_training=False)
    sample = ds[0]
    assert sample["image"].shape == (3, 256, 256)
    assert sample["seg_masks"].shape == (13, 256, 256)
    assert sample["class_avail_mask"].shape == (13,)
    assert sample["seg_valid_mask"].shape == (13,)
    # Generic kernel (id=5) and filled_region (id=2) must remain distinct channels
    assert UNIFIED_CLASSES[2] == "filled_region"
    assert UNIFIED_CLASSES[5] == "kernel"


def test_model_architecture_and_source_aware_masked_loss():
    # Default v1 disables plant supervision/detection cleanly while remaining extensible
    model = UnifiedCornPhenotypingNet(fpn_channels=64, pretrained=False, enable_plant_head=False)
    criterion = SourceAwareMaskedLoss(enable_plant_head=False)

    x = torch.randn(2, 3, 256, 256)
    outputs = model(x)
    assert outputs["seg_logits"].shape == (2, 13, 256, 256)
    assert outputs["plant_det"] is None
    assert len(outputs["ear_det"]["cls"]) == 3

    # Extensible mode keeps plant head pluggable when plant data is added
    model_ext = UnifiedCornPhenotypingNet(fpn_channels=64, pretrained=False, enable_plant_head=True)
    assert model_ext(x)["plant_det"] is not None

    # Sample 0 has ONLY seed classes annotated (2,3,4); Sample 1 has ONLY plant-part/ear/kernel classes annotated (1,5,8)
    avail = torch.zeros((2, 13), dtype=torch.float32)
    avail[0, [2, 3, 4]] = 1.0
    avail[1, [1, 5, 8]] = 1.0

    seg_masks = torch.zeros((2, 13, 256, 256), dtype=torch.float32)
    seg_masks[0, 2, 40:120, 40:120] = 1.0
    seg_masks[1, 1, 50:150, 50:150] = 1.0

    # Inject huge bogus target into UNANNOTATED channel on sample 0 (ear=1) and sample 1 (filled=2)
    seg_masks[0, 1, :, :] = 1.0  # Unannotated in sample 0!
    seg_masks[1, 2, :, :] = 1.0  # Unannotated in sample 1!

    targets = {
        "seg_masks": seg_masks,
        "class_avail_mask": avail,
        "seg_valid_mask": avail,
        "ear_boxes": [torch.tensor([[10.0, 10.0, 80.0, 80.0]]), torch.tensor([[50.0, 50.0, 150.0, 150.0]])],
        "plant_boxes": [torch.zeros((0, 4)), torch.zeros((0, 4))],
    }
    loss_a, _ = criterion(outputs, targets)

    # Flip the unannotated bogus targets to 0 -> loss MUST remain bit-for-bit identical!
    seg_masks_clean = seg_masks.clone()
    seg_masks_clean[0, 1, :, :] = 0.0
    seg_masks_clean[1, 2, :, :] = 0.0
    targets_clean = dict(targets, seg_masks=seg_masks_clean, ear_boxes=[torch.zeros((0, 4)), targets["ear_boxes"][1]])
    loss_b, _ = criterion(outputs, targets_clean)

    assert torch.isclose(loss_a, loss_b, atol=1e-6), f"Unannotated target leaked into loss: {loss_a} vs {loss_b}"

    # Verify plant_det receives exact zero loss and absent kernel (0 pos pixels) produces finite loss
    _, bd = criterion(outputs, targets_clean)
    assert bd["det_plant"] == 0.0
    assert torch.isfinite(loss_b)


def test_fp16_amp_loss_no_nan_overflow():
    """Regression test: FP16 cls tensors of shape [4, 1, 64, 64] at -4.6 must never overflow sum() -> -inf * 0 = NaN."""
    criterion = SourceAwareMaskedLoss(enable_plant_head=False)
    b, h, w = 4, 512, 512
    fp16_outputs = {
        "seg_logits": torch.full((b, 13, h, w), -5.0, dtype=torch.float16),
        "ear_det": {
            "cls": [torch.full((b, 1, h // s, w // s), -4.6, dtype=torch.float16) for s in (8, 16, 32)],
            "reg": [torch.full((b, 4, h // s, w // s), 12.0, dtype=torch.float16) for s in (8, 16, 32)],
            "ctr": [torch.zeros((b, 1, h // s, w // s), dtype=torch.float16) for s in (8, 16, 32)],
        },
        "plant_det": None,
    }
    # Batch with ALL seed samples (avail[:, 1] == 0 -> active_samples == 0)
    avail = torch.zeros((b, 13), dtype=torch.float32)
    avail[:, [2, 3, 4]] = 1.0
    targets_no_ear = {
        "seg_masks": torch.zeros((b, 13, h, w), dtype=torch.float32),
        "class_avail_mask": avail,
        "seg_valid_mask": avail,
        "ear_boxes": [torch.zeros((0, 4)) for _ in range(b)],
        "plant_boxes": [torch.zeros((0, 4)) for _ in range(b)],
    }
    loss_no_ear, bd_no_ear = criterion(fp16_outputs, targets_no_ear)
    assert torch.isfinite(loss_no_ear), f"FP16 loss overflowed to non-finite: {bd_no_ear}"
    assert bd_no_ear["det_ear"] == 0.0

    # Batch with ear annotations present
    avail_ear = avail.clone()
    avail_ear[0, 1] = 1.0
    targets_with_ear = dict(
        targets_no_ear,
        class_avail_mask=avail_ear,
        ear_boxes=[torch.tensor([[100.0, 100.0, 220.0, 260.0]])] + [torch.zeros((0, 4)) for _ in range(b - 1)],
    )
    loss_with_ear, bd_with_ear = criterion(fp16_outputs, targets_with_ear)
    assert torch.isfinite(loss_with_ear), f"FP16 ear loss non-finite: {bd_with_ear}"
    assert np.isfinite(bd_with_ear["det_ear"])


def test_latest_checkpoint_resume_compatibility():
    import yaml

    cfg = yaml.safe_load(Path("corn_phenotyping/configs/model3_unified.yaml").read_text(encoding="utf-8"))
    assert int(cfg["training"]["epochs"]) == 20

    last_ckpt = Path("corn_phenotyping/segmentation/checkpoints/corn_model3_unified_last.pt")
    if last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location="cpu")
        assert 1 <= int(ckpt["epoch"]) <= 20
        model = UnifiedCornPhenotypingNet(
            fpn_channels=int(cfg["architecture"]["fpn_channels"]),
            pretrained=False,
            fcos_strides=tuple(cfg["architecture"]["fcos_strides"]),
            enable_plant_head=bool(ckpt.get("enable_plant_head", False)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        assert "optimizer_state_dict" in ckpt
        assert "scheduler_state_dict" in ckpt


def test_eval_excludes_plant_and_kernel_from_headline_claims():
    from torch.utils.data import DataLoader
    from corn_phenotyping.evaluation.eval_unified_model3 import evaluate_model
    from corn_phenotyping.segmentation.unified_dataset import unified_collate_fn

    val_ds = UnifiedCornModel3Dataset(DATASET_ROOT, split="val", image_size=256, is_training=False)
    sub_ds = torch.utils.data.Subset(val_ds, list(range(min(4, len(val_ds)))))
    loader = DataLoader(sub_ds, batch_size=2, shuffle=False, collate_fn=unified_collate_fn)

    model = UnifiedCornPhenotypingNet(fpn_channels=64, pretrained=False, enable_plant_head=False)
    criterion = SourceAwareMaskedLoss(enable_plant_head=False)
    report = evaluate_model(
        model,
        loader,
        criterion,
        torch.device("cpu"),
        excluded_headline_classes=("plant", "kernel"),
    )
    assert report["per_class_segmentation"]["plant"]["status"] == "disabled_no_annotations"
    assert report["per_class_segmentation"]["plant"]["claim_eligible"] is False
    assert report["per_class_segmentation"]["kernel"]["claim_eligible"] is False
    assert report["seed_fill_eval_status"] == "per_ear_fill_not_assessable"
    assert report["seed_fill_mae_pct"] is None
    assert "damage_domain_breakdown" in report
    assert set(report["damage_domain_breakdown"].keys()) == {"cob_seed_domain", "foliar_stem_domain"}


def test_seed_mutual_exclusion_and_class_thresholds():
    probs = torch.zeros((1, 13, 4, 4), dtype=torch.float32)
    # Pixel (0, 0): both filled (0.65) and empty (0.75) high -> empty wins (0.75 >= 0.70)
    probs[0, 2, 0, 0] = 0.65
    probs[0, 3, 0, 0] = 0.75
    probs[0, 4, 0, 0] = 0.50
    # Pixel (0, 1): empty wins argmax (0.62), but below empty threshold (0.70) -> stays unclassified!
    probs[0, 2, 0, 1] = 0.55
    probs[0, 3, 0, 1] = 0.62
    probs[0, 4, 0, 1] = 0.40
    # Pixel (1, 0): filled wins (0.50 >= 0.45)
    probs[0, 2, 1, 0] = 0.50
    probs[0, 3, 1, 0] = 0.40
    # Pixel (1, 1): all below thresholds -> unclassified
    probs[0, 2, 1, 1] = 0.30
    probs[0, 3, 1, 1] = 0.30
    probs[0, 4, 1, 1] = 0.30

    masks = apply_seed_mutual_exclusion(
        probs,
        default_threshold=0.45,
        seed_thresholds={"filled_region": 0.45, "empty_region": 0.70, "underdeveloped_region": 0.50},
    )
    # Strictly <= 1 seed class active at every pixel
    assert (masks[:, [2, 3, 4], :, :].sum(dim=1) <= 1).all()
    assert masks[0, 3, 0, 0] == 1 and masks[0, 2, 0, 0] == 0
    assert masks[0, 2:5, 0, 1].sum() == 0
    assert masks[0, 2, 1, 0] == 1
    assert masks[0, 2:5, 1, 1].sum() == 0


def test_fcos_decoding_min_cls_gate_and_bg_centerness_gradient():
    model = UnifiedCornPhenotypingNet(fpn_channels=64, pretrained=False, enable_plant_head=False)
    h, w = 64, 64
    # Fake det output where BG location (2, 2) on P3 has weak cls=0.25 (logit=-1.0986) and high ctr=0.95 (logit=2.94)
    # sqrt(0.25 * 0.95) = 0.487 >= 0.48, BUT min_cls_score=0.40 must block it!
    cls_t = [torch.full((1, 1, h // s, w // s), -10.0) for s in (8, 16, 32)]
    ctr_t = [torch.full((1, 1, h // s, w // s), -10.0) for s in (8, 16, 32)]
    reg_t = [torch.full((1, 4, h // s, w // s), 20.0) for s in (8, 16, 32)]
    cls_t[0][0, 0, 2, 2] = -1.0986  # sigmoid ~ 0.25
    ctr_t[0][0, 0, 2, 2] = 2.9444   # sigmoid ~ 0.95
    # FG location (5, 5) has cls=0.60 (logit=0.4055) and ctr=0.60 -> sqrt=0.60 >= 0.48 and cls>=0.40
    cls_t[0][0, 0, 5, 5] = 0.4055
    ctr_t[0][0, 0, 5, 5] = 0.4055

    det_out = {"cls": cls_t, "ctr": ctr_t, "reg": reg_t}
    dets_gated = model.decode_detections(det_out, (h, w), score_thresh=0.48, nms_iou=0.25, min_cls_score=0.40)
    assert len(dets_gated[0]["boxes"]) == 1

    # Verify background centerness receives non-zero gradient during training loss
    criterion = SourceAwareMaskedLoss(enable_plant_head=False)
    ctr_param = torch.zeros((1, 1, 8, 8), requires_grad=True)
    fake_det = {
        "cls": [torch.zeros((1, 1, 8, 8)), torch.zeros((1, 1, 4, 4)), torch.zeros((1, 1, 2, 2))],
        "ctr": [ctr_param, torch.zeros((1, 1, 4, 4)), torch.zeros((1, 1, 2, 2))],
        "reg": [torch.ones((1, 4, 8, 8)) * 10.0, torch.ones((1, 4, 4, 4)) * 10.0, torch.ones((1, 4, 2, 2)) * 10.0],
    }
    loss = criterion._masked_fcos_loss(fake_det, [torch.zeros((0, 4))], torch.tensor([1.0]), (64, 64))
    loss.backward()
    assert ctr_param.grad is not None and ctr_param.grad.abs().sum() > 0


def test_seed_fill_not_assessable_without_paired_boundaries(tmp_path):
    model = UnifiedCornPhenotypingNet(fpn_channels=128, pretrained=False, enable_plant_head=False)
    support = [0, 490, 512, 178, 70, 18, 87, 107, 2313, 671, 434, 318, 198]
    model.set_trained_class_support(support)
    ckpt_path = tmp_path / "unpaired.pt"
    torch.save({"model_state_dict": model.state_dict(), "enable_plant_head": False, "has_paired_ear_seed": False}, ckpt_path)

    pred = UnifiedCornModel3Predictor(checkpoint_path=ckpt_path, device="cpu")
    # Even if image has strong seed pixels without paired ear boundaries, must NOT substitute whole-image seed pixels
    seg_masks = np.zeros((13, 256, 256), dtype=np.uint8)
    seg_masks[2, 20:180, 20:180] = 1
    seg_probs = np.zeros((13, 256, 256), dtype=np.float32)
    seg_probs[2, 20:180, 20:180] = 0.9

    res_no_ear = pred._assess_seed_region_in_mask(seg_masks, seg_probs, ear_surface_mask=None)
    assert res_no_ear["assessable"] is False
    assert res_no_ear["status"] == "per_ear_fill_not_assessable"
    assert res_no_ear["filled_pct"] is None

    # With paired flag enabled and explicit ear surface mask, denominator is visible ear surface area
    pred.has_paired_ear_seed = True
    ear_mask = np.zeros((256, 256), dtype=np.uint8)
    ear_mask[20:120, 20:120] = 1  # 10,000 px ear surface; filled covers 10,000 px inside -> 100.0%
    res_paired = pred._assess_seed_region_in_mask(seg_masks, seg_probs, ear_surface_mask=ear_mask)
    assert res_paired["assessable"] is True
    assert res_paired["ear_surface_px"] == 10000
    assert res_paired["filled_pct"] == 100.0


def test_unified_inference_fallback_and_video_tracking(tmp_path):
    # 1. Missing checkpoint returns clean not_available without fabricating results
    pred_missing = UnifiedCornModel3Predictor(checkpoint_path=tmp_path / "missing.pt", device="cpu")
    res_missing = pred_missing.analyze_image(np.zeros((256, 256, 3), dtype=np.uint8))
    assert res_missing["status"] == "not_available"
    assert res_missing["ear_count"] == 0

    # 2. Save a dummy checkpoint with disabled plant head (v1 behavior)
    model = UnifiedCornPhenotypingNet(fpn_channels=128, pretrained=False, enable_plant_head=False)
    support = [0, 490, 512, 178, 70, 18, 87, 107, 2313, 671, 434, 318, 198]
    model.set_trained_class_support(support)
    ckpt_path = tmp_path / "dummy_model3.pt"
    torch.save({"model_state_dict": model.state_dict(), "enable_plant_head": False}, ckpt_path)

    pred = UnifiedCornModel3Predictor(checkpoint_path=ckpt_path, device="cpu")
    assert pred.is_ready
    img = np.zeros((320, 320, 3), dtype=np.uint8)
    img_res = pred.analyze_image(img)
    assert img_res["status"] == "available"
    assert img_res["plant_detection_status"] == "disabled_no_annotations"
    assert img_res["plant_detections"] == []
    assert img_res["per_ear_seed_fill_status"] == "per_ear_fill_not_assessable"
    assert img_res["visible_cob_surface_fill"]["status"] == "not_assessable"
    assert img_res["pathology"]["damaged_region"]["status"] == "domain_limited_auxiliary"

    vid_res = pred.analyze_video_frames([img, img, img])
    assert vid_res["status"] == "available"
    assert vid_res["total_frames_analyzed"] == 3
    assert "tracking_summary" in vid_res


def test_visible_cob_surface_fill_isolation(tmp_path):
    model = UnifiedCornPhenotypingNet(fpn_channels=128, pretrained=False, enable_plant_head=False)
    support = [0, 490, 512, 178, 70, 18, 87, 107, 2313, 671, 434, 318, 198]
    model.set_trained_class_support(support)
    ckpt_path = tmp_path / "cob_surface.pt"
    torch.save({"model_state_dict": model.state_dict(), "enable_plant_head": False, "has_paired_ear_seed": False}, ckpt_path)
    pred = UnifiedCornModel3Predictor(checkpoint_path=ckpt_path, device="cpu")

    # Case 1: Single reliable contiguous cob (100x80 = 8000 px) with high confidence
    seg_masks = np.zeros((13, 256, 256), dtype=np.uint8)
    seg_probs = np.zeros((13, 256, 256), dtype=np.float32)
    seg_masks[2, 50:110, 80:160] = 1  # 60x80 = 4800 filled (60%)
    seg_masks[3, 110:130, 80:160] = 1  # 20x80 = 1600 empty (20%)
    seg_masks[4, 130:150, 80:160] = 1  # 20x80 = 1600 underdev (20%)
    seg_probs[2, 50:110, 80:160] = 0.85
    seg_probs[3, 110:130, 80:160] = 0.85
    seg_probs[4, 130:150, 80:160] = 0.85

    approx = pred._assess_visible_cob_surface(seg_masks, seg_probs)
    assert approx["assessable"] is True
    assert approx["status"] == "approximate_visible_cob_surface"
    assert approx["is_approximate"] is True
    assert approx["filled_pct"] == 60.0
    assert approx["empty_pct"] == 20.0
    assert approx["underdeveloped_pct"] == 20.0

    # Case 2: Fragmented scattered foreground (dominance < 0.70) -> not_assessable
    frag_masks = np.zeros((13, 256, 256), dtype=np.uint8)
    frag_probs = np.zeros((13, 256, 256), dtype=np.float32)
    frag_masks[2, 10:60, 10:60] = 1
    frag_masks[2, 180:230, 180:230] = 1
    frag_probs[2, frag_masks[2] > 0] = 0.85
    frag_res = pred._assess_visible_cob_surface(frag_masks, frag_probs)
    assert frag_res["assessable"] is False
    assert frag_res["status"] == "not_assessable"

    # Case 3: Single region with low confidence (< 0.55) -> not_assessable
    low_probs = seg_probs * 0.5
    low_res = pred._assess_visible_cob_surface(seg_masks, low_probs)
    assert low_res["assessable"] is False
    assert low_res["status"] == "not_assessable"

    # Case 4: Frame-saturating mask (>85% of canvas) -> not_assessable
    sat_masks = np.zeros((13, 256, 256), dtype=np.uint8)
    sat_probs = np.zeros((13, 256, 256), dtype=np.float32)
    sat_masks[2, 5:250, 5:250] = 1
    sat_probs[2, 5:250, 5:250] = 0.85
    sat_res = pred._assess_visible_cob_surface(sat_masks, sat_probs)
    assert sat_res["assessable"] is False
    assert sat_res["status"] == "not_assessable"


def test_activation_checkpointing_gradient_and_bn_equivalence():
    import copy

    torch.manual_seed(7)
    base_model = UnifiedCornPhenotypingNet(fpn_channels=64, pretrained=False, enable_plant_head=False, activation_checkpointing=False)
    ckpt_model = copy.deepcopy(base_model)
    ckpt_model.activation_checkpointing = True
    base_model.train()
    ckpt_model.train()

    x = torch.randn(2, 3, 128, 128)
    criterion = SourceAwareMaskedLoss(enable_plant_head=False)
    avail = torch.zeros((2, 13), dtype=torch.float32)
    avail[0, [2, 3]] = 1.0
    avail[1, [1, 8]] = 1.0
    seg_t = torch.zeros((2, 13, 128, 128), dtype=torch.float32)
    seg_t[0, 2, 10:50, 10:50] = 1.0
    seg_t[1, 1, 20:80, 20:80] = 1.0
    targets = {
        "seg_masks": seg_t,
        "class_avail_mask": avail,
        "seg_valid_mask": avail,
        "ear_boxes": [torch.zeros((0, 4)), torch.tensor([[20.0, 20.0, 80.0, 80.0]])],
        "plant_boxes": [torch.zeros((0, 4)), torch.zeros((0, 4))],
    }

    torch.manual_seed(123)
    loss_base, _ = criterion(base_model(x), targets)
    loss_base.backward()

    torch.manual_seed(123)
    loss_ckpt, _ = criterion(ckpt_model(x), targets)
    loss_ckpt.backward()

    assert torch.isclose(loss_base, loss_ckpt, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(base_model.named_parameters(), ckpt_model.named_parameters()):
        if p1.grad is not None:
            assert p2.grad is not None and torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch on {n1}"
    for (n1, b1), (n2, b2) in zip(base_model.named_buffers(), ckpt_model.named_buffers()):
        assert torch.allclose(b1.float(), b2.float(), atol=1e-5), f"Buffer/BN mismatch on {n1}"
