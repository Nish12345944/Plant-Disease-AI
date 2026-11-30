"""
Structural Segmentation Inference Interface for Model 3.
Connects to existing LightweightTasselUNet for tassel phenotyping,
while establishing modular plugs for leaf, stem, ear, damaged_region, and weed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from corn_phenotyping.segmentation.model import LightweightTasselUNet

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "phenotyping.yaml"


class StructuralSegmentationEngine:
    """
    Manages structural segmentation models for corn phenotyping.
    Connectable to specialized organ segmentation heads.
    Does not assume a single model covers all classes.
    """

    def __init__(self, config_path: Optional[Union[str, Path]] = None, device: Optional[str] = None):
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.config = self._load_config()

        # Determine execution hardware
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Registry of loaded segmentation models per class
        self._models: Dict[str, torch.nn.Module] = {}
        self._class_statuses: Dict[str, str] = {}

        self._initialize_classes()

    def _load_config(self) -> Dict[str, Any]:
        """Loads phenotyping YAML configuration."""
        if not self.config_path.exists():
            logger.warning(f"Config path {self.config_path} not found. Using internal fallback defaults.")
            return {
                "classes": {
                    "leaf": {"ready": False},
                    "stem": {"ready": False},
                    "tassel": {"ready": True, "checkpoint": "corn_phenotyping/segmentation/checkpoints/tassel_unet_best.pt"},
                    "ear": {"ready": False},
                    "damaged_region": {"ready": False},
                    "weed": {"ready": False},
                },
                "thresholds": {"tassel_confidence": 0.50},
            }
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _initialize_classes(self) -> None:
        """Inspects configured classes and lazily records availability."""
        classes_cfg = self.config.get("classes", {})
        for class_name, c_info in classes_cfg.items():
            is_ready = c_info.get("ready", False)
            ckpt_path = c_info.get("checkpoint")

            if is_ready and ckpt_path:
                full_ckpt = Path(ckpt_path)
                # Resolve relative to project root if needed
                if not full_ckpt.is_absolute():
                    # Check relative to repo root
                    repo_root = Path(__file__).resolve().parent.parent.parent
                    full_ckpt = repo_root / ckpt_path

                if full_ckpt.exists():
                    self._class_statuses[class_name] = "ready"
                else:
                    self._class_statuses[class_name] = "not_available"
                    logger.warning(f"Class '{class_name}' marked ready but checkpoint missing: {full_ckpt}")
            else:
                self._class_statuses[class_name] = "not_available"

    def get_class_status(self, class_name: str) -> str:
        """Returns the readiness status of a given structural class."""
        return self._class_statuses.get(class_name, "not_available")

    def get_all_statuses(self) -> Dict[str, str]:
        """Returns a mapping of all six classes to their readiness status."""
        return dict(self._class_statuses)

    def _load_tassel_model(self) -> Optional[torch.nn.Module]:
        """Loads and returns the LightweightTasselUNet checkpoint."""
        if "tassel" in self._models:
            return self._models["tassel"]

        classes_cfg = self.config.get("classes", {})
        tassel_cfg = classes_cfg.get("tassel", {})
        ckpt_str = tassel_cfg.get("checkpoint", "corn_phenotyping/segmentation/checkpoints/tassel_unet_best.pt")

        repo_root = Path(__file__).resolve().parent.parent.parent
        full_ckpt = Path(ckpt_str) if Path(ckpt_str).is_absolute() else (repo_root / ckpt_str)

        if not full_ckpt.exists():
            logger.error(f"Tassel checkpoint does not exist at {full_ckpt}")
            self._class_statuses["tassel"] = "not_available"
            return None

        try:
            model = LightweightTasselUNet(in_channels=3, out_channels=1)
            ckpt_dict = torch.load(full_ckpt, map_location=self.device)
            # Support both state_dict directly or checkpoint envelope with 'model_state_dict'
            if isinstance(ckpt_dict, dict) and "model_state_dict" in ckpt_dict:
                model.load_state_dict(ckpt_dict["model_state_dict"])
            elif isinstance(ckpt_dict, dict) and "state_dict" in ckpt_dict:
                model.load_state_dict(ckpt_dict["state_dict"])
            else:
                model.load_state_dict(ckpt_dict)

            model.to(self.device)
            model.eval()
            self._models["tassel"] = model
            self._class_statuses["tassel"] = "ready"
            logger.info(f"Loaded LightweightTasselUNet successfully from {full_ckpt} on {self.device}")
            return model
        except Exception as e:
            logger.error(f"Failed to load tassel segmentation checkpoint: {e}")
            self._class_statuses["tassel"] = "not_available"
            return None

    def predict_structure(
        self,
        tensor_batch: torch.Tensor,
        class_name: str,
        threshold: Optional[float] = None
    ) -> Tuple[np.ndarray, float, str]:
        """
        Runs segmentation inference for a specific structural trait.

        Args:
            tensor_batch: Normalized tensor of shape [1, 3, H, W].
            class_name: One of 'leaf', 'stem', 'tassel', 'ear', 'damaged_region', 'weed'.
            threshold: Probability cutoff for binary mask generation.

        Returns:
            binary_mask: 2D uint8 numpy array (H x W) where 1 indicates structure foreground.
            confidence: Estimated mean foreground confidence score.
            status: 'available', 'not_available', or 'insufficient_evidence'.
        """
        status = self.get_class_status(class_name)
        h, w = tensor_batch.shape[2], tensor_batch.shape[3]

        if status != "ready":
            # Return empty mask and explicit not_available status
            return np.zeros((h, w), dtype=np.uint8), 0.0, "not_available"

        if class_name == "tassel":
            model = self._load_tassel_model()
            if model is None:
                return np.zeros((h, w), dtype=np.uint8), 0.0, "not_available"

            conf_thresh = threshold if threshold is not None else self.config.get("thresholds", {}).get("tassel_confidence", 0.50)

            with torch.no_grad():
                inp = tensor_batch.to(self.device)
                logits = model(inp)
                probs = torch.sigmoid(logits)

                prob_map = probs.squeeze().cpu().numpy()
                binary_mask = (prob_map >= conf_thresh).astype(np.uint8)

                fg_pixels = prob_map[binary_mask == 1]
                mean_conf = float(np.mean(fg_pixels)) if len(fg_pixels) > 0 else 0.0

            return binary_mask, mean_conf, "available"

        # Other classes not yet trained
        return np.zeros((h, w), dtype=np.uint8), 0.0, "not_available"
