"""
Corn Plant Phenotyping - Component 3A: Tassel Segmentation Dataset
Handles loading, geometric augmentations, and preprocessing of image-mask pairs.
"""

import random
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class TasselSegmentationDataset(Dataset):
    """
    Dataset for binary tassel semantic segmentation.
    Loads image and mask pairs from manifest CSV files.
    """
    def __init__(
        self,
        manifest_path: str,
        target_size: int = 256,
        is_training: bool = False,
        in_memory: bool = True
    ):
        super().__init__()
        self.manifest_path = Path(manifest_path)
        self.target_size = target_size
        self.is_training = is_training
        self.in_memory = in_memory

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        self.df = pd.read_csv(self.manifest_path)
        self.samples = self.df.to_dict("records")

        # ImageNet normalization parameters
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

        self.cached_samples: Optional[List[Dict[str, torch.Tensor]]] = None
        if self.in_memory:
            self._preload()

    def _preload(self):
        """Preloads and preprocesses images and masks into RAM to eliminate disk I/O."""
        print(f"Preloading {len(self.samples)} samples from {self.manifest_path.name} into RAM...")
        self.cached_samples = []
        for sample in self.samples:
            img_path = Path(sample["relative_image_path"])
            mask_path = Path(sample["relative_mask_path"])

            img = Image.open(img_path).convert("RGB")
            mask = Image.open(mask_path).convert("L")

            # Deterministic resize for cached base representations
            img_resized = img.resize((self.target_size, self.target_size), Image.BILINEAR)
            mask_resized = mask.resize((self.target_size, self.target_size), Image.NEAREST)

            img_np = np.array(img_resized, dtype=np.float32) / 255.0
            mask_np = (np.array(mask_resized, dtype=np.uint8) > 127).astype(np.float32)

            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1)
            mask_tensor = torch.from_numpy(mask_np).unsqueeze(0)

            self.cached_samples.append({
                "image": img_tensor,
                "mask": mask_tensor,
                "image_id": sample["image_id"]
            })

    def _apply_augmentations(self, img_t: torch.Tensor, mask_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Applies coordinated geometric transforms to image and mask, and photometric transforms to image."""
        # Random horizontal flip
        if random.random() > 0.5:
            img_t = torch.flip(img_t, dims=[2])
            mask_t = torch.flip(mask_t, dims=[2])

        # Random vertical flip
        if random.random() > 0.5:
            img_t = torch.flip(img_t, dims=[1])
            mask_t = torch.flip(mask_t, dims=[1])

        # Random 90-degree rotations
        rot_k = random.choice([0, 1, 2, 3])
        if rot_k > 0:
            img_t = torch.rot90(img_t, k=rot_k, dims=[1, 2])
            mask_t = torch.rot90(mask_t, k=rot_k, dims=[1, 2])

        # Photometric color jitter (image only)
        if random.random() > 0.5:
            # Slight brightness scaling
            bright_factor = 0.85 + random.random() * 0.3
            img_t = torch.clamp(img_t * bright_factor, 0.0, 1.0)

        return img_t, mask_t

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.cached_samples is not None:
            sample = self.cached_samples[idx]
            img_t = sample["image"].clone()
            mask_t = sample["mask"].clone()
            image_id = sample["image_id"]
        else:
            rec = self.samples[idx]
            img = Image.open(rec["relative_image_path"]).convert("RGB")
            mask = Image.open(rec["relative_mask_path"]).convert("L")

            img_resized = img.resize((self.target_size, self.target_size), Image.BILINEAR)
            mask_resized = mask.resize((self.target_size, self.target_size), Image.NEAREST)

            img_np = np.array(img_resized, dtype=np.float32) / 255.0
            mask_np = (np.array(mask_resized, dtype=np.uint8) > 127).astype(np.float32)

            img_t = torch.from_numpy(img_np).permute(2, 0, 1)
            mask_t = torch.from_numpy(mask_np).unsqueeze(0)
            image_id = rec["image_id"]

        if self.is_training:
            img_t, mask_t = self._apply_augmentations(img_t, mask_t)

        # Normalize image with ImageNet statistics
        img_norm = (img_t - self.mean) / self.std

        return {
            "image": img_norm,
            "mask": mask_t,
            "image_id": image_id
        }


if __name__ == "__main__":
    train_manifest = "corn_phenotyping/datasets/splits/tassel_mtc303_train.csv"
    ds = TasselSegmentationDataset(train_manifest, target_size=256, is_training=True, in_memory=True)
    print(f"Dataset initialized with {len(ds)} samples.")
    sample = ds[0]
    print(f"Sample image shape: {sample['image'].shape}, dtype: {sample['image'].dtype}")
    print(f"Sample mask shape: {sample['mask'].shape}, foreground ratio: {sample['mask'].mean().item()*100:.2f}%")
