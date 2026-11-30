"""
Image and video frame preprocessing for Model 3 (Plant Phenotyping).
Standardizes arbitrary resolution inputs to model-compatible tensors.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

logger = logging.getLogger(__name__)

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def load_image_to_pil(image_input: Union[str, Path, bytes, Image.Image, np.ndarray]) -> Image.Image:
    """Safely loads any common image input representation into a PIL RGB Image."""
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")

    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.exists():
            raise FileNotFoundError(f"Image file does not exist: {p}")
        return Image.open(p).convert("RGB")

    if isinstance(image_input, (bytes, bytearray)):
        return Image.open(io.BytesIO(image_input)).convert("RGB")

    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return Image.fromarray(image_input).convert("RGB")
        if image_input.ndim == 3:
            # Handle OpenCV BGR vs standard RGB
            if image_input.shape[2] == 3:
                return Image.fromarray(image_input).convert("RGB")
            if image_input.shape[2] == 4:
                return Image.fromarray(image_input).convert("RGB")

    raise TypeError(f"Unsupported image input type: {type(image_input)}")


def preprocess_frame(
    image_input: Union[str, Path, bytes, Image.Image, np.ndarray],
    target_size: int = 256,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
    keep_aspect_ratio: bool = True,
) -> Tuple[torch.Tensor, Image.Image, Dict[str, Any]]:
    """
    Prepares a single image or video frame for phenotyping inference.

    Args:
        image_input: Raw image bytes, file path, PIL Image, or numpy array.
        target_size: Square target dimension for model inference (default 256).
        mean: Normalization channel means.
        std: Normalization channel standard deviations.
        keep_aspect_ratio: Whether to preserve aspect ratio via letterbox padding.

    Returns:
        tensor: Normalized PyTorch tensor of shape [1, 3, target_size, target_size].
        pil_resized: The resized (and optionally padded) PIL image.
        metadata: Coordinate mapping parameters for projecting masks back to original space.
    """
    pil_orig = load_image_to_pil(image_input)
    orig_w, orig_h = pil_orig.size

    norm_mean = mean if mean is not None else DEFAULT_MEAN
    norm_std = std if std is not None else DEFAULT_STD

    if keep_aspect_ratio:
        # Compute scale factor to fit inside target_size x target_size
        scale = min(target_size / orig_w, target_size / orig_h)
        new_w = max(1, int(orig_w * scale))
        new_h = max(1, int(orig_h * scale))

        resized = pil_orig.resize((new_w, new_h), Image.Resampling.BILINEAR)

        # Pad to square
        pad_x = (target_size - new_w) // 2
        pad_y = (target_size - new_h) // 2

        canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
        canvas.paste(resized, (pad_x, pad_y))
        pil_target = canvas

        metadata = {
            "original_width": orig_w,
            "original_height": orig_h,
            "target_size": target_size,
            "scale": scale,
            "scaled_width": new_w,
            "scaled_height": new_h,
            "pad_x": pad_x,
            "pad_y": pad_y,
            "padded": True,
        }
    else:
        pil_target = pil_orig.resize((target_size, target_size), Image.Resampling.BILINEAR)
        metadata = {
            "original_width": orig_w,
            "original_height": orig_h,
            "target_size": target_size,
            "scale_x": target_size / orig_w,
            "scale_y": target_size / orig_h,
            "padded": False,
        }

    # Convert to tensor and apply standard ImageNet normalization
    img_tensor = TF.to_tensor(pil_target)
    img_tensor = TF.normalize(img_tensor, mean=norm_mean, std=norm_std)
    tensor_batch = img_tensor.unsqueeze(0)  # Shape [1, 3, target_size, target_size]

    return tensor_batch, pil_target, metadata
