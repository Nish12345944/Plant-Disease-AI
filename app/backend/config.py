"""Backend Configuration for Alexa Farms Multimodal Testing App."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

# Base project root
BACKEND_DIR = Path(__file__).resolve().parent
APP_DIR = BACKEND_DIR.parent
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", str(APP_DIR.parent))).resolve()

# Ensure project root is in sys.path so modules (audio, video, router, pipeline, model1_test_app) import cleanly
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def _resolve_model_path(env_var: str, default_subpath: Path) -> Path:
    val = os.environ.get(env_var)
    if val:
        p = Path(val)
        return (PROJECT_ROOT / p).resolve() if not p.is_absolute() else p.resolve()
    return default_subpath.resolve()

# Flag to permit legacy / test checkpoints (disabled by default in production)
ALLOW_LEGACY_MODEL1 = os.environ.get("ALLOW_LEGACY_MODEL1", "false").lower() in ("true", "1", "yes")

# Model 1 Paths (Model 1 Corrected V3 EfficientNet-B2 52-Crop Classifier for Production)
MODEL1_CHECKPOINT = _resolve_model_path(
    "MODEL1_CHECKPOINT", PROJECT_ROOT / "models" / "model1_corrected_v3" / "best_model.pth"
)
MODEL1_CLASS_MAPPING = _resolve_model_path(
    "MODEL1_CLASS_MAPPING", PROJECT_ROOT / "models" / "model1_expanded_v2" / "class_mapping.json"
)
MODEL1_CONFIG = _resolve_model_path(
    "MODEL1_CONFIG", PROJECT_ROOT / "models" / "model1_corrected_v3" / "config.json"
)
MODEL1_PROTOTYPES = _resolve_model_path(
    "MODEL1_PROTOTYPES",
    PROJECT_ROOT / "models" / "model1_corrected_v3" / "crop_prototypes.npz"
)

# Model 2 Paths (Retrained V4 233-Class Disease Classifier for Testing & MERN Integration)
MODEL2_CHECKPOINT = _resolve_model_path(
    "MODEL2_CHECKPOINT", PROJECT_ROOT / "models" / "model2_retrained_v4" / "best_model.pth"
)
MODEL2_CLASS_MAPPING = _resolve_model_path(
    "MODEL2_CLASS_MAPPING", PROJECT_ROOT / "models" / "model2_retrained_v4" / "class_mapping.json"
)
MODEL2_CONFIG = _resolve_model_path(
    "MODEL2_CONFIG", PROJECT_ROOT / "models" / "model2_retrained_v4" / "config.json"
)

_env_crop_disease_map = os.environ.get("CROP_DISEASE_MAPPING")
if _env_crop_disease_map:
    _cdm_p = Path(_env_crop_disease_map)
    CROP_DISEASE_MAPPING = (PROJECT_ROOT / _cdm_p).resolve() if not _cdm_p.is_absolute() else _cdm_p.resolve()
else:
    CROP_DISEASE_MAPPING = (PROJECT_ROOT / "models" / "model2_retrained_v4" / "crop_disease_mapping.json").resolve()

# Model 3 Paths (Unified Corn Phenotyping Model 3 - Epoch 20 Best Checkpoint)
MODEL3_CONFIG = _resolve_model_path(
    "MODEL3_CONFIG",
    PROJECT_ROOT / "corn_phenotyping" / "configs" / "model3_unified.yaml",
)
MODEL3_CHECKPOINT = _resolve_model_path(
    "MODEL3_CHECKPOINT",
    PROJECT_ROOT / "corn_phenotyping" / "segmentation" / "checkpoints" / "run_v1_retrain_20261125" / "corn_model3_unified_best.pt",
)

# Model 3.1 Paths (YOLOX-S Dedicated Corn Cob Detector & Counter)
MODEL3_1_CONFIG = _resolve_model_path(
    "MODEL3_1_CONFIG",
    PROJECT_ROOT / "models" / "model3_1_corn_cob_detection" / "config.json",
)
MODEL3_1_CHECKPOINT = _resolve_model_path(
    "MODEL3_1_CHECKPOINT",
    PROJECT_ROOT / "models" / "model3_1_corn_cob_detection" / "best_model.pt",
)

# Model 3 Cob-Fill v2 Paths (4-class filled / empty / diseased cob segmentation + agronomic advisor)
MODEL3_COB_FILL_V2_CONFIG = _resolve_model_path(
    "MODEL3_COB_FILL_V2_CONFIG",
    PROJECT_ROOT / "models" / "model3_cob_fill_v2" / "config.json",
)
MODEL3_COB_FILL_V2_CHECKPOINT = _resolve_model_path(
    "MODEL3_COB_FILL_V2_CHECKPOINT",
    PROJECT_ROOT / "models" / "model3_cob_fill_v2" / "best_model.pt",
)

# Deployment & Memory Tuning Flags
EAGER_LOAD_MODELS = os.environ.get("EAGER_LOAD_MODELS", "false").lower() in ("true", "1", "yes")
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "tiny")

# Media Extensions
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".wma", ".aac", ".webm"}

# Temp storage for uploaded audio, images, and videos during session
TEMP_MEDIA_DIR = Path(os.environ.get("TEMP_MEDIA_DIR", str(PROJECT_ROOT / "temp_multimodal_uploads")))
try:
    TEMP_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    pass

# Hardware execution device
_cuda_available = torch.cuda.is_available() and torch.cuda.device_count() > 0
DEVICE = torch.device("cuda" if _cuda_available else "cpu")
DEVICE_NAME = f"CUDA — {torch.cuda.get_device_name(0)}" if _cuda_available else "CPU"

if not _cuda_available:
    # Optimize CPU inference thread count to prevent thread thrashing on limited-core / container environments
    _optimal_threads = min(4, max(1, os.cpu_count() or 1))
    torch.set_num_threads(_optimal_threads)
