"""Service Layer for Alexa Farms Multimodal Backend.

Coordinates:
- Speech-to-text transcription via faster-whisper (audio/test_audio.py)
- Microphone recording via AudioRecorder (audio/recorder.py)
- Model 1 EfficientNet-B2 single-image and video inference (model1_test_app)
- Model 2 V4 EfficientNet-B2 Disease & Healthy classification with crop-disease compatibility (models/model2_classifier_v4)
- Query understanding and intent classification (router/query_router.py)
- Unified multimodal chat routing
- Standardized output contracts for plant disease diagnostics
- Telemetry data extraction for developer panel
"""

from __future__ import annotations

import base64
import io
import logging
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image
import torch

from app.backend.config import (
    CROP_DISEASE_MAPPING,
    DEVICE,
    DEVICE_NAME,
    MODEL1_CHECKPOINT,
    MODEL1_CLASS_MAPPING,
    MODEL1_CONFIG,
    MODEL2_CHECKPOINT,
    MODEL2_CLASS_MAPPING,
    MODEL3_CHECKPOINT,
    MODEL3_CONFIG,
    MODEL3_1_CHECKPOINT,
    MODEL3_1_CONFIG,
    MODEL3_COB_FILL_V2_CHECKPOINT,
    MODEL3_COB_FILL_V2_CONFIG,
    TEMP_MEDIA_DIR,
    WHISPER_MODEL_SIZE,
)

try:
    from audio.recorder import AudioRecorder, MicrophoneError
except Exception:
    AudioRecorder = None
    MicrophoneError = Exception

try:
    from audio.test_audio import transcribe_audio
except Exception:
    transcribe_audio = None

from model1_test_app.inference import (
    format_class_name,
    load_model,
    normalize_crop_id,
    predict_image,
)
from model1_test_app.video_inference import predict_video
from models.model2_classifier_v4.predict import (
    Model2DiseaseClassifierV4,
    format_disease_name_clean,
)
from router.query_router import route_multimodal_query, route_query
from video.frame_extractor import (
    MAX_VIDEO_SIZE_BYTES,
    VideoSizeExceededError,
)
from app.backend.image_validator import validate_plant_image
from app.backend.open_set_crop_guard import evaluate_crop_acceptance
from app.backend.model_manager import model_manager, release_memory, get_process_rss_mb
from knowledge.treatment import get_disease_treatment

logger = logging.getLogger(__name__)

# Active server-side microphone recorder singleton
_ACTIVE_RECORDER: Optional[Any] = None


def get_model1():
    """Retrieve or initialize the cached Model 1 neural network via SharedModelManager."""
    return model_manager.get_model1()


def get_model2() -> Model2DiseaseClassifierV4:
    """Retrieve or initialize the cached Model 2 V4 classifier via SharedModelManager."""
    return model_manager.get_model2()


def get_model3():
    """Retrieve or initialize the cached Model 3 corn phenotyping predictor via SharedModelManager."""
    return model_manager.get_model3()


def get_model3_1():
    """Retrieve or initialize the cached Model 3.1 YOLOX-S corn cob detector via SharedModelManager."""
    return model_manager.get_model3_1()


def get_model3_cob_fill():
    """Retrieve or initialize the cached Model 3 Cob-Fill v2 segmentation predictor via SharedModelManager."""
    return model_manager.get_model3_cob_fill()


def unload_model3_cob_fill() -> None:
    """Completely release Model 3 Cob-Fill v2 predictor from memory."""
    model_manager.unload_model3_cob_fill()


def unload_model1() -> None:
    """Completely release Model 1 neural network from memory."""
    model_manager.unload_model1()


def unload_model2() -> None:
    """Completely release Model 2 V4 classifier from memory."""
    model_manager.unload_model2()


def unload_model3() -> None:
    """Completely release Model 3 corn phenotyping predictor from memory."""
    model_manager.unload_model3()


def unload_all_models() -> None:
    """Completely release all neural models from memory."""
    model_manager.unload_all()


def __getattr__(name: str):
    """Backward-compatible attribute delegate for module-level model references."""
    if name == "_MODEL1":
        return model_manager.model1
    if name == "_MODEL2_V4":
        return model_manager.model2
    if name == "_MODEL3":
        return model_manager.model3
    if name == "_IDX_TO_CLASS":
        return model_manager.idx_to_class
    if name == "_CLASS_TO_IDX":
        return model_manager.class_to_idx
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def pil_to_base64_data_url(pil_img: Image.Image, format: str = "JPEG", quality: int = 80, max_dim: int = 512) -> str:
    """Convert a PIL Image into a base64 Data URL for clean frontend display, resizing thumbnail for fast transit."""
    buffered = io.BytesIO()
    if pil_img.mode in ("RGBA", "P"):
        img = pil_img.convert("RGB")
    else:
        img = pil_img.copy() if (max_dim and (pil_img.width > max_dim or pil_img.height > max_dim)) else pil_img
        if img.mode != "RGB":
            img = img.convert("RGB")

    if max_dim and (img.width > max_dim or img.height > max_dim):
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    img.save(buffered, format=format, quality=quality, optimize=True)
    img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/{format.lower()};base64,{img_b64}"


# ---------------------------------------------------------------------------
# Audio & Microphone Services
# ---------------------------------------------------------------------------

def process_audio_file(file_bytes: bytes, original_filename: str = "audio.wav") -> dict[str, Any]:
    """Transcribe an audio file using faster-whisper."""
    if transcribe_audio is None:
        return {
            "status": "unavailable",
            "text": "",
            "error": "Speech transcription is not available in this environment (faster-whisper not installed or unsupported).",
        }
    suffix = Path(original_filename).suffix.lower() or ".wav"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=TEMP_MEDIA_DIR, delete=False) as tmp:
            tmp.write(file_bytes)
            temp_path = tmp.name

        result = transcribe_audio(temp_path, model_size=WHISPER_MODEL_SIZE)
        dur = result.segments[-1].end if getattr(result, "segments", None) else 0.0
        return {
            "status": "success",
            "text": (result.text or "").strip(),
            "language": result.language,
            "language_probability": round(result.language_probability, 3),
            "duration_sec": round(dur, 2),
            "segments_count": len(result.segments) if getattr(result, "segments", None) else 0,
            "device": DEVICE_NAME,
        }
    except Exception as exc:
        logger.error(f"Error in process_audio_file: {exc}")
        return {"status": "error", "text": "", "error": str(exc)}
    finally:
        if temp_path and Path(temp_path).exists():
            try:
                Path(temp_path).unlink()
            except OSError:
                pass
        release_memory()


def start_server_microphone() -> dict[str, Any]:
    """Start server-side microphone capture."""
    global _ACTIVE_RECORDER
    if AudioRecorder is None:
        return {
            "status": "unavailable",
            "message": "Host microphone recording is not available in cloud/headless deployments. Use browser audio recording.",
        }
    if _ACTIVE_RECORDER is not None and getattr(_ACTIVE_RECORDER, "is_recording", False):
        return {"status": "already_recording", "message": "Microphone recording is already active."}

    try:
        _ACTIVE_RECORDER = AudioRecorder()
        _ACTIVE_RECORDER.start()
        return {"status": "recording_started", "message": "Host microphone recording started."}
    except Exception as exc:
        logger.error(f"Error starting microphone: {exc}")
        return {"status": "error", "message": f"Failed to start microphone: {str(exc)}"}


def stop_server_microphone() -> dict[str, Any]:
    """Stop server-side microphone capture and transcribe."""
    global _ACTIVE_RECORDER
    if AudioRecorder is None or _ACTIVE_RECORDER is None or not getattr(_ACTIVE_RECORDER, "is_recording", False):
        return {"status": "not_recording", "text": "", "message": "Microphone is not currently recording."}

    temp_wav_path = None
    try:
        temp_wav_path, duration = _ACTIVE_RECORDER.stop()
        if not temp_wav_path or not Path(temp_wav_path).exists():
            return {"status": "error", "text": "", "message": "No audio was captured from microphone."}

        if transcribe_audio is None:
            return {
                "status": "unavailable",
                "text": "",
                "message": "Audio captured, but speech transcription library is unavailable.",
            }

        result = transcribe_audio(temp_wav_path, model_size=WHISPER_MODEL_SIZE)
        return {
            "status": "success",
            "text": (result.text or "").strip(),
            "language": result.language,
            "language_probability": round(result.language_probability, 3),
            "duration_sec": round(duration, 2),
        }
    except Exception as exc:
        logger.error(f"Error stopping/transcribing microphone audio: {exc}")
        return {"status": "error", "text": "", "error": str(exc)}
    finally:
        if temp_wav_path and Path(temp_wav_path).exists():
            try:
                Path(temp_wav_path).unlink()
            except OSError:
                pass
        _ACTIVE_RECORDER = None
        release_memory()


# ---------------------------------------------------------------------------
# Image & Video Inference Services (Model 1 + Model 2 V4 Combined)
# ---------------------------------------------------------------------------

def process_image_inference(
    file_bytes: bytes,
    conf_threshold: float = 0.20,
    run_model2: bool = True,
) -> dict[str, Any]:
    """Perform hierarchical Model 1 (Plant Identification) and optionally Model 2 V4 (Crop-Aware Disease Classification)
    with Plant Image Validation Gate (Safeguard A) and Open-Set Crop Guard (Safeguard B).
    """
    # -----------------------------------------------------------------------
    # Safeguard A: Plant Image Validation Gate
    # -----------------------------------------------------------------------
    validation = validate_plant_image(file_bytes)
    if not validation.valid:
        logger.info(
            f"[IMAGE_VALIDATION_REJECT] status={validation.status} reason={validation.reason_code}: {validation.message}"
        )
        try:
            pil_fallback = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            preview_b64 = pil_to_base64_data_url(pil_fallback, format="JPEG", quality=80, max_dim=512)
        except Exception:
            preview_b64 = None

        model1_dict = {
            "status": validation.status,
            "crop_status": "rejected",
            "reason_code": validation.reason_code,
            "predicted_crop": "Invalid / Non-Plant Image",
            "predicted_class": None,
            "predicted_label": "Invalid / Non-Plant Image",
            "confidence": 0.0,
            "percentage": "N/A",
            "is_plant": False,
            "reason": validation.message,
            "message": validation.message,
            "top3": [],
            "top_k": [],
            "image_size": validation.image_size,
            "preview_url": preview_b64,
            "validation": validation.to_dict(),
        }

        model2_dict = {
            "status": "not_applicable",
            "has_disease": False,
            "primary_disease": None,
            "primary_disease_slug": None,
            "confidence": 0.0,
            "percentage": "N/A",
            "detections_count": 0,
            "detections": [],
            "annotated_preview_url": preview_b64,
            "message": f"Disease classification not performed: {validation.message}",
        }

        standardized_diagnosis = {
            "crop": None,
            "crop_display": None,
            "crop_confidence": 0.0,
            "status": "rejected",
            "disease": None,
            "disease_confidence": 0.0,
            "reason_code": validation.reason_code,
        }

        release_memory()
        return {
            **model1_dict,
            "model1": model1_dict,
            "model2": model2_dict,
            "validation": validation.to_dict(),
            "standardized_diagnosis": standardized_diagnosis,
            "annotated_preview_url": preview_b64,
        }

    # Image validation passed - proceed sequentially to Model 1 inference
    m1_model, idx_to_class, _ = get_model1()

    pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    # Cap image dimensions to max 512x512 to preserve diagnostic details while saving 75% array memory
    if pil_img.width > 512 or pil_img.height > 512:
        pil_img.thumbnail((512, 512), Image.Resampling.BILINEAR)

    with torch.inference_mode():
        m1_result = predict_image(
            image_input=pil_img,
            model=m1_model,
            idx_to_class=idx_to_class,
            device=DEVICE,
            top_k=5,
            validate_plant=False,
        )

    preview_b64 = pil_to_base64_data_url(pil_img, format="JPEG", quality=80, max_dim=512)

    # -----------------------------------------------------------------------
    # Safeguard B: Open-Set Crop Recognition / Unsupported-Crop Rejection
    # -----------------------------------------------------------------------
    crop_guard = evaluate_crop_acceptance(
        top_k_list=m1_result.get("top_k", []),
        raw_probabilities=m1_result.get("all_probabilities"),
        logits=m1_result.get("logits"),
        feature_vector=m1_result.get("feature_vector"),
    )

    raw_crop_class = crop_guard.predicted_class
    canonical_crop_id = normalize_crop_id(raw_crop_class) or raw_crop_class
    crop_display_label = crop_guard.predicted_crop
    crop_confidence = crop_guard.confidence
    top_list = m1_result.get("top_k", [])
    is_plant = True

    # -----------------------------------------------------------------------
    # Step 4 & 5: Completely release Model 1 references to minimize memory
    # -----------------------------------------------------------------------
    del m1_model
    if model_manager.is_sequential_swapping_enabled:
        model_manager.unload_model1()
    else:
        release_memory()

    # If crop is unsupported or ambiguous, DO NOT proceed to Model 2
    if not crop_guard.proceed_to_disease_detection:
        logger.info(
            f"[OPEN_SET_REJECT] raw_crop={canonical_crop_id} status={crop_guard.crop_status} "
            f"margin={crop_guard.margin:.3f} entropy={crop_guard.entropy:.3f}: {crop_guard.user_message}"
        )
        is_plant_content = (crop_guard.reason_code != "non_plant_image")
        model1_dict = {
            "status": crop_guard.status,
            "crop_status": crop_guard.crop_status,
            "reason_code": crop_guard.reason_code,
            "predicted_crop": crop_guard.predicted_crop,
            "predicted_class": crop_guard.predicted_class,
            "predicted_label": crop_guard.predicted_crop,
            "confidence": 0.0,
            "raw_confidence": 0.0,
            "percentage": "N/A",
            "margin": crop_guard.margin,
            "entropy": crop_guard.entropy,
            "is_plant": is_plant_content,
            "reason": crop_guard.user_message,
            "message": crop_guard.user_message,
            "warning": crop_guard.warning,
            "top3": [],
            "top_k": [],
            "image_size": m1_result.get("image_size"),
            "preview_url": preview_b64,
            "validation": validation.to_dict(),
            "crop_guard": crop_guard.to_dict(),
        }

        model2_dict = {
            "status": "not_applicable",
            "has_disease": False,
            "primary_disease": None,
            "primary_disease_slug": None,
            "confidence": 0.0,
            "percentage": "N/A",
            "detections_count": 0,
            "detections": [],
            "annotated_preview_url": preview_b64,
            "message": f"Disease classification skipped: {crop_guard.user_message}",
        }

        standardized_diagnosis = {
            "crop": None,
            "crop_display": crop_guard.predicted_crop,
            "crop_confidence": 0.0,
            "status": crop_guard.status,
            "disease": None,
            "disease_confidence": 0.0,
            "reason_code": crop_guard.reason_code,
        }

        del pil_img
        release_memory()
        return {
            **model1_dict,
            "model1": model1_dict,
            "model2": model2_dict,
            "validation": validation.to_dict(),
            "crop_guard": crop_guard.to_dict(),
            "standardized_diagnosis": standardized_diagnosis,
            "annotated_preview_url": preview_b64,
        }

    # -----------------------------------------------------------------------
    # Step 6, 7 & 8: Model 2 V4 Crop-Aware Disease / Healthy Classification
    # Model 2 is loaded on-demand sequentially only when requested and crop accepted
    # -----------------------------------------------------------------------
    if not run_model2:
        model2_dict = {
            "status": "not_requested",
            "has_disease": False,
            "primary_disease": None,
            "primary_disease_slug": None,
            "primary_disease_id": None,
            "confidence": 0.0,
            "percentage": "N/A",
            "detections_count": 0,
            "detections": [],
            "annotated_preview_url": preview_b64,
            "message": f"Disease classification not requested for {crop_display_label}.",
        }
        model1_dict = {
            "status": crop_guard.status,
            "crop_status": crop_guard.crop_status,
            "reason_code": crop_guard.reason_code,
            "predicted_crop": crop_display_label,
            "predicted_class": canonical_crop_id,
            "predicted_label": crop_display_label,
            "confidence": crop_confidence,
            "raw_confidence": crop_guard.raw_confidence,
            "percentage": f"{crop_guard.raw_confidence * 100:.1f}%",
            "margin": crop_guard.margin,
            "entropy": crop_guard.entropy,
            "is_plant": is_plant,
            "reason": crop_guard.user_message,
            "message": crop_guard.user_message,
            "warning": crop_guard.warning,
            "top3": top_list[:3],
            "top_k": top_list,
            "image_size": m1_result.get("image_size"),
            "preview_url": preview_b64,
            "validation": validation.to_dict(),
            "crop_guard": crop_guard.to_dict(),
        }
        standardized_diagnosis = {
            "crop": canonical_crop_id,
            "crop_display": crop_display_label,
            "crop_confidence": round(float(crop_confidence), 4),
            "status": "identified",
            "disease": None,
            "disease_confidence": 0.0,
        }
        del pil_img
        release_memory()
        return {
            **model1_dict,
            "model1": model1_dict,
            "model2": model2_dict,
            "validation": validation.to_dict(),
            "crop_guard": crop_guard.to_dict(),
            "standardized_diagnosis": standardized_diagnosis,
            "annotated_preview_url": preview_b64,
        }

    m2_res = None
    m2_disease_id = 0
    m2_error: Optional[Exception] = None
    try:
        m2_classifier = get_model2()
        with torch.inference_mode():
            m2_res = m2_classifier.predict_crop_aware(
                image_input=pil_img,
                crop_name=canonical_crop_id,
                crop_confidence=crop_confidence,
            )

        final_status = m2_res["status"]
        final_disease = m2_res["disease"]
        disease_conf = m2_res["disease_confidence"]
        m2_class_to_id = getattr(m2_classifier, "class_to_id", {})
        m2_disease_id = m2_class_to_id.get(final_disease, 1) if final_disease else 0
    except Exception as exc:
        logger.error(f"Model 2 V4 image inference failed: {exc}", exc_info=True)
        m2_error = exc
        final_status = "error"
        final_disease = None
        disease_conf = 0.0
        m2_res = {"status": "error", "error": str(exc), "raw_top1": None, "top_compatible": [], "raw_top10": []}
    finally:
        # Step 9: Completely release Model 2 references and reclaim memory
        if "m2_classifier" in locals():
            del m2_classifier
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model2()
        else:
            release_memory()

    # Step 10: Continue treatment retrieval and API response generation
    if m2_error is not None:
        model2_dict = {
            "status": "error",
            "has_disease": False,
            "primary_disease": "Inference Error",
            "confidence": 0.0,
            "percentage": "0.0%",
            "detections_count": 0,
            "detections": [],
            "annotated_preview_url": preview_b64,
            "message": f"Disease classification encountered an issue: {str(m2_error)}",
        }
    elif final_status == "healthy":
        model2_dict = {
            "status": "healthy",
            "has_disease": False,
            "primary_disease": "Healthy Specimen / No Disease Detected",
            "primary_disease_slug": None,
            "primary_disease_id": 0,
            "confidence": disease_conf,
            "percentage": f"{disease_conf * 100:.1f}%",
            "primary_bbox": None,
            "detections_count": 0,
            "detections": [],
            "raw_top1": m2_res["raw_top1"],
            "top_compatible": m2_res["top_compatible"],
            "raw_top10": m2_res["raw_top10"],
            "annotated_preview_url": preview_b64,
            "message": f"Verified healthy foliage for {crop_display_label}.",
            "treatment": get_disease_treatment(crop=canonical_crop_id, status="healthy"),
        }
    elif final_status == "diseased" and final_disease:
        clean_title = format_disease_name_clean(final_disease) or final_disease
        model2_dict = {
            "status": "detected",
            "has_disease": True,
            "primary_disease": clean_title,
            "primary_disease_slug": final_disease,
            "primary_disease_id": m2_disease_id,
            "confidence": disease_conf,
            "percentage": f"{disease_conf * 100:.1f}%",
            "primary_bbox": None,
            "detections_count": 1,
            "detections": [
                {
                    "disease": final_disease,
                    "disease_label": clean_title,
                    "confidence": disease_conf,
                    "percentage": f"{disease_conf * 100:.1f}%",
                }
            ],
            "raw_top1": m2_res["raw_top1"],
            "top_compatible": m2_res["top_compatible"],
            "raw_top10": m2_res["raw_top10"],
            "annotated_preview_url": preview_b64,
            "message": f"Diagnosed {clean_title} on {crop_display_label} ({disease_conf * 100:.1f}% confidence).",
            "treatment": get_disease_treatment(crop=canonical_crop_id, disease=final_disease, status="diseased"),
        }
    else:
        # Uncertain / Inconclusive condition
        actual_conf = (
            disease_conf
            if (disease_conf and disease_conf > 0)
            else (m2_res.get("raw_top1", {}).get("confidence", 0.0) if m2_res.get("raw_top1") else 0.0)
        )
        conf_val = round(float(actual_conf), 4) if actual_conf is not None else None
        conf_pct = f"{conf_val * 100:.1f}%" if (conf_val is not None and conf_val > 0) else "N/A"

        model2_dict = {
            "status": "uncertain",
            "has_disease": False,
            "primary_disease": "Inconclusive / Uncertain",
            "primary_disease_slug": None,
            "primary_disease_id": None,
            "confidence": conf_val,
            "percentage": conf_pct,
            "primary_bbox": None,
            "detections_count": 0,
            "detections": [],
            "raw_top1": m2_res["raw_top1"],
            "top_compatible": m2_res["top_compatible"],
            "raw_top10": m2_res["raw_top10"],
            "annotated_preview_url": preview_b64,
            "message": f"Condition uncertain on {crop_display_label}. Crop-disease compatibility or confidence threshold not met.",
            "treatment": get_disease_treatment(crop=canonical_crop_id, disease=final_disease, status="uncertain"),
        }

    model1_dict = {
        "status": crop_guard.status,
        "crop_status": crop_guard.crop_status,
        "reason_code": crop_guard.reason_code,
        "predicted_crop": crop_display_label,
        "predicted_class": canonical_crop_id,
        "predicted_label": crop_display_label,
        "confidence": crop_confidence,
        "raw_confidence": crop_guard.raw_confidence,
        "percentage": f"{crop_guard.raw_confidence * 100:.1f}%",
        "margin": crop_guard.margin,
        "entropy": crop_guard.entropy,
        "is_plant": is_plant,
        "reason": crop_guard.user_message,
        "message": crop_guard.user_message,
        "warning": crop_guard.warning,
        "top3": top_list[:3],
        "top_k": top_list,
        "image_size": m1_result.get("image_size"),
        "preview_url": preview_b64,
        "validation": validation.to_dict(),
        "crop_guard": crop_guard.to_dict(),
    }

    # Standardized Diagnosis Contract
    standardized_diagnosis = {
        "crop": canonical_crop_id,
        "crop_display": crop_display_label,
        "crop_confidence": round(float(crop_confidence), 4),
        "status": model2_dict["status"],
        "disease": model2_dict.get("primary_disease_slug"),
        "disease_confidence": round(float(model2_dict.get("confidence", 0.0)), 4),
    }

    del pil_img
    release_memory()
    logger.debug(f"[MEMORY] Inference completed. Process RSS: {get_process_rss_mb():.1f} MB")

    return {
        **model1_dict,
        "model1": model1_dict,
        "model2": model2_dict,
        "validation": validation.to_dict(),
        "crop_guard": crop_guard.to_dict(),
        "standardized_diagnosis": standardized_diagnosis,
        "annotated_preview_url": preview_b64,
    }


def process_video_inference(
    file_bytes: bytes,
    original_filename: str = "video.mp4",
    target_frames: Optional[int] = None,
    sample_fps: Optional[float] = 2.0,
    disease_conf_threshold: float = 0.20,
    run_model2: bool = True,
) -> dict[str, Any]:
    """Execute video inference across representative frames with Model 1 and Model 2 V4."""
    if len(file_bytes) > MAX_VIDEO_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        max_mb = MAX_VIDEO_SIZE_BYTES / (1024 * 1024)
        raise VideoSizeExceededError(
            f"Video size ({size_mb:.1f} MB) exceeds maximum allowed limit of {max_mb:.0f} MB. Please upload a smaller video clip."
        )

    t0 = time.perf_counter()
    model, idx_to_class, _ = get_model1()

    suffix = Path(original_filename).suffix.lower() or ".mp4"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=TEMP_MEDIA_DIR, delete=False) as tmp:
            tmp.write(file_bytes)
            temp_path = Path(tmp.name)

        t_v0 = time.perf_counter()
        v_res = predict_video(
            video_path=temp_path,
            model=model,
            idx_to_class=idx_to_class,
            device=DEVICE,
            target_frames=target_frames,
            sample_fps=sample_fps,
            quality_filter=True,
            top_k=3,
            detect_disease=False,
            save_debug_rois=False,
        )
        t_v_predict_ms = (time.perf_counter() - t_v0) * 1000

        # Step 4: Release Model 1 neural network before video crop guard and Model 2
        del model
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model1()
        else:
            release_memory()

        final_pred = v_res["final_prediction"]
        raw_video_crop = final_pred.get("class_name", "unknown")
        canonical_video_crop = normalize_crop_id(raw_video_crop) or raw_video_crop
        video_canonical_crop = canonical_video_crop
        crop_display_label = format_class_name(canonical_video_crop)
        crop_conf = final_pred.get("confidence", 0.0)

        # Safeguard B: Open-Set Crop Guard on aggregated video prediction
        video_crop_guard = evaluate_crop_acceptance(
            top_k_list=v_res.get("top_k", []),
            raw_probabilities=v_res.get("mean_probabilities"),
            min_margin=0.04,  # Video aggregation margin threshold accommodates intra-video leaf variance
        )
        if video_crop_guard.crop_status != "accepted":
            raw_video_crop = video_crop_guard.predicted_class
            canonical_video_crop = normalize_crop_id(raw_video_crop) or raw_video_crop
            video_canonical_crop = canonical_video_crop
            crop_display_label = video_crop_guard.predicted_crop
            crop_conf = video_crop_guard.confidence

        usable_plant_frames = v_res.get("valid_plant_frames", 0)
        should_run_disease_classification = bool(
            run_model2 and video_crop_guard.proceed_to_disease_detection and usable_plant_frames > 0
        )

        # Multi-frame Model 2 V4 disease classification across valid plant frames
        frame_results = []
        all_disease_detections = []
        disease_candidates: dict[str, dict[str, Any]] = {}
        healthy_frames_count = 0
        uncertain_frames_count = 0
        valid_plant_frames = 0
        m2_inference_count = 0

        m2_classifier = None
        if should_run_disease_classification:
            m2_classifier = get_model2()

        prev_m2_roi = None
        prev_m2_crop = None
        prev_m2_res = None
        prev_smoothed_comp: dict[str, float] = {}
        t_m2_start = time.perf_counter()

        for f in v_res["frame_records"]:
            thumb_b64 = pil_to_base64_data_url(f["thumbnail"], format="JPEG", quality=75) if f.get("thumbnail") else None
            roi_thumb_b64 = pil_to_base64_data_url(f["roi_thumbnail"], format="JPEG", quality=80) if f.get("roi_thumbnail") else None
            f["thumbnail"] = None
            f["roi_thumbnail"] = None

            f_status = f.get("status", "valid")
            roi_img = f.get("roi_pil") or f.get("primary_roi_pil") or f.get("roi_thumbnail")

            # Sequence Harmonization for crop identity:
            # 1. If frame had borderline confidence (<40%) but aligns with the canonical video crop:
            if f_status == "crop_uncertain" and canonical_video_crop:
                frame_cands = {k["class_name"]: k["confidence"] for k in f.get("top_k", [])}
                dom_p = frame_cands.get(canonical_video_crop, 0.0)
                if dom_p >= 0.15 or f.get("predicted_class") == canonical_video_crop:
                    f_status = "valid_plant_roi"
                    f["status"] = "valid_plant_roi"
                    f["confidence"] = max(f.get("confidence", 0.0), dom_p)
                    f["percentage"] = f"{f['confidence'] * 100:.1f}%"
                    f["contributed_to_crop"] = True

            # 2. If frame is a wide scene or background clutter that predicted an entirely conflicting crop with zero support for the video crop:
            if f_status in ("valid", "valid_plant_roi") and canonical_video_crop:
                frame_cands = {k["class_name"]: k["confidence"] for k in f.get("top_k", [])}
                dom_p = frame_cands.get(canonical_video_crop, 0.0)
                f_raw_cls = f.get("predicted_class") or f.get("raw_class")
                if f_raw_cls != canonical_video_crop and dom_p < 0.08:
                    f_status = "no_plant_evidence"
                    f["status"] = "no_plant_evidence"
                    f["confidence"] = 0.0
                    f["percentage"] = "0.0%"
                    f["reason"] = "Uninformative wide scene or background clutter"
                    f["filter_reason"] = "Uninformative wide scene or background clutter"
                    f["contributed_to_crop"] = False

            f_disease_slug = None
            f_disease_label = None
            f_disease_conf = 0.0
            f_disease_status = "not_run" if not should_run_disease_classification else "uncertain"
            f_detections = []
            f_comp_probs = {}

            # Only run disease classification on valid plant frames that contributed to crop aggregation IF crop guard accepted the crop
            frame_contributed = f.get("contributed_to_crop", f_status in ("valid", "valid_plant_roi"))
            if f_status in ("valid", "valid_plant_roi") and frame_contributed and roi_img is not None:
                valid_plant_frames += 1
                # Use canonical video consensus crop to enforce stable crop conditioning across all frames
                f_crop_class = canonical_video_crop

                if should_run_disease_classification and f_crop_class:
                    try:
                        # Avoid repeating Model 2 inference on duplicate or identical frame ROIs
                        if (prev_m2_roi is not None
                            and f_crop_class == prev_m2_crop
                            and prev_m2_res is not None
                            and (roi_img is prev_m2_roi or f.get("is_duplicate"))):
                            m2_res = prev_m2_res
                        else:
                            m2_res = m2_classifier.predict_crop_aware(
                                image_input=roi_img,
                                crop_name=f_crop_class,
                                crop_confidence=crop_conf,
                            )
                            m2_inference_count += 1
                            prev_m2_roi = roi_img
                            prev_m2_crop = f_crop_class
                            prev_m2_res = m2_res

                        f.pop("primary_roi_pil", None)
                        f.pop("roi_pil", None)

                        # Extract compatible candidates distribution for temporal smoothing
                        top_comp = m2_res.get("top_compatible", [])
                        raw_comp = {c["class_name"]: float(c.get("crop_aware_probability", c["probability"])) for c in top_comp}

                        # Exponential Moving Average across consecutive continuous video frames
                        if prev_smoothed_comp and not f.get("is_scene_change", False):
                            smoothed_comp = {}
                            all_keys = set(raw_comp.keys()) | set(prev_smoothed_comp.keys())
                            for k in all_keys:
                                c_val = raw_comp.get(k, 0.0)
                                p_val = prev_smoothed_comp.get(k, c_val)
                                smoothed_comp[k] = 0.65 * c_val + 0.35 * p_val
                        else:
                            smoothed_comp = raw_comp.copy()
                        prev_smoothed_comp = smoothed_comp
                        f_comp_probs = smoothed_comp

                        if smoothed_comp:
                            sorted_cands = sorted(smoothed_comp.items(), key=lambda x: x[1], reverse=True)
                            top_cand_cls, top_cand_prob = sorted_cands[0]
                            second_prob = sorted_cands[1][1] if len(sorted_cands) > 1 else 0.0
                            cand_margin = top_cand_prob - second_prob

                            if top_cand_prob >= 0.40 and cand_margin >= 0.04:
                                if top_cand_cls == "healthy":
                                    f_disease_status = "healthy"
                                    f_disease_conf = top_cand_prob
                                    healthy_frames_count += 1
                                else:
                                    f_disease_status = "diseased"
                                    f_disease_slug = top_cand_cls
                                    f_disease_label = format_disease_name_clean(top_cand_cls) or top_cand_cls
                                    f_disease_conf = top_cand_prob

                                    if f_disease_slug not in disease_candidates:
                                        disease_candidates[f_disease_slug] = {
                                            "label": f_disease_label,
                                            "count": 0,
                                            "confidences": [],
                                        }
                                    disease_candidates[f_disease_slug]["count"] += 1
                                    disease_candidates[f_disease_slug]["confidences"].append(f_disease_conf)
                            else:
                                f_disease_status = "uncertain"
                                f_disease_conf = top_cand_prob
                                uncertain_frames_count += 1
                        else:
                            f_disease_status = m2_res.get("status", "uncertain")
                            f_disease_conf = float(m2_res.get("disease_confidence", 0.0))
                            if f_disease_status == "healthy":
                                healthy_frames_count += 1
                            else:
                                uncertain_frames_count += 1

                    except Exception as exc:
                        logger.warning(f"Frame {f.get('frame_index')} Model 2 inference failed: {exc}")
                        f_disease_status = "failed"
                        uncertain_frames_count += 1
                else:
                    f_disease_status = "not_run"
                    f_disease_conf = 0.0

            # Enforce video canonical crop for all valid plant frames to avoid single-frame crop flipping
            if f_status == "no_plant_evidence":
                resolved_crop_label = "No Plant Evidence"
                resolved_crop_class = "no_plant"
            else:
                resolved_crop_label = crop_display_label if f_status in ("valid", "valid_plant_roi") else f.get("predicted_label")
                resolved_crop_class = canonical_video_crop if f_status in ("valid", "valid_plant_roi") else f.get("predicted_class")

            frame_results.append({
                "frame_idx": f["frame_index"],
                "frame_number": f["frame_number"],
                "timestamp_sec": f["timestamp_seconds"],
                "timestamp_seconds": f["timestamp_seconds"],
                "quality_status": f_status,
                "status": f_status,
                "predicted_crop": resolved_crop_label,
                "predicted_class": resolved_crop_class,
                "predicted_label": resolved_crop_label,
                "confidence": f["confidence"],
                "percentage": f["percentage"],
                "filter_reason": f.get("reason", ""),
                "reason": f.get("reason", ""),
                "rejection_reason": f.get("rejection_reason") or (f.get("reason") if f_status not in ("valid", "valid_plant_roi") else None),
                "contributed_to_crop": frame_contributed,
                "quality_score": f.get("quality_score", 1.0),
                "thumbnail": thumb_b64,
                "thumbnail_url": thumb_b64,
                "roi_thumbnail": roi_thumb_b64,
                "roi_thumbnail_url": roi_thumb_b64,
                "roi_annotated_thumbnail_url": roi_thumb_b64,
                "roi_box": f.get("roi_box"),
                "rois_found": f.get("rois_found", 0),
                "top_k": f.get("top_k", []),
                "disease": f_disease_slug,
                "disease_label": f_disease_label,
                "disease_confidence": round(f_disease_conf, 4),
                "disease_status": f_disease_status,
                "disease_detections": f_detections,
                "_comp_probs": f_comp_probs,
            })

        # Step 9: Release Model 2 V4 references and reclaim memory
        if m2_classifier is not None:
            del m2_classifier
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model2()
        else:
            release_memory()

        # Temporal Disease Aggregation across valid plant frames
        min_support_count = 3 if valid_plant_frames >= 12 else 2
        min_support_ratio = 0.15

        ranked_diseases = []
        for slug, dinfo in disease_candidates.items():
            cnt = dinfo["count"]
            confs = dinfo["confidences"]
            score = sum(confs)
            max_c = max(confs)
            avg_c = score / cnt
            ratio = cnt / valid_plant_frames if valid_plant_frames > 0 else 0.0

            if cnt >= min_support_count and ratio >= min_support_ratio:
                ranked_diseases.append({
                    "slug": slug,
                    "label": dinfo["label"],
                    "count": cnt,
                    "ratio": ratio,
                    "score": score,
                    "max_conf": max_c,
                    "avg_conf": avg_c,
                })

        ranked_diseases.sort(key=lambda x: x["score"], reverse=True)
        consensus_disease_slug = ranked_diseases[0]["slug"] if ranked_diseases else None
        consensus_disease_label = ranked_diseases[0]["label"] if ranked_diseases else None

        # Pass 2: Sequence Consensus Harmonization
        # Harmonize single-frame flickers or narrow-margin uncertain frames with the dominant video consensus disease
        if consensus_disease_slug and consensus_disease_label:
            for fr in frame_results:
                if fr["status"] in ("valid", "valid_plant_roi"):
                    c_probs = fr.get("_comp_probs", {})
                    cons_p = c_probs.get(consensus_disease_slug, 0.0)
                    should_harmonize = False

                    if fr["disease"] == consensus_disease_slug:
                        should_harmonize = True
                    elif cons_p >= 0.20 or fr["disease"] is None:
                        # If frame was uncertain, or predicted an isolated outlier with low confidence
                        if fr["disease_status"] == "uncertain" or (fr["disease_confidence"] < 0.60 and cons_p >= 0.15):
                            should_harmonize = True
                            fr["disease"] = consensus_disease_slug
                            fr["disease_label"] = consensus_disease_label
                            fr["disease_confidence"] = round(max(fr["disease_confidence"], cons_p), 4)
                            fr["disease_status"] = "diseased"

                    if should_harmonize and fr["disease"] == consensus_disease_slug:
                        det_dict = {
                            "disease": fr["disease"],
                            "disease_label": fr["disease_label"],
                            "confidence": fr["disease_confidence"],
                            "percentage": f"{fr['disease_confidence'] * 100:.1f}%",
                            "bbox": fr.get("roi_box"),
                            "frame_index": fr["frame_idx"],
                            "frame_number": fr["frame_number"],
                            "timestamp_seconds": fr["timestamp_seconds"],
                        }
                        fr["disease_detections"] = [det_dict]
                        all_disease_detections.append(det_dict)

        # Clean internal helper from frame records
        for fr in frame_results:
            fr.pop("_comp_probs", None)

        if not video_crop_guard.proceed_to_disease_detection:
            m2_summary = {
                "status": "not_applicable",
                "has_disease": False,
                "primary_disease": "Disease analysis withheld (crop unverified)",
                "primary_disease_slug": None,
                "confidence": 0.0,
                "percentage": "N/A",
                "supporting_frames": 0,
                "evaluated_frames": 0,
                "detections_count": 0,
                "detections": [],
                "message": f"Disease classification skipped: {video_crop_guard.user_message}",
                "treatment": get_disease_treatment(crop=canonical_video_crop, status="uncertain"),
            }
        elif valid_plant_frames == 0:
            m2_summary = {
                "status": "not_applicable",
                "has_disease": False,
                "primary_disease": "No plant frames available for disease analysis",
                "primary_disease_slug": None,
                "confidence": 0.0,
                "percentage": "N/A",
                "supporting_frames": 0,
                "evaluated_frames": 0,
                "detections_count": 0,
                "detections": [],
                "message": "No valid plant foliage frames available for disease analysis.",
                "treatment": get_disease_treatment(crop=canonical_video_crop, status="uncertain"),
            }
        elif ranked_diseases:
            top_dis = ranked_diseases[0]
            top_conf = top_dis["max_conf"]
            m2_summary = {
                "status": "detected",
                "has_disease": True,
                "primary_disease": top_dis["label"],
                "primary_disease_slug": top_dis["slug"],
                "confidence": round(top_conf, 4),
                "percentage": f"{top_conf * 100:.1f}%",
                "avg_confidence": round(top_dis["avg_conf"], 4),
                "supporting_frames": top_dis["count"],
                "evaluated_frames": valid_plant_frames,
                "detections_count": len(all_disease_detections),
                "detections": all_disease_detections,
                "message": f"Diagnosed {top_dis['label']} on {crop_display_label} ({top_conf * 100:.1f}% confidence across {top_dis['count']}/{valid_plant_frames} supporting frames).",
                "treatment": get_disease_treatment(crop=canonical_video_crop, disease=top_dis["slug"], status="diseased"),
            }
        elif healthy_frames_count >= max(1, int(valid_plant_frames * 0.40)):
            m2_summary = {
                "status": "healthy",
                "has_disease": False,
                "primary_disease": "Healthy Specimen / No Disease Detected",
                "primary_disease_slug": None,
                "confidence": 1.0,
                "percentage": "100.0%",
                "supporting_frames": healthy_frames_count,
                "evaluated_frames": valid_plant_frames,
                "detections_count": 0,
                "detections": [],
                "message": f"Verified healthy foliage for {crop_display_label} across {valid_plant_frames} video frames.",
                "treatment": get_disease_treatment(crop=canonical_video_crop, status="healthy"),
            }
        else:
            m2_summary = {
                "status": "uncertain",
                "has_disease": False,
                "primary_disease": "Inconclusive / Uncertain",
                "primary_disease_slug": None,
                "confidence": 0.0,
                "percentage": "N/A",
                "supporting_frames": 0,
                "evaluated_frames": valid_plant_frames,
                "detections_count": 0,
                "detections": [],
                "message": f"Condition uncertain across {valid_plant_frames} frames for {crop_display_label}. Crop-disease compatibility or confidence threshold not met.",
                "treatment": get_disease_treatment(crop=canonical_video_crop, status="uncertain"),
            }

        video_duration = v_res["video"].get("duration_seconds", 0.0)
        t_m2_ms = (time.perf_counter() - t_m2_start) * 1000
        t_total_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"[VIDEO_STAGE_TIMINGS] '{original_filename}' total={t_total_ms:.1f}ms "
            f"(m1_predict={t_v_predict_ms:.1f}ms, m2={t_m2_ms:.1f}ms, frames={v_res['frames_used']}, valid={valid_plant_frames})"
        )

        return {
            "status": video_crop_guard.status if valid_plant_frames > 0 else "rejected",
            "crop_status": video_crop_guard.crop_status if valid_plant_frames > 0 else "rejected",
            "reason_code": video_crop_guard.reason_code if valid_plant_frames > 0 else "non_plant_image",
            "predicted_crop": crop_display_label if valid_plant_frames > 0 else "No Valid Plant Frames",
            "predicted_class": canonical_video_crop if valid_plant_frames > 0 else None,
            "predicted_label": crop_display_label if valid_plant_frames > 0 else "No Valid Plant Frames",
            "confidence": crop_conf,
            "raw_confidence": video_crop_guard.raw_confidence if valid_plant_frames > 0 else 0.0,
            "percentage": f"{crop_conf * 100:.1f}%",
            "margin": video_crop_guard.margin if valid_plant_frames > 0 else 0.0,
            "entropy": video_crop_guard.entropy if valid_plant_frames > 0 else 1.0,
            "crop_guard": video_crop_guard.to_dict() if video_crop_guard else None,
            "warning": video_crop_guard.warning if valid_plant_frames > 0 else None,
            "frames_processed": v_res["frames_used"],
            "frames_used": v_res["frames_used"],
            "valid_frames_count": valid_plant_frames,
            "valid_plant_frames": valid_plant_frames,
            "total_decoded_frames": v_res.get("total_decoded_frames", v_res["video"].get("frame_count", 0)),
            "sampled_frames_count": len(frame_results),
            "accepted_plant_frames": valid_plant_frames,
            "rejected_frames_count": v_res["frames_rejected"],
            "model1_inference_count": v_res.get("model1_inference_count", len(frame_results)),
            "model2_inference_count": m2_inference_count,
            "frames_rejected": v_res["frames_rejected"],
            "total_evaluated": v_res["total_evaluated"],
            "video_duration_sec": video_duration,
            "fps": v_res["video"].get("fps", 30.0),
            "video_name": Path(original_filename).name,
            "video_metadata": v_res["video"],
            "crop_disagreement": v_res.get("crop_disagreement", 0.0),
            "crop_support_counts": v_res.get("crop_support_counts", {}),
            "contributed_frames_count": sum(1 for f in frame_results if f.get("contributed_to_crop")),
            "status_note": v_res.get("status_note"),
            "top_k": v_res["top_k"],
            "final_prediction": final_pred,
            "frame_results": frame_results,
            "frame_records": frame_results,
            "model2": m2_summary,
        }
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Model 3 Corn Phenotyping Services (Image & Video)
# ---------------------------------------------------------------------------

def _evaluate_corn_suitability(
    validation_dict: Optional[dict[str, Any]],
    crop_guard_dict: Optional[dict[str, Any]],
) -> tuple[bool, Optional[str], Optional[str], bool]:
    """Return (can_attempt_m3, rejection_reason, optional_warning, require_ear_override).

    If Safeguard A fails, blocks Model 3 immediately.
    If Model 1 leaf classifier identifies another crop (e.g. Garlic/Banana), permits Model 3
    ONLY to check for concrete FCOS corn ear detections (`require_ear_override=True`);
    if 0 ears are found, rejects cleanly as `not_suitable_for_corn_phenotyping`.
    """
    if validation_dict and validation_dict.get("valid") is False:
        reason = validation_dict.get("message") or "Image failed visual plant quality validation."
        return False, reason, None, False

    if not crop_guard_dict:
        return True, None, "Crop identity was not pre-screened; Model 3 results assume corn imagery.", False

    cg_status = crop_guard_dict.get("crop_status")
    pred_cls = (crop_guard_dict.get("predicted_class") or "").lower()
    pred_crop = crop_guard_dict.get("predicted_crop") or "Non-corn crop"
    raw_conf = float(crop_guard_dict.get("raw_confidence") or 0.0)
    top_cands = crop_guard_dict.get("top_candidates") or []

    if cg_status == "accepted":
        if pred_cls == "corn":
            return True, None, None, False
        reason = (
            f"Uploaded media was identified as {pred_crop} "
            f"(confidence {float(crop_guard_dict.get('confidence') or raw_conf) * 100:.1f}%), not Corn. "
            "Corn Phenotyping Model 3 only supports corn images."
        )
        return True, reason, None, True

    corn_in_top2 = any(
        normalize_crop_id(str(c.get("class_name", ""))) == "corn"
        for c in top_cands[:2]
    )
    if pred_cls == "corn" or corn_in_top2:
        return (
            True,
            None,
            "Model 1 could not definitively confirm Corn species from leaf texture alone; Model 3 structural metrics assume corn.",
            False,
        )

    if top_cands:
        top1 = top_cands[0]
        top1_cls = normalize_crop_id(str(top1.get("class_name", ""))) or str(top1.get("class_name", ""))
        top1_conf = float(top1.get("confidence") or 0.0)
        if top1_cls and top1_cls != "corn" and top1_conf >= 0.45:
            reason = (
                f"Uploaded media does not appear to be suitable corn imagery "
                f"(Model 1 top candidate: {format_class_name(top1_cls)} at {top1_conf * 100:.1f}%, status: {cg_status})."
            )
            return True, reason, None, True

    return (
        True,
        None,
        "Model 1 could not confirm crop species on this close-up/field view; verifying corn structures with Model 3.",
        False,
    )


def _has_model3_corn_evidence(m3_res: dict[str, Any]) -> bool:
    """Verify Model 3 detected meaningful corn ear, cob seed, or reproductive features."""
    if int(m3_res.get("ear_count") or 0) > 0:
        return True
    seed_reg = m3_res.get("seed_regions") or {}
    for k in ("filled_region", "empty_region"):
        if int((seed_reg.get(k) or {}).get("mask_area_pixels") or 0) >= 60:
            return True
    parts = m3_res.get("plant_parts") or {}
    for k in ("husk", "silk", "tassel"):
        if int((parts.get(k) or {}).get("mask_area_pixels") or 0) >= 60:
            return True
    return False


def _screen_image_for_corn_suitability(file_bytes: bytes) -> tuple[bool, Optional[str], Optional[str], bool, Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Run Safeguard A + lightweight Model 1 crop suitability check, unloading Model 1 before Model 3."""
    validation = validate_plant_image(file_bytes)
    val_dict = validation.to_dict()
    if not validation.valid:
        return False, validation.message, None, False, val_dict, None

    try:
        m1_model, idx_to_class, _ = get_model1()
        pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        if pil_img.width > 512 or pil_img.height > 512:
            pil_img.thumbnail((512, 512), Image.Resampling.BILINEAR)
        with torch.inference_mode():
            m1_result = predict_image(
                image_input=pil_img,
                model=m1_model,
                idx_to_class=idx_to_class,
                device=DEVICE,
                top_k=3,
                validate_plant=False,
            )
        crop_guard = evaluate_crop_acceptance(
            top_k_list=m1_result.get("top_k", []),
            raw_probabilities=m1_result.get("all_probabilities"),
            logits=m1_result.get("logits"),
            feature_vector=m1_result.get("feature_vector"),
        )
        cg_dict = crop_guard.to_dict()
        del m1_model, pil_img
    except Exception as exc:
        logger.warning(f"Model 1 corn suitability screening note: {exc}")
        cg_dict = None
    finally:
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model1()
        else:
            release_memory()

    ok, rej, warn, req_ear = _evaluate_corn_suitability(val_dict, cg_dict)
    return ok, rej, warn, req_ear, val_dict, cg_dict


def process_model3_image_inference(
    file_bytes: bytes,
    existing_image_result: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run Unified Corn Model 3 inference on an uploaded image with suitability gating and memory safety."""
    if existing_image_result is not None:
        val_dict = existing_image_result.get("validation")
        cg_dict = existing_image_result.get("crop_guard")
        ok, rej_reason, suit_warning, require_ear_override = _evaluate_corn_suitability(val_dict, cg_dict)
    else:
        ok, rej_reason, suit_warning, require_ear_override, val_dict, cg_dict = _screen_image_for_corn_suitability(file_bytes)

    try:
        orig_pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        orig_preview_b64 = pil_to_base64_data_url(orig_pil, format="JPEG", quality=85, max_dim=720)
    except Exception:
        orig_preview_b64 = None

    if not ok:
        return {
            "status": "not_suitable_for_corn_phenotyping",
            "suitability_reason": rej_reason,
            "suitability_warning": None,
            "message": rej_reason,
            "ear_count": 0,
            "ear_detections": [],
            "per_ear_seed_fill_status": "per_ear_fill_not_assessable",
            "per_ear_seed_fill": [],
            "visible_cob_surface_fill": {"assessable": False, "status": "not_assessable", "is_approximate": True},
            "seed_regions": {},
            "plant_parts": {},
            "pathology": {},
            "annotated_preview_url": orig_preview_b64,
            "original_preview_url": orig_preview_b64,
            "validation": val_dict,
            "crop_guard": cg_dict,
        }

    if not MODEL3_CHECKPOINT.exists():
        return {
            "status": "unavailable",
            "message": f"Model 3 checkpoint not found at {MODEL3_CHECKPOINT}.",
            "ear_count": 0,
            "ear_detections": [],
            "annotated_preview_url": orig_preview_b64,
            "original_preview_url": orig_preview_b64,
        }

    m3 = None
    try:
        m3 = get_model3()
        res = m3.analyze_image(file_bytes, return_annotated=True)

        if require_ear_override:
            if int(res.get("ear_count") or 0) < 1:
                return {
                    "status": "not_suitable_for_corn_phenotyping",
                    "suitability_reason": rej_reason,
                    "suitability_warning": None,
                    "message": rej_reason,
                    "ear_count": 0,
                    "ear_detections": [],
                    "per_ear_seed_fill_status": "per_ear_fill_not_assessable",
                    "per_ear_seed_fill": [],
                    "visible_cob_surface_fill": {"assessable": False, "status": "not_assessable", "is_approximate": True},
                    "seed_regions": {},
                    "plant_parts": {},
                    "pathology": {},
                    "annotated_preview_url": orig_preview_b64,
                    "original_preview_url": orig_preview_b64,
                    "validation": val_dict,
                    "crop_guard": cg_dict,
                }
            pred_label = (cg_dict or {}).get("predicted_crop", "non-corn")
            suit_warning = (
                f"Model 1 leaf classifier predicted '{pred_label}' on field/stalk foliage, "
                f"but Model 3 detected {res['ear_count']} corn ear(s)."
            )

        # If Model 1 could not confirm corn crop, verify Model 3 saw at least some corn structural cues
        if suit_warning and not require_ear_override and not _has_model3_corn_evidence(res):
            return {
                "status": "not_suitable_for_corn_phenotyping",
                "suitability_reason": (
                    "Could not verify corn identity or corn structures (no ear detections, cob seed regions, silk, tassel, or husk detected)."
                ),
                "suitability_warning": None,
                "message": "Uploaded image does not contain verified corn plant or cob structures for Model 3 phenotyping.",
                "ear_count": 0,
                "ear_detections": [],
                "per_ear_seed_fill_status": "per_ear_fill_not_assessable",
                "per_ear_seed_fill": [],
                "visible_cob_surface_fill": {"assessable": False, "status": "not_assessable", "is_approximate": True},
                "seed_regions": res.get("seed_regions", {}),
                "plant_parts": {},
                "pathology": {},
                "annotated_preview_url": orig_preview_b64,
                "original_preview_url": orig_preview_b64,
                "validation": val_dict,
                "crop_guard": cg_dict,
            }

        res["status"] = "partial_warning" if suit_warning else "success"
        res["suitability_warning"] = suit_warning
        res["checkpoint"] = str(MODEL3_CHECKPOINT.name)
        res["original_preview_url"] = orig_preview_b64
        res["unsupported_or_limited"] = {
            "plant": "disabled_no_annotations",
            "per_ear_seed_fill": res.get("per_ear_seed_fill_status", "per_ear_fill_not_assessable"),
            "underdeveloped_region": "experimental_unreliable",
            "damaged_region": "domain_limited",
            "bud": "not_supported_in_v1",
        }
        res["count_methodology"] = {
            "ear": "object_detection",
            "segmentation_parts": "estimated_connected_components",
        }
        return res
    except Exception as exc:
        logger.error(f"Model 3 image inference failed: {exc}", exc_info=True)
        return {
            "status": "error",
            "message": f"Model 3 image phenotyping failed: {str(exc)}",
            "ear_count": 0,
            "ear_detections": [],
            "annotated_preview_url": orig_preview_b64,
            "original_preview_url": orig_preview_b64,
        }
    finally:
        if m3 is not None:
            del m3
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model3()
        else:
            release_memory()


def process_model3_video_inference(
    file_bytes: bytes,
    original_filename: str = "video.mp4",
    target_frames: Optional[int] = None,
    sample_fps: Optional[float] = 2.0,
    existing_video_result: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Extract video frames, gate for corn suitability, and run Model 3 MultiFrameTracker inference."""
    from model1_test_app.video_inference import extract_adaptive_video_frames

    if not MODEL3_CHECKPOINT.exists():
        return {
            "status": "unavailable",
            "message": f"Model 3 checkpoint not found at {MODEL3_CHECKPOINT}.",
            "unique_ear_count": 0,
            "frame_results": [],
        }

    # Pre-check suitability if Model 1 already ran on video
    suit_warning: Optional[str] = None
    if existing_video_result is not None:
        if existing_video_result.get("valid_plant_frames", 0) == 0 or existing_video_result.get("status") in ("rejected", "error"):
            reason = (
                (existing_video_result.get("crop_guard") or {}).get("user_message")
                or existing_video_result.get("message")
                or "No usable corn plant frames detected in video."
            )
            return {
                "status": "not_suitable_for_corn_phenotyping",
                "suitability_reason": reason,
                "message": reason,
                "unique_ear_count": 0,
                "frame_results": [],
            }
        ok, rej_reason, suit_warning, _ = _evaluate_corn_suitability(
            {"valid": True}, existing_video_result.get("crop_guard")
        )
        if not ok:
            return {
                "status": "not_suitable_for_corn_phenotyping",
                "suitability_reason": rej_reason,
                "message": rej_reason,
                "unique_ear_count": 0,
                "frame_results": [],
            }

    suffix = Path(original_filename).suffix.lower() or ".mp4"
    temp_path = None
    m3 = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=TEMP_MEDIA_DIR, delete=False) as tmp:
            tmp.write(file_bytes)
            temp_path = Path(tmp.name)

        eff_fps = float(sample_fps) if (sample_fps is not None and float(sample_fps) > 0) else 2.0
        ext_res = extract_adaptive_video_frames(
            video_path=temp_path,
            sample_fps=eff_fps,
            target_frames=target_frames,
            quality_filter=True,
            max_frame_dimension=512,
        )
        selected = ext_res.get("selected_frames", [])
        if not selected:
            return {
                "status": "not_suitable_for_corn_phenotyping",
                "suitability_reason": "No clear, non-blurry frames could be extracted from the uploaded video.",
                "message": "No usable frames extracted from video.",
                "unique_ear_count": 0,
                "frame_results": [],
            }

        pil_frames: list[Image.Image] = []
        timestamps: list[float] = []
        for rec in selected:
            bgr = rec.get("frame_bgr")
            if bgr is not None:
                import cv2 as _cv2
                rgb = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB)
                pil_frames.append(Image.fromarray(rgb))
            elif rec.get("thumbnail") is not None:
                pil_frames.append(rec["thumbnail"].convert("RGB"))
            timestamps.append(float(rec.get("timestamp_seconds", 0.0)))
            rec["frame_bgr"] = None
            rec["thumbnail"] = None

        if not pil_frames:
            return {
                "status": "not_suitable_for_corn_phenotyping",
                "suitability_reason": "Failed to decode sampled frames from video.",
                "message": "Failed to decode sampled frames from video.",
                "unique_ear_count": 0,
                "frame_results": [],
            }

        # Lightweight Model 1 suitability check on up to 3 evenly spaced sampled frames if Model 1 didn't already run
        if existing_video_result is None:
            sample_idxs = sorted({0, len(pil_frames) // 2, len(pil_frames) - 1})
            try:
                m1_model, idx_to_class, _ = get_model1()
                confirmed_non_corn: list[str] = []
                saw_corn = False
                for s_i in sample_idxs:
                    m1_r = predict_image(
                        image_input=pil_frames[s_i],
                        model=m1_model,
                        idx_to_class=idx_to_class,
                        device=DEVICE,
                        top_k=3,
                        validate_plant=False,
                    )
                    cg = evaluate_crop_acceptance(
                        top_k_list=m1_r.get("top_k", []),
                        raw_probabilities=m1_r.get("all_probabilities"),
                        logits=m1_r.get("logits"),
                        feature_vector=m1_r.get("feature_vector"),
                    )
                    if cg.crop_status == "accepted" and cg.predicted_class == "corn":
                        saw_corn = True
                    elif cg.crop_status == "accepted" and cg.predicted_class != "corn":
                        confirmed_non_corn.append(f"{cg.predicted_crop} ({cg.confidence*100:.0f}%)")
                del m1_model
            except Exception as exc:
                logger.warning(f"Video Model 1 screening note: {exc}")
                confirmed_non_corn = []
                saw_corn = False
            finally:
                if model_manager.is_sequential_swapping_enabled:
                    model_manager.unload_model1()
                else:
                    release_memory()

            if confirmed_non_corn and not saw_corn:
                return {
                    "status": "not_suitable_for_corn_phenotyping",
                    "suitability_reason": (
                        f"Video frames were identified as {confirmed_non_corn[0]}, not Corn. Corn Phenotyping Model 3 only supports corn videos."
                    ),
                    "message": f"Uploaded video appears to show {confirmed_non_corn[0]}, not Corn.",
                    "unique_ear_count": 0,
                    "frame_results": [],
                }
            if not saw_corn:
                suit_warning = "Model 1 could not confirm Corn crop across sampled frames; Model 3 structural metrics assume corn."

        m3 = get_model3()
        vid_res = m3.analyze_video_frames(
            pil_frames,
            timestamps_sec=timestamps,
            sample_fps=float(ext_res.get("sample_fps") or eff_fps),
            return_annotated_frames=True,
        )

        # If unconfirmed crop AND Model 3 found zero ears/reproductive structures across all frames, mark unsuitable
        has_any_ear = int(vid_res.get("provisional_ear_count") or 0) > 0
        agg_parts = vid_res.get("aggregated_plant_parts") or {}
        has_corn_repro = any(int((agg_parts.get(k) or {}).get("frames_present") or 0) > 0 for k in ("husk", "silk", "tassel"))
        if suit_warning and not has_any_ear and not has_corn_repro:
            return {
                "status": "not_suitable_for_corn_phenotyping",
                "suitability_reason": "No corn ears, husk, silk, tassel, or confirmed corn crop detected in sampled video frames.",
                "message": "Video does not contain verified corn plant or ear structures for Model 3 phenotyping.",
                "unique_ear_count": 0,
                "frame_results": [],
            }

        # Use peak-ear frame (or first frame) as top-level annotated preview URL
        best_frame_preview = None
        if vid_res.get("frame_results"):
            sorted_fr = sorted(vid_res["frame_results"], key=lambda r: r.get("ear_count", 0), reverse=True)
            best_frame_preview = sorted_fr[0].get("annotated_image_url")

        vid_res["status"] = "partial_warning" if suit_warning else "success"
        vid_res["suitability_warning"] = suit_warning
        vid_res["checkpoint"] = str(MODEL3_CHECKPOINT.name)
        vid_res["video_name"] = Path(original_filename).name
        vid_res["video_metadata"] = ext_res.get("metadata", {})
        vid_res["annotated_preview_url"] = best_frame_preview
        return vid_res
    except Exception as exc:
        logger.error(f"Model 3 video inference failed: {exc}", exc_info=True)
        return {
            "status": "error",
            "message": f"Model 3 video phenotyping failed: {str(exc)}",
            "unique_ear_count": 0,
            "frame_results": [],
        }
    finally:
        if m3 is not None:
            del m3
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model3()
        else:
            release_memory()
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Model 3.1 Corn Cob Detection & Counting Services (Image + Video Tracking)
# ---------------------------------------------------------------------------

def _validate_cob_image_basic(file_bytes: bytes) -> tuple[bool, Optional[str], Optional[np.ndarray]]:
    """Verify image integrity without enforcing leaf-only vegetation checks."""
    import cv2 as _cv2

    if not file_bytes:
        return False, "Uploaded image file is empty.", None
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
    if bgr is None:
        try:
            pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            bgr = _cv2.cvtColor(np.array(pil), _cv2.COLOR_RGB2BGR)
        except Exception:
            return False, "Could not decode image file. Please upload a valid JPG, PNG, or WebP photo.", None

    h, w = bgr.shape[:2]
    if min(h, w) < 64:
        return False, f"Image resolution ({w}x{h}) is too small for reliable corn cob detection.", bgr

    gray = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2GRAY)
    mean_b = float(gray.mean())
    std_b = float(gray.std())
    if mean_b < 8.0 or std_b < 3.5:
        return False, "Uploaded image appears uniformly dark or completely blank without discernible structure.", bgr
    return True, None, bgr


def process_model3_1_image_inference(
    file_bytes: bytes,
    target_class: Optional[str] = None,
) -> dict[str, Any]:
    """Run Model 3.1 YOLOX-S corn cob & tomato detection & counting safely on an image."""
    ok, err_msg, bgr = _validate_cob_image_basic(file_bytes)
    orig_b64 = None
    try:
        orig_pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        orig_b64 = pil_to_base64_data_url(orig_pil, format="JPEG", quality=85, max_dim=720)
    except Exception:
        pass

    if not ok or bgr is None:
        return {
            "status": "not_suitable_for_corn_cob_counting",
            "suitability_reason": err_msg,
            "message": err_msg,
            "cob_count": 0,
            "total_count": 0,
            "corn_cob_count": 0,
            "tomato_count": 0,
            "counts_by_class": {"corn_cob": 0, "tomato": 0},
            "target_class": target_class,
            "cob_detections": [],
            "detections": [],
            "annotated_preview_url": orig_b64,
            "original_preview_url": orig_b64,
        }

    if not MODEL3_1_CHECKPOINT.exists():
        return {
            "status": "unavailable",
            "message": f"Model 3.1 checkpoint not found at {MODEL3_1_CHECKPOINT}.",
            "cob_count": 0,
            "total_count": 0,
            "corn_cob_count": 0,
            "tomato_count": 0,
            "counts_by_class": {"corn_cob": 0, "tomato": 0},
            "target_class": target_class,
            "cob_detections": [],
            "detections": [],
            "annotated_preview_url": orig_b64,
            "original_preview_url": orig_b64,
        }

    m31 = None
    try:
        m31 = get_model3_1()
        res = m31.analyze_image(
            bgr,
            return_annotated=True,
            multi_scale=True,
            include_background_cobs=True,
            target_class=target_class,
        )
        res["checkpoint"] = str(MODEL3_1_CHECKPOINT.name)
        res["original_preview_url"] = orig_b64 or res.get("original_preview_url")
        return res
    except Exception as exc:
        logger.error(f"Model 3.1 image inference failed: {exc}", exc_info=True)
        return {
            "status": "error",
            "message": f"Model 3.1 image inference failed: {str(exc)}",
            "cob_count": 0,
            "total_count": 0,
            "corn_cob_count": 0,
            "tomato_count": 0,
            "counts_by_class": {"corn_cob": 0, "tomato": 0},
            "target_class": target_class,
            "cob_detections": [],
            "detections": [],
            "annotated_preview_url": orig_b64,
            "original_preview_url": orig_b64,
        }
    finally:
        if m31 is not None:
            del m31
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model3_1()
        else:
            release_memory()


def process_model3_1_video_inference(
    file_bytes: bytes,
    original_filename: str = "video.mp4",
    target_frames: Optional[int] = None,
    sample_fps: Optional[float] = 4.0,
    target_class: Optional[str] = None,
) -> dict[str, Any]:
    """Extract video frames cleanly and run Model 3.1 YOLOX-S + MultiFrameTracker."""
    from model1_test_app.video_inference import extract_adaptive_video_frames

    if not MODEL3_1_CHECKPOINT.exists():
        return {
            "status": "unavailable",
            "message": f"Model 3.1 checkpoint not found at {MODEL3_1_CHECKPOINT}.",
            "unique_cob_count": 0,
            "unique_total_count": 0,
            "unique_corn_cobs": 0,
            "unique_tomatoes": 0,
            "unique_counts_by_class": {"corn_cob": 0, "tomato": 0},
            "target_class": target_class,
            "provisional_cob_count": 0,
            "frame_results": [],
        }

    suffix = Path(original_filename).suffix.lower() or ".mp4"
    temp_path = None
    m31 = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=TEMP_MEDIA_DIR, delete=False) as tmp:
            tmp.write(file_bytes)
            temp_path = Path(tmp.name)

        eff_fps = float(sample_fps) if (sample_fps is not None and float(sample_fps) > 0) else 4.0
        ext_res = extract_adaptive_video_frames(
            video_path=temp_path,
            sample_fps=eff_fps,
            target_frames=target_frames,
            max_target=48,
            quality_filter=True,
            max_frame_dimension=720,
        )
        selected = ext_res.get("selected_frames", [])
        blur_notes: Optional[str] = None
        if not selected:
            # Fallback without strict blur filtering for handheld shaky clips
            ext_res = extract_adaptive_video_frames(
                video_path=temp_path,
                sample_fps=eff_fps,
                target_frames=target_frames,
                max_target=48,
                quality_filter=False,
                max_frame_dimension=720,
            )
            selected = ext_res.get("selected_frames", [])
            if selected:
                blur_notes = "Video contained blurry/low-contrast frames; confidence and tracking continuity may be reduced."

        if not selected:
            return {
                "status": "not_suitable_for_corn_cob_counting",
                "suitability_reason": "No usable video frames could be decoded from the uploaded clip.",
                "message": "No usable frames extracted from video.",
                "unique_cob_count": 0,
                "frame_results": [],
            }

        frames_bgr: list[np.ndarray] = []
        timestamps: list[float] = []
        for rec in selected:
            bgr = rec.get("frame_bgr")
            if bgr is not None:
                frames_bgr.append(bgr)
            elif rec.get("thumbnail") is not None:
                import cv2 as _cv2
                frames_bgr.append(_cv2.cvtColor(np.array(rec["thumbnail"].convert("RGB")), _cv2.COLOR_RGB2BGR))
            timestamps.append(float(rec.get("timestamp_seconds", 0.0)))
            rec["frame_bgr"] = None
            rec["thumbnail"] = None

        m31 = get_model3_1()
        vid_res = m31.analyze_video_frames(
            frames_bgr,
            timestamps_sec=timestamps,
            sample_fps=float(ext_res.get("sample_fps") or eff_fps),
            save_annotated_video_dir=TEMP_MEDIA_DIR,
            blur_notes=blur_notes,
            target_class=target_class,
        )
        vid_res["checkpoint"] = str(MODEL3_1_CHECKPOINT.name)
        vid_res["video_name"] = Path(original_filename).name
        vid_res["video_metadata"] = ext_res.get("metadata", {})
        if vid_res.get("annotated_video_filename"):
            vid_res["annotated_video_url"] = f"/api/media/{vid_res['annotated_video_filename']}"
        return vid_res
    except Exception as exc:
        logger.error(f"Model 3.1 video inference failed: {exc}", exc_info=True)
        return {
            "status": "error",
            "message": f"Model 3.1 video cob counting failed: {str(exc)}",
            "unique_cob_count": 0,
            "frame_results": [],
        }
    finally:
        if m31 is not None:
            del m31
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model3_1()
        else:
            release_memory()
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


_CORN_COB_FILL_QUERY_RE = re.compile(
    r"\b(corn|maize|cob|cobs|ear|ears|kernel|kernels|fill|filled|half[- ]?filled|empty|bhutt[ae]|makk[aei]|tip\s+void)\b|%",
    re.IGNORECASE,
)


def _should_skip_cob_fill_for_non_corn(
    existing_result: Optional[dict[str, Any]],
    explicit_fill_requested: bool,
    query: str = "",
) -> bool:
    """Suppress secondary cob-fill advisor ONLY when Model 1 high-confidently (>=0.80) confirmed a non-corn leaf AND query has no corn/cob/fill terms."""
    if explicit_fill_requested or not existing_result:
        return False
    if query and _CORN_COB_FILL_QUERY_RE.search(query):
        return False
    cg = existing_result.get("crop_guard") or {}
    if cg and cg.get("proceed_to_disease_detection") is False:
        return False
    pred_crop = str(existing_result.get("predicted_crop") or cg.get("predicted_crop") or "").lower()
    if not pred_crop or "corn" in pred_crop or "maize" in pred_crop:
        return False
    conf_raw = (
        existing_result.get("confidence")
        if existing_result.get("confidence") is not None
        else cg.get("confidence")
    )
    try:
        conf = float(conf_raw) if conf_raw is not None else 0.0
    except (TypeError, ValueError):
        conf = 0.0
    # Peeled yellow/orange cobs often misclassify as Carrot/Citrus around 0.45-0.75; never suppress below 0.80
    if conf < 0.80:
        return False
    return True


def _expand_and_clamp_bbox(
    bbox_xyxy: list[float] | tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    pad_frac: float = 0.12,
) -> tuple[int, int, int, int]:
    """Expand an [x1, y1, x2, y2] box by `pad_frac` per side and clamp to image bounds."""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    px = bw * pad_frac
    py = bh * pad_frac
    cx1 = max(0, int(math.floor(x1 - px)))
    cy1 = max(0, int(math.floor(y1 - py)))
    cx2 = min(img_w, int(math.ceil(x2 + px)))
    cy2 = min(img_h, int(math.ceil(y2 + py)))
    if cx2 <= cx1 + 1:
        cx2 = min(img_w, cx1 + 2)
    if cy2 <= cy1 + 1:
        cy2 = min(img_h, cy1 + 2)
    return cx1, cy1, cx2, cy2


def _build_per_cob_entry(
    cob_id: int,
    bbox_xyxy: list[float],
    crop_xyxy: tuple[int, int, int, int],
    filled_px: int,
    empty_px: int,
    diseased_px: int,
    mask_orig: Optional[np.ndarray] = None,
    confidence: Optional[float] = None,
    is_confirmed: Optional[bool] = None,
) -> dict[str, Any]:
    from corn_phenotyping.advisory.cob_fill_advisor import classify_cob_health

    tot = filled_px + empty_px + diseased_px
    if tot > 0:
        f_pct = round(100.0 * filled_px / float(tot), 2)
        e_pct = round(100.0 * empty_px / float(tot), 2)
        d_pct = round(max(0.0, 100.0 - f_pct - e_pct), 2)
    else:
        f_pct = e_pct = d_pct = 0.0
    cls_info = classify_cob_health(f_pct, e_pct, d_pct)
    entry: dict[str, Any] = {
        "cob_id": int(cob_id),
        "label": f"Cob #{int(cob_id)}",
        "bbox_xyxy": [round(float(v), 1) for v in bbox_xyxy],
        "filled_pct": f_pct,
        "empty_pct": e_pct,
        "diseased_pct": d_pct,
        "filled_pixels": int(filled_px),
        "empty_pixels": int(empty_px),
        "diseased_pixels": int(diseased_px),
        "total_cob_pixels": int(tot),
        "condition_label": cls_info["condition_label"],
        "status_badge": cls_info["status_badge"],
        "action_tag": cls_info["action_tag"],
        "badge_tone": cls_info["badge_tone"],
        "remove_plant": bool(cls_info["remove_plant"]),
        "_mask_orig": mask_orig,
        "_crop_xyxy": crop_xyxy,
    }
    if confidence is not None:
        entry["detection_confidence"] = round(float(confidence), 4)
    if is_confirmed is not None:
        entry["is_confirmed"] = bool(is_confirmed)
    return entry


def _strip_internal_cob_keys(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in e.items() if not k.startswith("_")} for e in entries]


def process_cob_fill_v2_image_inference(
    file_bytes: bytes,
    query: str = "",
    existing_image_result: Optional[dict[str, Any]] = None,
    explicit_fill_requested: bool = False,
) -> Optional[dict[str, Any]]:
    """Run sequential Model 3.1 per-cob localization -> Model 3 Cob-Fill v2 segmentation + Per-Cob Advisor."""
    if _should_skip_cob_fill_for_non_corn(existing_image_result, explicit_fill_requested, query=query):
        return None
    if not MODEL3_COB_FILL_V2_CHECKPOINT.exists():
        if not explicit_fill_requested:
            return None
        return {
            "status": "unavailable",
            "assessable": False,
            "message": f"Cob-Fill v2 checkpoint not found at {MODEL3_COB_FILL_V2_CHECKPOINT}.",
        }

    from corn_phenotyping.advisory.cob_fill_advisor import advise_per_cob_and_field
    from corn_phenotyping.segmentation.cob_fill_net import _encode_rgb_data_url, render_per_cob_combined_overlay
    import cv2 as _cv2

    m31 = None
    cfv2 = None
    det_peak_vram = 0.0
    cob_detections: list[dict[str, Any]] = []

    try:
        pil_rgb = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        base_rgb = np.asarray(pil_rgb, dtype=np.uint8)
        oh, ow = base_rgb.shape[:2]
        img_bgr = _cv2.cvtColor(base_rgb, _cv2.COLOR_RGB2BGR)

        # Stage 1: Model 3.1 cob localization (unloaded before loading Cob-Fill v2)
        if MODEL3_1_CHECKPOINT.exists():
            try:
                m31 = get_model3_1()
                det_res = m31.analyze_image(
                    img_bgr,
                    return_annotated=False,
                    multi_scale=True,
                    include_background_cobs=True,
                )
                det_peak_vram = float(det_res.get("peak_inference_vram_mb") or 0.0)
                cob_detections = det_res.get("cob_detections") or []
            except Exception as det_exc:
                logger.warning(f"Model 3.1 pre-localization skipped in Cob-Fill pipeline: {det_exc}")
                cob_detections = []
            finally:
                if m31 is not None:
                    del m31
                    m31 = None
                if model_manager.is_sequential_swapping_enabled:
                    model_manager.unload_model3_1()
                else:
                    release_memory()

        # Stage 2: Model 3 Cob-Fill v2 per-cob segmentation + macro close-up fallback
        cfv2 = get_model3_cob_fill()
        seg_peak_vram = 0.0
        per_cob_entries: list[dict[str, Any]] = []

        if cob_detections:
            for det in cob_detections[:24]:
                bbox = det.get("bbox_xyxy")
                if not bbox or len(bbox) != 4:
                    continue
                cx1, cy1, cx2, cy2 = _expand_and_clamp_bbox(bbox, img_w=ow, img_h=oh, pad_frac=0.12)
                crop_pil = pil_rgb.crop((cx1, cy1, cx2, cy2))
                seg = cfv2.segment_pil_to_mask(crop_pil, min_pixels=40)
                seg_peak_vram = max(seg_peak_vram, float(seg.get("peak_vram_mb") or 0.0))
                if int(seg["total_cob_px"]) < 40:
                    continue
                per_cob_entries.append(
                    _build_per_cob_entry(
                        cob_id=int(det.get("cob_id") or (len(per_cob_entries) + 1)),
                        bbox_xyxy=bbox,
                        crop_xyxy=(cx1, cy1, cx2, cy2),
                        filled_px=seg["filled_px"],
                        empty_px=seg["empty_px"],
                        diseased_px=seg["diseased_px"],
                        mask_orig=seg["mask_orig"],
                        confidence=det.get("confidence"),
                    )
                )

        # Fallback: full-image segmentation if Model 3.1 found 0 boxes (macro peeled cob close-up)
        if not per_cob_entries:
            full_seg = cfv2.segment_pil_to_mask(pil_rgb)
            seg_peak_vram = max(seg_peak_vram, float(full_seg.get("peak_vram_mb") or 0.0))
            if full_seg["assessable"]:
                fg_ys, fg_xs = np.where(full_seg["mask_orig"] > 0)
                macro_box = (
                    [float(fg_xs.min()), float(fg_ys.min()), float(fg_xs.max()), float(fg_ys.max())]
                    if fg_xs.size > 0
                    else [0.0, 0.0, float(ow), float(oh)]
                )
                per_cob_entries.append(
                    _build_per_cob_entry(
                        cob_id=1,
                        bbox_xyxy=macro_box,
                        crop_xyxy=(0, 0, ow, oh),
                        filled_px=full_seg["filled_px"],
                        empty_px=full_seg["empty_px"],
                        diseased_px=full_seg["diseased_px"],
                        mask_orig=full_seg["mask_orig"],
                    )
                )

        filled_sum = sum(int(e["filled_pixels"]) for e in per_cob_entries)
        empty_sum = sum(int(e["empty_pixels"]) for e in per_cob_entries)
        diseased_sum = sum(int(e["diseased_pixels"]) for e in per_cob_entries)
        total_cob_px = filled_sum + empty_sum + diseased_sum
        assessable = bool(per_cob_entries) and total_cob_px > 0

        if not assessable and not explicit_fill_requested:
            return None

        if assessable:
            filled_pct = round(100.0 * filled_sum / float(total_cob_px), 2)
            empty_pct = round(100.0 * empty_sum / float(total_cob_px), 2)
            diseased_pct = round(max(0.0, 100.0 - filled_pct - empty_pct), 2)
        else:
            filled_pct = empty_pct = diseased_pct = None

        cov_ratio = float(total_cob_px) / float(max(1, ow * oh))
        clean_per_cob = _strip_internal_cob_keys(per_cob_entries)
        bundle = advise_per_cob_and_field(
            clean_per_cob,
            {
                "filled_pct": float(filled_pct or 0.0),
                "empty_pct": float(empty_pct or 0.0),
                "diseased_pct": float(diseased_pct or 0.0),
                "assessable": assessable,
                "cob_coverage_ratio": cov_ratio,
            },
            query=query,
        )

        ann_rgb = render_per_cob_combined_overlay(base_rgb, per_cob_entries) if assessable else base_rgb
        ann_url = _encode_rgb_data_url(ann_rgb, max_dim=860, quality=88)
        orig_url = _encode_rgb_data_url(base_rgb, max_dim=720, quality=85)

        return {
            "status": "success" if assessable else "insufficient_cob_evidence",
            "model_version": "model3_cob_fill_v2",
            "checkpoint": str(MODEL3_COB_FILL_V2_CHECKPOINT.name),
            "assessable": assessable,
            "cob_count": len(clean_per_cob),
            "filled_pct": filled_pct,
            "empty_pct": empty_pct,
            "diseased_pct": diseased_pct,
            "pixel_counts": {
                "filled_pixels": filled_sum,
                "empty_pixels": empty_sum,
                "diseased_pixels": diseased_sum,
                "total_cob_pixels": total_cob_px,
                "cob_coverage_ratio": round(cov_ratio, 4),
            },
            "per_cob_results": clean_per_cob,
            "flagged_cobs_for_removal": bundle["flagged_cobs_for_removal"],
            "collective_summary": bundle["collective_summary"],
            "advisory": bundle["advisory"],
            "peak_inference_vram_mb": round(max(det_peak_vram, seg_peak_vram), 2),
            "annotated_preview_url": ann_url,
            "original_preview_url": orig_url,
        }
    except Exception as exc:
        logger.error(f"Model 3 Cob-Fill v2 image inference failed: {exc}", exc_info=True)
        return {
            "status": "error",
            "assessable": False,
            "message": f"Cob-Fill v2 inference failed: {str(exc)}",
        }
    finally:
        if m31 is not None:
            del m31
        if cfv2 is not None:
            del cfv2
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model3_1()
            model_manager.unload_model3_cob_fill()
        else:
            release_memory()


def process_cob_fill_v2_video_inference(
    file_bytes: bytes,
    original_filename: str = "video.mp4",
    query: str = "",
    target_frames: Optional[int] = None,
    sample_fps: Optional[float] = 2.0,
    existing_video_result: Optional[dict[str, Any]] = None,
    explicit_fill_requested: bool = False,
) -> Optional[dict[str, Any]]:
    """Run sequential Model 3.1 track localization -> Model 3 Cob-Fill v2 per-track video segmentation + Advisor."""
    from corn_phenotyping.advisory.cob_fill_advisor import advise_per_cob_and_field
    from corn_phenotyping.segmentation.cob_fill_net import _encode_rgb_data_url, render_per_cob_combined_overlay
    from model1_test_app.video_inference import extract_adaptive_video_frames
    import cv2 as _cv2

    if _should_skip_cob_fill_for_non_corn(existing_video_result, explicit_fill_requested, query=query):
        return None
    if not MODEL3_COB_FILL_V2_CHECKPOINT.exists():
        if not explicit_fill_requested:
            return None
        return {
            "status": "unavailable",
            "assessable": False,
            "is_video": True,
            "message": f"Cob-Fill v2 checkpoint not found at {MODEL3_COB_FILL_V2_CHECKPOINT}.",
        }

    suffix = Path(original_filename).suffix.lower() or ".mp4"
    temp_path = None
    m31 = None
    cfv2 = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=TEMP_MEDIA_DIR, delete=False) as tmp:
            tmp.write(file_bytes)
            temp_path = Path(tmp.name)

        eff_fps = float(sample_fps) if (sample_fps is not None and float(sample_fps) > 0) else 2.0
        eff_target = min(8, int(target_frames)) if target_frames else 8
        ext_res = extract_adaptive_video_frames(
            video_path=temp_path,
            sample_fps=eff_fps,
            target_frames=eff_target,
            max_target=8,
            quality_filter=True,
            max_frame_dimension=720,
        )
        selected = ext_res.get("selected_frames", [])
        if not selected:
            ext_res = extract_adaptive_video_frames(
                video_path=temp_path,
                sample_fps=eff_fps,
                target_frames=eff_target,
                max_target=8,
                quality_filter=False,
                max_frame_dimension=720,
            )
            selected = ext_res.get("selected_frames", [])

        if not selected:
            if not explicit_fill_requested:
                return None
            return {
                "status": "insufficient_cob_evidence",
                "assessable": False,
                "is_video": True,
                "message": "No usable video frames could be decoded.",
            }

        frames_bgr: list[np.ndarray] = []
        frames_rgb: list[np.ndarray] = []
        timestamps: list[float] = []
        for rec in selected[:8]:
            bgr = rec.get("frame_bgr")
            if bgr is not None:
                frames_bgr.append(bgr)
                frames_rgb.append(_cv2.cvtColor(bgr, _cv2.COLOR_BGR2RGB))
            elif rec.get("thumbnail") is not None:
                rgb_arr = np.array(rec["thumbnail"].convert("RGB"))
                frames_rgb.append(rgb_arr)
                frames_bgr.append(_cv2.cvtColor(rgb_arr, _cv2.COLOR_RGB2BGR))
            else:
                continue
            timestamps.append(float(rec.get("timestamp_seconds", 0.0)))
            rec["frame_bgr"] = None
            rec["thumbnail"] = None

        if not frames_bgr:
            return None if not explicit_fill_requested else {
                "status": "insufficient_cob_evidence",
                "assessable": False,
                "is_video": True,
                "message": "No usable frames extracted from video.",
            }

        # Stage 1: Model 3.1 persistent tracking across sampled frames (unloaded before loading Cob-Fill v2)
        det_peak_vram = 0.0
        m31_vid = None
        if MODEL3_1_CHECKPOINT.exists():
            try:
                m31 = get_model3_1()
                m31_vid = m31.analyze_video_frames(
                    frames_bgr,
                    timestamps_sec=timestamps,
                    sample_fps=eff_fps,
                    save_annotated_video_dir=None,
                    multi_scale=False,
                )
                det_peak_vram = float(m31_vid.get("peak_inference_vram_mb") or 0.0)
            except Exception as det_exc:
                logger.warning(f"Model 3.1 video tracking skipped in Cob-Fill pipeline: {det_exc}")
                m31_vid = None
            finally:
                if m31 is not None:
                    del m31
                    m31 = None
                if model_manager.is_sequential_swapping_enabled:
                    model_manager.unload_model3_1()
                else:
                    release_memory()

        # Stage 2: Model 3 Cob-Fill v2 per-track segmentation
        cfv2 = get_model3_cob_fill()
        seg_peak_vram = 0.0
        frame_results = (m31_vid or {}).get("frame_results") or []

        # track_id -> aggregated px & per-frame overlay metadata
        track_stats: dict[int, dict[str, Any]] = {}
        frame_overlay_entries: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(frames_rgb))}
        assessable_frame_indices: set[int] = set()

        for f_idx, fr in enumerate(frame_results):
            if f_idx >= len(frames_rgb):
                break
            rgb_arr = frames_rgb[f_idx]
            fh, fw = rgb_arr.shape[:2]
            pil_full = Image.fromarray(rgb_arr)
            for tc in fr.get("tracked_cobs") or []:
                tid = int(tc.get("track_id") or tc.get("cob_id") or 0)
                bbox = tc.get("bbox_xyxy")
                if tid <= 0 or not bbox or len(bbox) != 4:
                    continue
                cx1, cy1, cx2, cy2 = _expand_and_clamp_bbox(bbox, img_w=fw, img_h=fh, pad_frac=0.12)
                seg = cfv2.segment_pil_to_mask(pil_full.crop((cx1, cy1, cx2, cy2)), min_pixels=40)
                seg_peak_vram = max(seg_peak_vram, float(seg.get("peak_vram_mb") or 0.0))
                if int(seg["total_cob_px"]) < 40:
                    continue
                assessable_frame_indices.add(f_idx)
                st = track_stats.setdefault(
                    tid,
                    {
                        "cob_id": tid,
                        "filled_px": 0,
                        "empty_px": 0,
                        "diseased_px": 0,
                        "best_area": -1,
                        "best_bbox": bbox,
                        "is_confirmed": bool(tc.get("is_confirmed", False)),
                        "best_conf": float(tc.get("confidence") or 0.0),
                    },
                )
                st["filled_px"] += int(seg["filled_px"])
                st["empty_px"] += int(seg["empty_px"])
                st["diseased_px"] += int(seg["diseased_px"])
                st["is_confirmed"] = st["is_confirmed"] or bool(tc.get("is_confirmed", False))
                st["best_conf"] = max(st["best_conf"], float(tc.get("confidence") or 0.0))
                if int(seg["total_cob_px"]) > int(st["best_area"]):
                    st["best_area"] = int(seg["total_cob_px"])
                    st["best_bbox"] = bbox

                frame_overlay_entries[f_idx].append(
                    _build_per_cob_entry(
                        cob_id=tid,
                        bbox_xyxy=bbox,
                        crop_xyxy=(cx1, cy1, cx2, cy2),
                        filled_px=seg["filled_px"],
                        empty_px=seg["empty_px"],
                        diseased_px=seg["diseased_px"],
                        mask_orig=seg["mask_orig"],
                        confidence=tc.get("confidence"),
                        is_confirmed=tc.get("is_confirmed"),
                    )
                )

        # Prefer confirmed tracks if multiple confirmed tracks exist; keep all if short clip
        confirmed_tids = [tid for tid, st in track_stats.items() if st["is_confirmed"]]
        selected_tids = confirmed_tids if confirmed_tids else sorted(track_stats.keys())

        per_cob_entries: list[dict[str, Any]] = []
        for tid in sorted(selected_tids):
            st = track_stats[tid]
            per_cob_entries.append(
                _build_per_cob_entry(
                    cob_id=tid,
                    bbox_xyxy=st["best_bbox"],
                    crop_xyxy=(0, 0, frames_rgb[0].shape[1], frames_rgb[0].shape[0]),
                    filled_px=st["filled_px"],
                    empty_px=st["empty_px"],
                    diseased_px=st["diseased_px"],
                    confidence=st["best_conf"],
                    is_confirmed=st["is_confirmed"],
                )
            )

        best_frame_idx = 0
        best_frame_score = (-1, -1)
        for f_idx, f_entries in frame_overlay_entries.items():
            sc = (len(f_entries), sum(e["total_cob_pixels"] for e in f_entries))
            if sc > best_frame_score:
                best_frame_score = sc
                best_frame_idx = f_idx

        # Macro full-frame fallback when Model 3.1 had 0 tracked cobs in video
        if not per_cob_entries:
            f_sum = e_sum = d_sum = 0
            best_macro = None
            best_m_px = -1
            for f_idx, rgb_arr in enumerate(frames_rgb):
                seg = cfv2.segment_pil_to_mask(Image.fromarray(rgb_arr))
                seg_peak_vram = max(seg_peak_vram, float(seg.get("peak_vram_mb") or 0.0))
                if seg["assessable"]:
                    assessable_frame_indices.add(f_idx)
                    f_sum += int(seg["filled_px"])
                    e_sum += int(seg["empty_px"])
                    d_sum += int(seg["diseased_px"])
                    if int(seg["total_cob_px"]) > best_m_px:
                        best_m_px = int(seg["total_cob_px"])
                        best_macro = (f_idx, seg)
            if best_macro is not None:
                best_frame_idx, bseg = best_macro
                fh, fw = frames_rgb[best_frame_idx].shape[:2]
                macro_entry = _build_per_cob_entry(
                    cob_id=1,
                    bbox_xyxy=[0.0, 0.0, float(fw), float(fh)],
                    crop_xyxy=(0, 0, fw, fh),
                    filled_px=f_sum,
                    empty_px=e_sum,
                    diseased_px=d_sum,
                    mask_orig=bseg["mask_orig"],
                )
                per_cob_entries.append(macro_entry)
                frame_overlay_entries[best_frame_idx] = [macro_entry]

        filled_sum = sum(int(e["filled_pixels"]) for e in per_cob_entries)
        empty_sum = sum(int(e["empty_pixels"]) for e in per_cob_entries)
        diseased_sum = sum(int(e["diseased_pixels"]) for e in per_cob_entries)
        total_cob_px = filled_sum + empty_sum + diseased_sum
        assessable = bool(per_cob_entries) and total_cob_px > 0

        if not assessable and not explicit_fill_requested:
            return None

        if assessable:
            filled_pct = round(100.0 * filled_sum / float(total_cob_px), 2)
            empty_pct = round(100.0 * empty_sum / float(total_cob_px), 2)
            diseased_pct = round(max(0.0, 100.0 - filled_pct - empty_pct), 2)
        else:
            filled_pct = empty_pct = diseased_pct = None

        clean_per_cob = _strip_internal_cob_keys(per_cob_entries)
        track_final_map = {e["cob_id"]: e for e in clean_per_cob}
        for oe in frame_overlay_entries.get(best_frame_idx, []):
            fin = track_final_map.get(oe["cob_id"])
            if fin:
                oe["filled_pct"] = fin["filled_pct"]
                oe["empty_pct"] = fin["empty_pct"]
                oe["diseased_pct"] = fin["diseased_pct"]
                oe["action_tag"] = fin["action_tag"]
                oe["badge_tone"] = fin["badge_tone"]
                oe["remove_plant"] = fin["remove_plant"]

        bundle = advise_per_cob_and_field(
            clean_per_cob,
            {
                "filled_pct": float(filled_pct or 0.0),
                "empty_pct": float(empty_pct or 0.0),
                "diseased_pct": float(diseased_pct or 0.0),
                "assessable": assessable,
            },
            query=query,
        )

        best_rgb = frames_rgb[best_frame_idx]
        ann_rgb = (
            render_per_cob_combined_overlay(best_rgb, frame_overlay_entries.get(best_frame_idx, []))
            if assessable
            else best_rgb
        )
        ann_url = _encode_rgb_data_url(ann_rgb, max_dim=860, quality=88)
        orig_url = _encode_rgb_data_url(best_rgb, max_dim=720, quality=85)

        return {
            "status": "success" if assessable else "insufficient_cob_evidence",
            "model_version": "model3_cob_fill_v2",
            "checkpoint": str(MODEL3_COB_FILL_V2_CHECKPOINT.name),
            "is_video": True,
            "frames_processed": len(frames_rgb),
            "assessable_frames": len(assessable_frame_indices),
            "assessable": assessable,
            "cob_count": len(clean_per_cob),
            "filled_pct": filled_pct,
            "empty_pct": empty_pct,
            "diseased_pct": diseased_pct,
            "pixel_counts": {
                "filled_pixels": filled_sum,
                "empty_pixels": empty_sum,
                "diseased_pixels": diseased_sum,
                "total_cob_pixels": total_cob_px,
            },
            "per_cob_results": clean_per_cob,
            "flagged_cobs_for_removal": bundle["flagged_cobs_for_removal"],
            "collective_summary": bundle["collective_summary"],
            "advisory": bundle["advisory"],
            "peak_inference_vram_mb": round(max(det_peak_vram, seg_peak_vram), 2),
            "annotated_preview_url": ann_url,
            "original_preview_url": orig_url,
        }
    except Exception as exc:
        logger.error(f"Model 3 Cob-Fill v2 video inference failed: {exc}", exc_info=True)
        return {
            "status": "error",
            "assessable": False,
            "is_video": True,
            "message": f"Cob-Fill v2 video inference failed: {str(exc)}",
        }
    finally:
        if m31 is not None:
            del m31
        if cfv2 is not None:
            del cfv2
        if model_manager.is_sequential_swapping_enabled:
            model_manager.unload_model3_1()
            model_manager.unload_model3_cob_fill()
        else:
            release_memory()
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Query Routing & Multimodal Dispatch Service
# ---------------------------------------------------------------------------

def process_query_routing(
    query: str,
    has_image: bool = False,
    has_video: bool = False,
    session_context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Route a natural language query using the deterministic query router."""
    if not query or not query.strip():
        return {
            "intent": "unknown",
            "needs_model1": False,
            "needs_model2": False,
            "needs_model3": False,
            "needs_model3_1": False,
            "needs_cob_fill_advisor": False,
            "needs_phenotyping": False,
            "needs_rag": False,
        }
    q_clean = query.strip()
    if has_image or has_video or session_context is not None:
        from router.query_router import LEGACY_INTENT_MAP
        from router.taxonomy import Intent

        res = route_multimodal_query(
            text=q_clean,
            image_path="uploaded.jpg" if has_image else None,
            video_path="uploaded.mp4" if has_video else None,
            session_context=session_context,
        )
        legacy_intent = LEGACY_INTENT_MAP.get(Intent(res.intent), "unknown")
        return {
            "intent": legacy_intent,
            "official_intent": res.intent,
            "intent_confidence": res.intent_confidence,
            "response_mode": res.response_mode,
            "visible_cards": res.visible_cards,
            "needs_model1": res.needs_model1,
            "needs_model2": res.needs_model2,
            "needs_model3": res.needs_model3,
            "needs_model3_1": res.needs_model3_1,
            "needs_cob_fill_advisor": res.needs_cob_fill_advisor,
            "needs_rag": res.needs_rag,
            "needs_fruit_counting": res.needs_fruit_counting,
            "needs_kernel_fill": res.needs_kernel_fill,
            "needs_phenotyping": res.needs_phenotyping,
            "entities": res.entities.to_dict(),
            "normalized_text": res.normalized_text,
            "needs_clarification": res.needs_clarification,
            "clarification_reason": res.clarification_reason,
            "suggested_clarification": res.suggested_clarification,
            "context": res.context,
        }
    return route_query(q_clean)
