"""FastAPI Main Application for Alexa Farms Multimodal Plant Assistant."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
import logging
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.backend.config import (
    DEVICE_NAME,
    MODEL3_CHECKPOINT,
    MODEL3_1_CHECKPOINT,
    MODEL3_COB_FILL_V2_CHECKPOINT,
    PROJECT_ROOT,
    SUPPORTED_AUDIO_EXTS,
    SUPPORTED_IMAGE_EXTS,
    SUPPORTED_VIDEO_EXTS,
    TEMP_MEDIA_DIR,
)
from app.backend.services import (
    get_model1,
    get_model2,
    get_model3,
    get_model3_1,
    get_model3_cob_fill,
    process_audio_file,
    process_cob_fill_v2_image_inference,
    process_cob_fill_v2_video_inference,
    process_image_inference,
    process_model3_image_inference,
    process_model3_video_inference,
    process_model3_1_image_inference,
    process_model3_1_video_inference,
    process_query_routing,
    process_video_inference,
    start_server_microphone,
    stop_server_microphone,
)
from corn_phenotyping.advisory.cob_fill_advisor import format_cob_fill_summary_text
from knowledge.assistant import AgriculturalAssistant
from knowledge.cob_count_responder import build_cob_count_response_text
from knowledge.database import get_knowledge_base
from knowledge.model3_responder import build_model3_response_text
from knowledge.treatment import get_disease_treatment
from router.query_router import route_multimodal_query
from router.response_mode import detect_response_mode
from video.frame_extractor import (
    MAX_VIDEO_SIZE_BYTES,
    VideoProcessingError,
)
from corn_phenotyping.phenotyping.schemas import (
    FruitCountResult,
    FruitDetection,
    KernelFillAssessment,
    TrackingSummary,
    UnifiedMultimodalAnalysisResult,
)

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# Concurrency limiters to bound heavy CPU/GPU operations (Render 512MB RAM & 0.5 vCPU protection)
# These prevent OOM SIGKILL and keep the event loop responsive for /health and lightweight routes.
_INFERENCE_SEMAPHORE = asyncio.Semaphore(1)  # Max 1 concurrent vision inference (strictly protects 512MB RAM)
_VIDEO_SEMAPHORE = asyncio.Semaphore(1)      # Max 1 concurrent video inference pipeline
_AUDIO_SEMAPHORE = asyncio.Semaphore(1)      # Max 1 concurrent Whisper transcription


@asynccontextmanager
async def bounded_inference_slot(timeout: float = 20.0):
    """Acquire inference semaphore with bounded wait timeout to prevent memory pileup."""
    try:
        await asyncio.wait_for(_INFERENCE_SEMAPHORE.acquire(), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning(f"Inference slot wait timed out after {timeout:.1f}s. Server under heavy load.")
        raise HTTPException(
            status_code=503,
            detail="Diagnostic engine is busy processing concurrent requests. Please retry in a few moments."
        )
    try:
        yield
    finally:
        _INFERENCE_SEMAPHORE.release()


def _check_video_has_audio(vid_bytes: bytes) -> bool:
    """Helper executed in threadpool to inspect video container for audio streams without blocking event loop."""
    try:
        import av
        with av.open(io.BytesIO(vid_bytes)) as c:
            return len(c.streams.audio) > 0
    except Exception as e:
        logger.debug(f"Video audio stream check: {e}")
        return False


# Active conversational sessions registry
_SESSIONS: dict[str, AgriculturalAssistant] = {}
_DEFAULT_ASSISTANT: Optional[AgriculturalAssistant] = None


def get_session_assistant(session_id: Optional[str] = None) -> AgriculturalAssistant:
    """Retrieve or create an AgriculturalAssistant instance for a conversational session."""
    global _DEFAULT_ASSISTANT, _SESSIONS
    if not session_id or not session_id.strip():
        if _DEFAULT_ASSISTANT is None:
            _DEFAULT_ASSISTANT = AgriculturalAssistant(kb=get_knowledge_base())
        return _DEFAULT_ASSISTANT

    clean_sid = session_id.strip()
    if clean_sid not in _SESSIONS:
        if len(_SESSIONS) > 100:
            oldest = next(iter(_SESSIONS))
            _SESSIONS.pop(oldest, None)
        _SESSIONS[clean_sid] = AgriculturalAssistant(kb=get_knowledge_base())

    return _SESSIONS[clean_sid]

app = FastAPI(
    title="Alexa Farms Multimodal API",
    description="Local Multimodal Testing Interface for Speech, Video, Image, and Text Crop Diagnostics",
    version="1.0.0",
)

# Enable CORS for local Vite development frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lightweight in-memory rate limiting middleware
# Protects Render Free tier (512MB RAM, 0.5 vCPU) against CPU saturation.
# Health-checks and monitoring endpoints are EXPLICITLY EXEMPT so they never consume quota.
_RATE_LIMIT_BUCKET: dict[str, list[float]] = {}
_RATE_LIMIT_WINDOW = 60.0  # seconds
_MAX_REQUESTS_PER_WINDOW = 60  # general requests
_MAX_INFERENCE_PER_WINDOW = 30  # heavy inference requests (/predict, /inference, /chat)

@app.middleware("http")
async def rate_limiting_middleware(request: Request, call_next):
    path = request.url.path

    # 1. Explicitly exempt routes: health checks, docs, root api info
    if path in ("/health", "/api/health", "/docs", "/openapi.json", "/redoc", "/api", "/favicon.ico"):
        return await call_next(request)

    # 2. Extract client IP (handle X-Forwarded-For if behind Render proxy)
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        client_ip = forwarded_for.split(",")[0].strip()
    else:
        client_ip = request.client.host if request.client else "unknown"

    now = time.time()

    # Periodically prune stale tracking entries
    if len(_RATE_LIMIT_BUCKET) > 1000:
        cutoff = now - _RATE_LIMIT_WINDOW
        stale_keys = [k for k, timestamps in _RATE_LIMIT_BUCKET.items() if not timestamps or timestamps[-1] < cutoff]
        for k in stale_keys:
            _RATE_LIMIT_BUCKET.pop(k, None)

    # Segment heavy inference endpoints from general API endpoints
    is_heavy = any(path.startswith(prefix) for prefix in ("/api/v1/predict", "/api/inference", "/api/chat"))
    max_reqs = _MAX_INFERENCE_PER_WINDOW if is_heavy else _MAX_REQUESTS_PER_WINDOW
    key = f"{client_ip}:{'heavy' if is_heavy else 'general'}"

    timestamps = _RATE_LIMIT_BUCKET.setdefault(key, [])
    cutoff = now - _RATE_LIMIT_WINDOW
    timestamps[:] = [t for t in timestamps if t > cutoff]

    if len(timestamps) >= max_reqs:
        logger.warning(
            f"Rate limit exceeded for IP {client_ip} on path {path} ({len(timestamps)}/{max_reqs} in {_RATE_LIMIT_WINDOW}s)"
        )
        return JSONResponse(
            status_code=429,
            content={
                "detail": "Too Many Requests: Rate limit exceeded. Please wait a moment before sending another request.",
                "retry_after": 5,
            },
            headers={"Retry-After": "5"},
        )

    timestamps.append(now)
    return await call_next(request)


@app.on_event("startup")
async def on_startup():
    """Verify services and securely ensure model checkpoints on startup.
    Lazy loads heavy neural models to conserve memory unless EAGER_LOAD_MODELS=true.
    """
    from app.backend import services as srv
    from app.backend.config import EAGER_LOAD_MODELS, MODEL1_CHECKPOINT, MODEL1_CLASS_MAPPING, MODEL1_CONFIG, MODEL2_CHECKPOINT
    from app.backend.weights_manager import ensure_model_checkpoints
    from model1_test_app.inference import validate_model1_setup

    # Securely synchronize configured model checkpoints from private storage
    try:
        checkpoint_status = ensure_model_checkpoints()
        for name, info in checkpoint_status.items():
            logger.info(f"Checkpoint '{name}' status: {info.get('status')} (available={info.get('available')})")
    except Exception as exc:
        logger.warning(f"Checkpoint synchronization note: {exc}")

    # Startup validation: enforce Model 1 checkpoint availability, output dimension, and mapping alignment
    try:
        m1_info = validate_model1_setup(
            checkpoint_path=MODEL1_CHECKPOINT,
            mapping_path=MODEL1_CLASS_MAPPING,
            config_path=MODEL1_CONFIG,
        )
        logger.info(
            f"Startup validation: Model 1 verified with {m1_info['num_classes']} classes "
            f"at '{m1_info['checkpoint_path']}'."
        )
    except Exception as exc:
        logger.error(f"Startup validation: Model 1 verification failed: {exc}")
        raise exc

    # Verify Knowledge Base in-memory repository
    try:
        get_knowledge_base()
        logger.info("Agricultural Knowledge Base verified and ready.")
    except Exception as exc:
        logger.warning(f"Knowledge base initialization note: {exc}")

    if EAGER_LOAD_MODELS and not srv.model_manager.is_sequential_swapping_enabled:
        logger.info("EAGER_LOAD_MODELS=true: Pre-warming neural models on startup...")
        try:
            get_model1()
            logger.info("Model 1 initialized successfully.")
        except Exception as exc:
            logger.error(f"Model 1 eager initialization failed: {exc}")
        try:
            m2 = get_model2()
            logger.info("Model 2 V4 initialized successfully.")
        except Exception as exc:
            logger.error(f"Model 2 V4 eager initialization failed: {exc}")
    else:
        logger.info(
            "Lazy model loading active (Render Free / Low-Memory optimization). "
            "Neural models will initialize on the first image/video inference request."
        )
        if not MODEL1_CHECKPOINT.exists():
            logger.warning(f"Note: Model 1 checkpoint not detected at: {MODEL1_CHECKPOINT}")
        if not MODEL2_CHECKPOINT.exists():
            logger.warning(f"Note: Model 2 checkpoint not detected at: {MODEL2_CHECKPOINT}")


@app.get("/api")
async def api_root():
    """Return backend status and API documentation entrypoints."""
    return {
        "service": "Alexa Farms AI Backend",
        "status": "online",
        "device": DEVICE_NAME,
        "api_docs": "/docs",
        "health": "/health",
        "frontend_url": "http://localhost:5173",
        "models": {
            "model1": "Plant Identification (Model 1 - EfficientNet-B2 52 crops)",
            "model2": "Disease & Healthy Classification (Model 2 Retrained V4 - EfficientNet-B2 233 classes)",
            "model3": "Unified Corn Phenotyping (Model 3 - EfficientNet-B0 FPN + FCOS Ears/Parts/Seed/Pathology)",
            "model3_1": "Corn Cob Detection & Counting (Model 3.1 - YOLOX-S Single-Class Cob Counter + Tracker)",
            "audio": "faster-whisper",
        },
    }


@app.get("/api/media/{filename}")
async def serve_generated_media(filename: str):
    """Serve safely scoped annotated video previews generated during Model 3.1 video tracking."""
    safe_name = Path(filename).name
    if not safe_name or safe_name != filename or not (safe_name.startswith("cob_tracked_") and safe_name.endswith(".mp4")):
        raise HTTPException(status_code=400, detail="Invalid media filename.")
    target = (TEMP_MEDIA_DIR / safe_name).resolve()
    if not target.exists() or target.parent != TEMP_MEDIA_DIR.resolve():
        raise HTTPException(status_code=404, detail="Media file not found.")
    return FileResponse(path=target, media_type="video/mp4", filename=safe_name)


@app.get("/health")
@app.get("/api/health")
async def health_check():
    """Return lightweight system readiness, device specifications, and checkpoint status without model inference."""
    import app.backend.services as srv
    from app.backend.config import (
        MODEL1_CHECKPOINT,
        MODEL2_CHECKPOINT,
        MODEL3_CHECKPOINT,
        MODEL3_1_CHECKPOINT,
        MODEL3_COB_FILL_V2_CHECKPOINT,
        WHISPER_MODEL_SIZE,
    )
    return {
        "status": "healthy",
        "service": "Alexa Farms AI Backend",
        "device": DEVICE_NAME,
        "models": {
            "model1": {
                "name": f"EfficientNet-B2 {len(srv._IDX_TO_CLASS) if srv._IDX_TO_CLASS else 52}-Crop Identifier",
                "loaded": srv._MODEL1 is not None,
                "checkpoint": str(MODEL1_CHECKPOINT),
                "available": MODEL1_CHECKPOINT.exists(),
            },
            "model2": {
                "name": f"EfficientNet-B2 Retrained V4 {srv._MODEL2_V4.num_classes if srv._MODEL2_V4 else 233}-Class Disease Classifier",
                "loaded": srv._MODEL2_V4 is not None,
                "checkpoint": str(MODEL2_CHECKPOINT),
                "available": MODEL2_CHECKPOINT.exists(),
            },
            "model3": {
                "name": "Unified Corn Phenotyping Model 3 (Ears, Plant Parts, Seed Regions, Pathology)",
                "loaded": srv.model_manager.is_model3_loaded,
                "checkpoint": str(MODEL3_CHECKPOINT),
                "available": MODEL3_CHECKPOINT.exists(),
            },
            "model3_1": {
                "name": "Corn Cob Detection & Counting Model 3.1 (YOLOX-S + Multi-Frame Tracker)",
                "loaded": srv.model_manager.is_model3_1_loaded,
                "checkpoint": str(MODEL3_1_CHECKPOINT),
                "available": MODEL3_1_CHECKPOINT.exists(),
            },
            "model3_cob_fill": {
                "name": "Corn Cob Fill v2 Segmentation & Agronomic Advisor (Filled / Empty / Diseased)",
                "loaded": srv.model_manager.is_model3_cob_fill_loaded,
                "checkpoint": str(MODEL3_COB_FILL_V2_CHECKPOINT),
                "available": MODEL3_COB_FILL_V2_CHECKPOINT.exists(),
            },
            "audio": {
                "model_size": WHISPER_MODEL_SIZE,
                "available": srv.transcribe_audio is not None,
            },
            "knowledge_base": "ready",
            "router": "ready",
        },
        "supported_media": {
            "images": sorted(list(SUPPORTED_IMAGE_EXTS)),
            "videos": sorted(list(SUPPORTED_VIDEO_EXTS)),
            "audio": sorted(list(SUPPORTED_AUDIO_EXTS)),
        },
        "memory": {
            "rss_mb": round(srv.get_process_rss_mb(), 1),
            "render_limit_mb": 512.0,
            "headroom_mb": round(512.0 - srv.get_process_rss_mb(), 1),
            "sequential_swapping": srv.model_manager.is_sequential_swapping_enabled,
        },
    }


# ---------------------------------------------------------------------------
# Audio & Microphone Endpoints
# ---------------------------------------------------------------------------
# Audio & Microphone Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/audio/transcribe")
async def transcribe_audio_endpoint(file: UploadFile = File(...)):
    """Transcribe an audio file (or browser microphone blob) using faster-whisper."""
    ext = Path(file.filename or "recording.wav").suffix.lower()
    if ext and ext not in SUPPORTED_AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext}'. Supported: {sorted(list(SUPPORTED_AUDIO_EXTS))}",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        async with _AUDIO_SEMAPHORE:
            res = await run_in_threadpool(
                process_audio_file,
                file_bytes,
                original_filename=file.filename or "recording.wav",
            )
        return res
    except Exception as exc:
        logger.error(f"Transcription failure: {exc}")
        raise HTTPException(status_code=500, detail=f"Audio transcription failed: {str(exc)}")


@app.post("/api/audio/mic/start")
async def start_mic_endpoint():
    """Start host server-side microphone recording via AudioRecorder."""
    res = await run_in_threadpool(start_server_microphone)
    return res


@app.post("/api/audio/mic/stop")
async def stop_mic_endpoint():
    """Stop host server-side microphone recording and transcribe captured audio."""
    async with _AUDIO_SEMAPHORE:
        res = await run_in_threadpool(stop_server_microphone)
    return res


# ---------------------------------------------------------------------------
# Query Routing & Dialogue History Endpoints
# ---------------------------------------------------------------------------

class RouteQueryRequest(BaseModel):
    query: str


@app.post("/query/route")
@app.post("/api/query/route")
async def route_query_endpoint(payload: RouteQueryRequest):
    """Analyze query intent using the deterministic rule-based query router."""
    result = await run_in_threadpool(process_query_routing, payload.query)
    routing_meta = {
        "needs_model1": result["needs_model1"],
        "needs_model2": result["needs_model2"],
        "needs_rag": result["needs_rag"],
    }
    return {
        "query": payload.query,
        "intent": result["intent"],
        "routing_metadata": routing_meta,
        "needs_model1": result["needs_model1"],
        "needs_model2": result["needs_model2"],
        "needs_rag": result["needs_rag"],
    }


@app.get("/query/history")
@app.get("/api/query/history")
async def get_query_history_endpoint(
    limit: int = Query(20, ge=1, le=100),
    session_id: Optional[str] = None,
):
    """Retrieve recent query dialogue history for a session."""
    assistant = get_session_assistant(session_id)
    turns = assistant.conversation.state.turns if assistant and assistant.conversation else []
    selected = turns[-limit:] if turns else []
    return {
        "status": "success",
        "session_id": session_id or "default",
        "count": len(selected),
        "total_turns": len(turns),
        "history": [
            {
                "turn_id": t.turn_id,
                "user_query": t.user_query,
                "normalized_query": t.normalized_query,
                "intent": t.intent,
                "crop": t.crop,
                "disease": t.disease,
                "status": t.status,
                "system_response": t.system_response,
            }
            for t in selected
        ],
    }


@app.delete("/query/history")
@app.delete("/api/query/history")
async def clear_query_history_endpoint(session_id: Optional[str] = None):
    """Clear query dialogue history for a session."""
    assistant = get_session_assistant(session_id)
    if assistant:
        assistant.reset_session()
    return {
        "status": "success",
        "message": "Query history cleared successfully",
        "session_id": session_id or "default",
    }


# ---------------------------------------------------------------------------
# Direct Image & Video Inference Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/v1/predict")
async def predict_v1_endpoint(file: UploadFile = File(...)):
    """Dedicated clean ML prediction endpoint for Allexa Farm MERN application.

    Reuses the full multi-stage production inference pipeline:
    1. Safeguard A: Plant Image Validation Gate (blur, exposure, vegetation coverage).
    2. Model 1: EfficientNet-B2 Plant/Crop Identification.
    3. Safeguard B: Open-Set Crop Guard (prototype distance distribution verification).
    4. Model 2: EfficientNet-B2 Crop-Aware Disease Classification.
    5. Knowledge Engine: Deterministic agricultural treatment & precautions.
    """
    prediction_id = str(uuid.uuid4())

    # 1. Validate file presence & format
    filename = file.filename or ""
    ext = Path(filename).suffix.lower() if filename else ""
    if ext and ext not in SUPPORTED_IMAGE_EXTS:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "prediction_id": prediction_id,
                "error": {
                    "code": "UNSUPPORTED_IMAGE_FORMAT",
                    "message": f"Unsupported image format '{ext}'. Supported formats: {sorted(list(SUPPORTED_IMAGE_EXTS))}",
                    "details": {"filename": filename, "extension": ext},
                },
            },
        )

    file_bytes = await file.read()
    if not file_bytes:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "prediction_id": prediction_id,
                "error": {
                    "code": "INVALID_OR_MISSING_IMAGE",
                    "message": "Uploaded image file is empty or missing.",
                    "details": {"filename": filename, "file_size": 0},
                },
            },
        )

    t0 = time.perf_counter()
    try:
        async with bounded_inference_slot(timeout=20.0):
            raw_res = await run_in_threadpool(process_image_inference, file_bytes)
        t_total = (time.perf_counter() - t0) * 1000
        logger.info(f"[PERF_TIMING] /api/v1/predict id={prediction_id} total={t_total:.1f}ms")

        # 2. Check Safeguard A (Image Validation Gate)
        validation = raw_res.get("validation", {})
        if not validation.get("valid", True):
            return JSONResponse(
                status_code=422,
                content={
                    "success": False,
                    "prediction_id": prediction_id,
                    "error": {
                        "code": "INVALID_IMAGE",
                        "reason_code": validation.get("reason_code", "invalid_image"),
                        "message": validation.get("message", "Plant image validation failed."),
                        "details": {
                            "image_size": validation.get("image_size"),
                            "blur_score": validation.get("blur_score"),
                            "mean_brightness": validation.get("mean_brightness"),
                            "plant_coverage": validation.get("plant_coverage"),
                        },
                    },
                },
            )

        # 3. Check Safeguard B (Open-Set Crop Guard)
        crop_guard = raw_res.get("crop_guard", {})
        crop_status = crop_guard.get("crop_status", "")
        if crop_status == "unsupported_crop":
            return JSONResponse(
                status_code=422,
                content={
                    "success": False,
                    "prediction_id": prediction_id,
                    "error": {
                        "code": "UNSUPPORTED_CROP",
                        "message": crop_guard.get("user_message") or "This crop is not currently supported for disease diagnosis.",
                        "details": {
                            "crop_status": "unsupported_crop",
                            "reason_code": crop_guard.get("reason_code"),
                            "predicted_crop": crop_guard.get("predicted_crop"),
                            "margin": crop_guard.get("margin"),
                            "entropy": crop_guard.get("entropy"),
                        },
                    },
                },
            )
        elif crop_status in ("uncertain_crop", "ambiguous_crop") or not crop_guard.get("proceed_to_disease_detection", True):
            return JSONResponse(
                status_code=422,
                content={
                    "success": False,
                    "prediction_id": prediction_id,
                    "error": {
                        "code": "UNCERTAIN_CROP",
                        "message": crop_guard.get("user_message") or "Crop identification was inconclusive. Please upload a clearer plant photo.",
                        "details": {
                            "crop_status": crop_status,
                            "reason_code": crop_guard.get("reason_code"),
                            "predicted_crop": crop_guard.get("predicted_crop"),
                            "margin": crop_guard.get("margin"),
                            "entropy": crop_guard.get("entropy"),
                        },
                    },
                },
            )

        # 4. Check Model 2 Disease Classification status
        model2_dict = raw_res.get("model2", {})
        m2_status = model2_dict.get("status")

        if m2_status == "error":
            return JSONResponse(
                status_code=500,
                content={
                    "success": False,
                    "prediction_id": prediction_id,
                    "error": {
                        "code": "DISEASE_PREDICTION_FAILED",
                        "message": model2_dict.get("message", "Disease prediction failed during inference."),
                        "details": {"status": "error"},
                    },
                },
            )
        elif m2_status == "uncertain":
            return JSONResponse(
                status_code=422,
                content={
                    "success": False,
                    "prediction_id": prediction_id,
                    "error": {
                        "code": "UNCERTAIN_DISEASE_PREDICTION",
                        "message": model2_dict.get("message", "Disease symptoms could not be conclusively diagnosed."),
                        "crop": {
                            "name": raw_res.get("predicted_crop"),
                            "slug": raw_res.get("predicted_class"),
                            "confidence": round(float(raw_res.get("confidence", 0.0)), 4),
                        },
                        "details": {
                            "status": "uncertain",
                            "confidence": model2_dict.get("confidence"),
                        },
                    },
                },
            )

        # 5. Success response (Healthy or Diagnosed Disease)
        model1_dict = raw_res.get("model1", {})
        is_healthy = (m2_status == "healthy")
        treatment_data = model2_dict.get("treatment") or {}

        if is_healthy:
            disease_name = "Healthy"
            disease_slug = "healthy"
        else:
            disease_name = model2_dict.get("primary_disease", "Unknown Disease")
            disease_slug = model2_dict.get("primary_disease_slug", "")

        return {
            "success": True,
            "prediction_id": prediction_id,
            "crop": {
                "name": model1_dict.get("predicted_crop", ""),
                "slug": model1_dict.get("predicted_class", ""),
                "confidence": round(float(model1_dict.get("confidence", 0.0)), 4),
            },
            "disease": {
                "name": disease_name,
                "slug": disease_slug,
                "confidence": round(float(model2_dict.get("confidence", 0.0)), 4),
                "is_healthy": is_healthy,
            },
            "treatment": {
                "curable": treatment_data.get("curable_simple", "Manageable" if not is_healthy else "Not applicable"),
                "description": treatment_data.get("curable_reason", ""),
                "immediate_actions": treatment_data.get("cure_treatment", []),
                "treatment_options": treatment_data.get("treatment_options", {}),
                "prevention": treatment_data.get("prevention", []),
                "sources": treatment_data.get("sources", []),
            },
            "precautions": treatment_data.get("precautions", []),
            "model_versions": {
                "model1": "model1_corrected_v3",
                "model2": "model2_retrained_v4",
            },
        }

    except FileNotFoundError as exc:
        logger.warning(f"Prediction model checkpoint unavailable: {exc}")
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "prediction_id": prediction_id,
                "error": {
                    "code": "MODEL_CHECKPOINT_UNAVAILABLE",
                    "message": f"Inference model checkpoint is unavailable: {str(exc)}",
                    "details": None,
                },
            },
        )
    except Exception as exc:
        logger.error(f"Internal prediction failure: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "prediction_id": prediction_id,
                "error": {
                    "code": "INTERNAL_INFERENCE_FAILURE",
                    "message": f"Internal prediction failure: {str(exc)}",
                    "details": None,
                },
            },
        )


@app.post("/api/inference/image")
async def inference_image_endpoint(file: UploadFile = File(...)):
    """Run Model 1 plant/crop classification on an uploaded image."""
    ext = Path(file.filename or "image.jpg").suffix.lower()
    if ext and ext not in SUPPORTED_IMAGE_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{ext}'. Supported: {sorted(list(SUPPORTED_IMAGE_EXTS))}",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    t0 = time.perf_counter()
    try:
        async with bounded_inference_slot(timeout=20.0):
            res = await run_in_threadpool(process_image_inference, file_bytes)
        t_total = (time.perf_counter() - t0) * 1000
        logger.info(f"[PERF_TIMING] /api/inference/image total={t_total:.1f}ms")
        return res
    except FileNotFoundError as exc:
        logger.warning(f"Image inference unavailable: {exc}")
        raise HTTPException(
            status_code=503,
            detail=f"Inference model checkpoint unavailable: {str(exc)}",
        )
    except Exception as exc:
        logger.error(f"Image inference failure: {exc}")
        raise HTTPException(status_code=500, detail=f"Image inference failed: {str(exc)}")


@app.post("/api/inference/video")
async def inference_video_endpoint(
    file: UploadFile = File(...),
    target_frames: Optional[int] = Form(None),
    sample_fps: Optional[float] = Form(2.0),
):
    """Run Model 1 & Model 2 video classification across representative frames."""
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext and ext not in SUPPORTED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Supported: {sorted(list(SUPPORTED_VIDEO_EXTS))}",
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    if len(file_bytes) > MAX_VIDEO_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        max_mb = MAX_VIDEO_SIZE_BYTES / (1024 * 1024)
        raise HTTPException(
            status_code=400,
            detail=f"Video size ({size_mb:.1f} MB) exceeds maximum allowed limit of {max_mb:.0f} MB.",
        )

    t0 = time.perf_counter()
    try:
        async with _VIDEO_SEMAPHORE:
            async with _INFERENCE_SEMAPHORE:
                res = await run_in_threadpool(
                    process_video_inference,
                    file_bytes,
                    original_filename=file.filename or "video.mp4",
                    target_frames=target_frames,
                    sample_fps=sample_fps,
                )
        t_total = (time.perf_counter() - t0) * 1000
        logger.info(f"[PERF_TIMING] /api/inference/video total={t_total:.1f}ms")
        return res
    except (VideoProcessingError, ValueError) as exc:
        logger.warning(f"Video validation failed: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        logger.warning(f"Video inference unavailable: {exc}")
        raise HTTPException(
            status_code=503,
            detail=f"Inference model checkpoint unavailable: {str(exc)}",
        )
    except Exception as exc:
        logger.error(f"Video inference failure: {exc}")
        raise HTTPException(status_code=500, detail=f"Video inference failed: {str(exc)}")


# ---------------------------------------------------------------------------
# Unified Multimodal Chat Endpoint
# ---------------------------------------------------------------------------

@app.post("/api/chat")
async def unified_chat_endpoint(
    text: Optional[str] = Form(None),
    input_type: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    audio_file: Optional[UploadFile] = File(None),
    image_file: Optional[UploadFile] = File(None),
    video_file: Optional[UploadFile] = File(None),
    target_frames: Optional[int] = Form(None),
    sample_fps: Optional[float] = Form(None),
):
    """Coordinate multimodal inputs (typed text, speech, image, video).

    Executes:
    1. Validate input presence and media file extensions.
    2. Audio speech-to-text if audio is supplied or video contains speech.
    3. Combines typed and transcribed queries.
    4. Runs Model 1 and Model 2 V4 inference if image or video is attached.
    5. Routes query intent using the router.
    6. Executes AgriculturalAssistant for deterministic, grounded agronomic reasoning and knowledge retrieval.
    7. Returns structured user, assistant, vision, and knowledge response objects with debug telemetry.
    """
    req_start_t = time.perf_counter()
    message_id = str(uuid.uuid4())

    # Disambiguate generic `file` parameter based on `input_type` or extension
    if file is not None:
        filename = file.filename or ""
        ext = Path(filename).suffix.lower()

        # Handle blob without extension or fallback by input_type
        if not ext:
            if input_type == "image":
                ext = ".jpg"
                image_file = file
            elif input_type == "video":
                ext = ".mp4"
                video_file = file
            elif input_type == "audio":
                ext = ".wav"
                audio_file = file
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded file has no recognizable extension or input_type.",
                )
        else:
            if ext not in (SUPPORTED_IMAGE_EXTS | SUPPORTED_VIDEO_EXTS | SUPPORTED_AUDIO_EXTS):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file format '{ext}'. Supported: {sorted(list(SUPPORTED_IMAGE_EXTS | SUPPORTED_VIDEO_EXTS | SUPPORTED_AUDIO_EXTS))}",
                )

            if input_type == "image" or ext in SUPPORTED_IMAGE_EXTS:
                image_file = file
            elif input_type == "video" or ext in SUPPORTED_VIDEO_EXTS:
                video_file = file
            elif input_type == "audio" or ext in SUPPORTED_AUDIO_EXTS:
                audio_file = file

    has_text = bool(text and text.strip())
    has_audio = audio_file is not None
    has_image = image_file is not None
    has_video = video_file is not None

    if not (has_text or has_audio or has_image or has_video):
        raise HTTPException(
            status_code=400,
            detail="No valid input provided. Please provide text, audio, image, or video.",
        )

    # Pre-read and validate video bytes if video is supplied
    vid_bytes = None
    has_video_audio = False
    if video_file is not None:
        vid_bytes = await video_file.read()
        if not vid_bytes:
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
        if len(vid_bytes) > MAX_VIDEO_SIZE_BYTES:
            size_mb = len(vid_bytes) / (1024 * 1024)
            max_mb = MAX_VIDEO_SIZE_BYTES / (1024 * 1024)
            raise HTTPException(
                status_code=400,
                detail=f"Video size ({size_mb:.1f} MB) exceeds maximum allowed limit of {max_mb:.0f} MB.",
            )
        has_video_audio = await run_in_threadpool(_check_video_has_audio, vid_bytes)

    # Process Audio if present (either standalone audio or embedded video audio)
    t_audio_ms = 0.0
    audio_transcription = None
    detected_language = language or "en"
    if audio_file is not None:
        t_a0 = time.perf_counter()
        audio_bytes = await audio_file.read()
        if audio_bytes:
            try:
                async with _AUDIO_SEMAPHORE:
                    audio_res = await run_in_threadpool(
                        process_audio_file,
                        audio_bytes,
                        original_filename=audio_file.filename or "speech.wav",
                    )
                audio_transcription = audio_res["text"]
                detected_language = audio_res.get("language") or detected_language
            finally:
                import app.backend.services as srv
                srv.model_manager.unload_whisper()
        t_audio_ms = (time.perf_counter() - t_a0) * 1000
    elif has_video_audio and vid_bytes:
        t_a0 = time.perf_counter()
        try:
            async with _AUDIO_SEMAPHORE:
                audio_res = await run_in_threadpool(
                    process_audio_file,
                    vid_bytes,
                    original_filename=video_file.filename or "video.mp4",
                )
            if audio_res.get("text"):
                audio_transcription = audio_res["text"].strip()
                detected_language = audio_res.get("language") or detected_language
                has_audio = True
            elif audio_res.get("status") == "success":
                has_audio = True
        except Exception as exc:
            logger.warning(f"Video audio transcription failed or skipped: {exc}")
        finally:
            import app.backend.services as srv
            srv.model_manager.unload_whisper()
        t_audio_ms = (time.perf_counter() - t_a0) * 1000

    # Resolve active query text (combining typed prompt and spoken instruction)
    typed_clean = (text or "").strip()
    spoken_clean = (audio_transcription or "").strip()

    if typed_clean and spoken_clean:
        if typed_clean.lower() == spoken_clean.lower():
            user_instruction = typed_clean
        else:
            user_instruction = f"{typed_clean} (Transcribed: {spoken_clean})"
    elif typed_clean:
        user_instruction = typed_clean
    elif spoken_clean:
        if has_video and audio_file is None and not typed_clean:
            # Ambient/background sound extracted from video container; check if user spoke a real agricultural query
            ambient_mode = detect_response_mode(spoken_clean, has_media=True)
            if ambient_mode.is_unrecognized:
                user_instruction = ""
            else:
                user_instruction = spoken_clean
        else:
            user_instruction = spoken_clean
    else:
        user_instruction = ""

    # Detect Response Mode based strictly on the user's explicit instruction
    mode_result = detect_response_mode(user_instruction, has_media=has_image or has_video)
    response_mode = mode_result.mode.value
    visible_cards = dict(mode_result.visible_cards)

    final_query = user_instruction

    # Route Intent (with visual context flags so follow-up count queries resolve cleanly)
    if final_query:
        routing = await run_in_threadpool(
            process_query_routing,
            final_query,
            has_image=has_image,
            has_video=has_video,
        )
    else:
        routing = {
            "intent": "media_default_analysis" if (has_image or has_video) else "unknown",
            "response_mode": response_mode,
            "visible_cards": visible_cards,
            "needs_model1": True if (has_image or has_video) else False,
            "needs_model2": True if (has_image or has_video) else False,
            "needs_model3": False,
            "needs_model3_1": False,
            "needs_cob_fill_advisor": False,
            "needs_phenotyping": False,
            "needs_rag": True,
        }

    needs_model1 = bool(routing.get("needs_model1", False))
    needs_model2 = bool(routing.get("needs_model2", False))
    needs_model3 = bool(routing.get("needs_model3", False)) and (has_image or has_video)
    needs_model3_1 = bool(routing.get("needs_model3_1", False)) and (has_image or has_video)
    needs_cob_fill_advisor = bool(routing.get("needs_cob_fill_advisor", False)) and (has_image or has_video)
    needs_phenotyping = bool(
        routing.get("needs_phenotyping", False)
        or needs_model3
        or needs_model3_1
        or needs_cob_fill_advisor
    )
    needs_rag = bool(routing.get("needs_rag", False))
    explicit_fill_requested = bool(visible_cards.get("kernel_fill") or routing.get("needs_kernel_fill"))
    m31_target_class = (routing.get("context") or {}).get("model3_1_target_class")

    selected_models: list[str] = []
    if (has_image or has_video) and needs_model1:
        selected_models.append("Model 1 (Crop ID)")
    if (has_image or has_video) and needs_model2:
        selected_models.append("Model 2 (Disease)")
    if needs_model3:
        selected_models.append("Model 3 (Corn Phenotyping)")
    if needs_model3_1:
        if m31_target_class == "apple":
            selected_models.append("Model 3.1 (Apple Detection)")
        elif m31_target_class == "tomato":
            selected_models.append("Model 3.1 (Tomato Detection)")
        elif m31_target_class == "corn_cob":
            selected_models.append("Model 3.1 (Corn Cob Detection)")
        else:
            selected_models.append("Model 3.1 (Corn Cob, Tomato & Apple Detection)")
    if needs_cob_fill_advisor:
        selected_models.append("Model 3 Cob-Fill v2 (Fill & Advisor)")
    if needs_rag and not selected_models:
        selected_models.append("Knowledge Base")

    routing_meta = {
        "needs_model1": needs_model1,
        "needs_model2": needs_model2,
        "needs_model3": needs_model3,
        "needs_model3_1": needs_model3_1,
        "model3_1_target_class": m31_target_class,
        "needs_cob_fill_advisor": needs_cob_fill_advisor,
        "needs_phenotyping": needs_phenotyping,
        "needs_rag": needs_rag,
        "selected_models": selected_models,
    }

    # Vision Inference Execution (Sequential & VRAM-Safe across Model 1 -> Model 2 -> Model 3 -> Model 3.1 -> Cob-Fill v2)
    image_result = None
    video_result = None
    model3_result = None
    model3_1_result = None
    cob_fill_result = None
    t_image_ms = 0.0
    t_video_ms = 0.0
    t_model3_ms = 0.0
    t_model3_1_ms = 0.0
    t_cob_fill_ms = 0.0

    if image_file is not None:
        img_bytes = await image_file.read()
        if img_bytes and (
            needs_model1
            or needs_model2
            or (not needs_model3 and not needs_model3_1 and not needs_cob_fill_advisor)
        ):
            t_img0 = time.perf_counter()
            try:
                async with _INFERENCE_SEMAPHORE:
                    image_result = await run_in_threadpool(
                        process_image_inference,
                        img_bytes,
                        run_model2=needs_model2,
                    )
            except FileNotFoundError as exc:
                logger.warning(f"Image inference skipped (checkpoint missing): {exc}")
                image_result = {
                    "status": "unavailable",
                    "predicted_crop": None,
                    "confidence": 0.0,
                    "message": f"Vision model checkpoint unavailable: {str(exc)}",
                }
            except Exception as exc:
                logger.error(f"Image inference processing failure: {exc}", exc_info=True)
                image_result = {
                    "status": "error",
                    "predicted_crop": None,
                    "confidence": 0.0,
                    "message": f"Image processing failed: {str(exc)}",
                }
            t_image_ms = (time.perf_counter() - t_img0) * 1000

        if img_bytes and needs_model3 and not mode_result.is_unrecognized:
            t_m3_0 = time.perf_counter()
            try:
                async with _INFERENCE_SEMAPHORE:
                    model3_result = await run_in_threadpool(
                        process_model3_image_inference,
                        img_bytes,
                        existing_image_result=image_result,
                    )
            except Exception as exc:
                logger.error(f"Model 3 image processing failure: {exc}", exc_info=True)
                model3_result = {
                    "status": "error",
                    "message": f"Model 3 processing failed: {str(exc)}",
                    "ear_count": 0,
                    "ear_detections": [],
                }
            t_model3_ms = (time.perf_counter() - t_m3_0) * 1000

        if img_bytes and needs_model3_1 and not mode_result.is_unrecognized:
            t_m31_0 = time.perf_counter()
            try:
                async with _INFERENCE_SEMAPHORE:
                    model3_1_result = await run_in_threadpool(
                        process_model3_1_image_inference,
                        img_bytes,
                        target_class=m31_target_class,
                    )
            except Exception as exc:
                logger.error(f"Model 3.1 image processing failure: {exc}", exc_info=True)
                model3_1_result = {
                    "status": "error",
                    "message": f"Model 3.1 processing failed: {str(exc)}",
                    "cob_count": 0,
                    "cob_detections": [],
                }
            t_model3_1_ms = (time.perf_counter() - t_m31_0) * 1000

        if img_bytes and needs_cob_fill_advisor and not mode_result.is_unrecognized:
            t_cf0 = time.perf_counter()
            try:
                async with _INFERENCE_SEMAPHORE:
                    cob_fill_result = await run_in_threadpool(
                        process_cob_fill_v2_image_inference,
                        img_bytes,
                        query=final_query,
                        existing_image_result=image_result,
                        explicit_fill_requested=explicit_fill_requested,
                    )
            except Exception as exc:
                logger.error(f"Model 3 Cob-Fill v2 image processing failure: {exc}", exc_info=True)
                cob_fill_result = {
                    "status": "error",
                    "assessable": False,
                    "message": f"Cob-Fill v2 processing failed: {str(exc)}",
                }
            t_cob_fill_ms = (time.perf_counter() - t_cf0) * 1000

    if video_file is not None and vid_bytes:
        try:
            parsed_target = int(target_frames.default if hasattr(target_frames, "default") else target_frames) if target_frames is not None else None
        except Exception:
            parsed_target = None
        try:
            raw_fps = sample_fps.default if hasattr(sample_fps, "default") else sample_fps
            parsed_fps = float(raw_fps) if raw_fps is not None else 2.0
            parsed_fps_m31 = float(raw_fps) if raw_fps is not None else 4.0
        except Exception:
            parsed_fps = 2.0
            parsed_fps_m31 = 4.0

        if needs_model1 or needs_model2 or (not needs_model3 and not needs_model3_1 and not needs_cob_fill_advisor):
            t_vid0 = time.perf_counter()
            try:
                async with _VIDEO_SEMAPHORE:
                    async with _INFERENCE_SEMAPHORE:
                        video_result = await run_in_threadpool(
                            process_video_inference,
                            vid_bytes,
                            original_filename=video_file.filename or "video.mp4",
                            target_frames=parsed_target,
                            sample_fps=parsed_fps,
                            run_model2=needs_model2,
                        )
            except (VideoProcessingError, ValueError) as exc:
                logger.warning(f"Video validation constraint failed: {exc}")
                raise HTTPException(status_code=400, detail=str(exc))
            except FileNotFoundError as exc:
                logger.warning(f"Video inference skipped (checkpoint missing): {exc}")
                video_result = {
                    "status": "unavailable",
                    "predicted_crop": None,
                    "confidence": 0.0,
                    "message": f"Video model checkpoint unavailable: {str(exc)}",
                }
            except Exception as exc:
                logger.error(f"Video inference processing failure: {exc}", exc_info=True)
                video_result = {
                    "status": "error",
                    "predicted_crop": None,
                    "confidence": 0.0,
                    "message": f"Video processing failed: {str(exc)}",
                }
            t_video_ms = (time.perf_counter() - t_vid0) * 1000

        if needs_model3 and not mode_result.is_unrecognized:
            t_m3_0 = time.perf_counter()
            try:
                async with _VIDEO_SEMAPHORE:
                    async with _INFERENCE_SEMAPHORE:
                        model3_result = await run_in_threadpool(
                            process_model3_video_inference,
                            vid_bytes,
                            original_filename=video_file.filename or "video.mp4",
                            target_frames=parsed_target,
                            sample_fps=parsed_fps,
                            existing_video_result=video_result,
                        )
            except Exception as exc:
                logger.error(f"Model 3 video processing failure: {exc}", exc_info=True)
                model3_result = {
                    "status": "error",
                    "message": f"Model 3 video processing failed: {str(exc)}",
                    "unique_ear_count": 0,
                    "frame_results": [],
                }
            t_model3_ms = (time.perf_counter() - t_m3_0) * 1000

        if needs_model3_1 and not mode_result.is_unrecognized:
            t_m31_0 = time.perf_counter()
            try:
                async with _VIDEO_SEMAPHORE:
                    async with _INFERENCE_SEMAPHORE:
                        model3_1_result = await run_in_threadpool(
                            process_model3_1_video_inference,
                            vid_bytes,
                            original_filename=video_file.filename or "video.mp4",
                            target_frames=parsed_target,
                            sample_fps=parsed_fps_m31,
                            target_class=m31_target_class,
                        )
            except Exception as exc:
                logger.error(f"Model 3.1 video processing failure: {exc}", exc_info=True)
                model3_1_result = {
                    "status": "error",
                    "message": f"Model 3.1 video processing failed: {str(exc)}",
                    "unique_cob_count": 0,
                    "frame_results": [],
                }
            t_model3_1_ms = (time.perf_counter() - t_m31_0) * 1000

        if needs_cob_fill_advisor and not mode_result.is_unrecognized:
            t_cf0 = time.perf_counter()
            try:
                async with _VIDEO_SEMAPHORE:
                    async with _INFERENCE_SEMAPHORE:
                        cob_fill_result = await run_in_threadpool(
                            process_cob_fill_v2_video_inference,
                            vid_bytes,
                            original_filename=video_file.filename or "video.mp4",
                            query=final_query,
                            target_frames=parsed_target,
                            sample_fps=parsed_fps,
                            existing_video_result=video_result,
                            explicit_fill_requested=explicit_fill_requested,
                        )
            except Exception as exc:
                logger.error(f"Model 3 Cob-Fill v2 video processing failure: {exc}", exc_info=True)
                cob_fill_result = {
                    "status": "error",
                    "assessable": False,
                    "is_video": True,
                    "message": f"Cob-Fill v2 video processing failed: {str(exc)}",
                }
            t_cob_fill_ms = (time.perf_counter() - t_cf0) * 1000

    # Extract Model 1, Model 2, and Model 3 result structures
    m1_data = None
    m2_data = None
    annotated_preview = None
    original_preview = None

    if image_result:
        m1_data = image_result.get("model1", image_result)
        m2_data = image_result.get("model2")
        annotated_preview = image_result.get("annotated_preview_url")
        original_preview = image_result.get("preview_url") or annotated_preview

    if video_result:
        m2_data = video_result.get("model2")
        if not m1_data:
            m1_data = video_result.get("model1") or {
                "status": video_result.get("status", "valid"),
                "predicted_crop": video_result.get("predicted_crop"),
                "predicted_class": video_result.get("predicted_class"),
                "confidence": video_result.get("confidence", 0.0),
            }

    if model3_result:
        if model3_result.get("annotated_preview_url"):
            annotated_preview = model3_result["annotated_preview_url"]
        if not original_preview and model3_result.get("original_preview_url"):
            original_preview = model3_result["original_preview_url"]

    if model3_1_result:
        if model3_1_result.get("annotated_preview_url"):
            annotated_preview = model3_1_result["annotated_preview_url"]
        if not original_preview and model3_1_result.get("original_preview_url"):
            original_preview = model3_1_result["original_preview_url"]

    if cob_fill_result:
        if cob_fill_result.get("annotated_preview_url") and (
            not annotated_preview or not model3_1_result
        ):
            annotated_preview = cob_fill_result["annotated_preview_url"]
        if not original_preview and cob_fill_result.get("original_preview_url"):
            original_preview = cob_fill_result["original_preview_url"]

    # Standardize visual evidence for the Agricultural Knowledge Assistant
    visual_evidence = None
    vision_unavailable = False

    if image_result:
        if image_result.get("status") in ("unavailable", "error"):
            vision_unavailable = True
            visual_evidence = None
        else:
            m1 = image_result.get("model1", image_result) or {}
            m2 = image_result.get("model2", {}) or {}
            m1_status = m1.get("status", "valid")
            m2_status = m2.get("status", "uncertain")

            val_info = image_result.get("validation") or m1.get("validation") or {}
            guard_info = image_result.get("crop_guard") or m1.get("crop_guard") or {}
            is_valid_image = val_info.get("valid", True)
            is_accepted_crop = guard_info.get("proceed_to_disease_detection", True) if guard_info else (m1_status == "valid")

            if not is_valid_image or not is_accepted_crop:
                # Safeguard triggered: block visual crop/disease evidence to downstream RAG
                visual_evidence = None
            else:
                if m2_status == "healthy":
                    eff_status = "healthy"
                elif m2_status == "detected" and m2.get("has_disease"):
                    eff_status = "diseased"
                else:
                    eff_status = "uncertain"

                crop_name_vis = image_result.get("predicted_crop") or m1.get("predicted_crop")
                disease_slug_vis = m2.get("primary_disease_slug") or m2.get("primary_disease")
                has_valid_crop_evidence = bool(crop_name_vis and crop_name_vis.strip().lower() not in ("unknown", "plant", ""))
                has_valid_disease_evidence = bool(disease_slug_vis and disease_slug_vis.strip().lower() not in ("unknown", ""))

                visual_evidence = {
                    "crop": crop_name_vis if has_valid_crop_evidence else None,
                    "crop_confidence": image_result.get("confidence") or m1.get("confidence", 0.0),
                    "disease": disease_slug_vis if has_valid_disease_evidence else None,
                    "disease_name": m2.get("primary_disease"),
                    "disease_confidence": m2.get("confidence", 0.0),
                    "status": eff_status,
                    "incompatibility_flag": bool(has_valid_crop_evidence and has_valid_disease_evidence and m2_status == "uncertain" and not m2.get("has_disease")),
                }
    elif video_result:
        if video_result.get("status") in ("unavailable", "error"):
            vision_unavailable = True
            visual_evidence = None
        else:
            m2 = video_result.get("model2", {}) or {}
            vid_status = video_result.get("status", "valid")
            m2_status = m2.get("status", "uncertain")
            video_guard = video_result.get("crop_guard") or {}
            is_accepted_video = video_guard.get("proceed_to_disease_detection", True) if video_guard else (vid_status == "valid")
            has_plant_frames = video_result.get("valid_plant_frames", 0) > 0

            if not is_accepted_video or not has_plant_frames:
                visual_evidence = None
            else:
                if m2_status == "healthy":
                    eff_status = "healthy"
                elif m2_status == "detected" and m2.get("has_disease"):
                    eff_status = "diseased"
                else:
                    eff_status = "uncertain"

                crop_name_vid = video_result.get("predicted_crop")
                disease_slug_vid = m2.get("primary_disease_slug") or m2.get("primary_disease")
                has_valid_crop_vid = bool(crop_name_vid and crop_name_vid.strip().lower() not in ("unknown", "plant", ""))
                has_valid_disease_vid = bool(disease_slug_vid and disease_slug_vid.strip().lower() not in ("unknown", ""))

                visual_evidence = {
                    "crop": crop_name_vid if has_valid_crop_vid else None,
                    "crop_confidence": video_result.get("confidence", 0.0),
                    "disease": disease_slug_vid if has_valid_disease_vid else None,
                    "disease_name": m2.get("primary_disease"),
                    "disease_confidence": m2.get("confidence", 0.0),
                    "status": eff_status,
                    "incompatibility_flag": bool(has_valid_crop_vid and has_valid_disease_vid and m2_status == "uncertain" and not m2.get("has_disease")),
                }

    # Suppress irrelevant low-confidence leaf M1/M2 cards (e.g. peeled cob misclassified as Carrot) when Cob-Fill v2 succeeded
    suppressed_irrelevant_leaf_cards = False
    if cob_fill_result and cob_fill_result.get("assessable"):
        m1_crop_low = str((m1_data or image_result or video_result or {}).get("predicted_crop") or "").lower()
        try:
            m1_conf_val = float((m1_data or image_result or video_result or {}).get("confidence") or 0.0)
        except (TypeError, ValueError):
            m1_conf_val = 0.0
        m1_is_non_corn = bool(m1_crop_low and "corn" not in m1_crop_low and "maize" not in m1_crop_low)
        m2_has_confirmed_dis = bool(m2_data and m2_data.get("status") == "detected" and m2_data.get("has_disease"))
        m1_guard_rejected = bool((image_result or video_result or {}).get("crop_guard", {}).get("proceed_to_disease_detection") is False)
        incompat_flag = bool(visual_evidence and visual_evidence.get("incompatibility_flag"))
        if (m1_is_non_corn and m1_conf_val < 0.80) or m1_guard_rejected or incompat_flag or (
            m1_is_non_corn and not mode_result.requested_crop and not m2_has_confirmed_dis
        ):
            visual_evidence = None
            m1_data = None
            image_result = None
            video_result = None
            m2_data = None
            visible_cards["crop"] = False
            visible_cards["disease"] = False
            visible_cards["treatment"] = False
            visible_cards["cob_fill_analysis"] = True
            suppressed_irrelevant_leaf_cards = True

    # Execute deterministic AgriculturalAssistant reasoning and knowledge retrieval
    t_r0 = time.perf_counter()
    assistant = get_session_assistant(session_id)
    knowledge_data = None
    knowledge_sources = []

    if vision_unavailable and not user_instruction:
        media_label = "video" if has_video else "plant"
        assistant_message = (
            f"Visual {media_label} identification is currently unavailable on this deployment because "
            "the neural model checkpoint is not mounted on this server instance. However, you can describe "
            "your crop and symptoms in text, and I can identify diseases and recommend treatments using the knowledge base!"
        )
        knowledge_data = {
            "status": "checkpoint_unavailable",
            "text": assistant_message,
        }
    elif mode_result.is_unrecognized and user_instruction:
        assistant_message = mode_result.clarification_message or (
            "I couldn't relate your instruction to plant identification, disease diagnosis, or crop care. "
            "You can ask me to identify a plant, check for visible disease symptoms, or explain treatments and care guidelines."
        )
        knowledge_data = {
            "status": "unrecognized_instruction",
            "text": assistant_message,
        }
        knowledge_sources = []
    elif (
        (model3_result is not None or model3_1_result is not None or cob_fill_result is not None)
        and (
            (not needs_model1 and not needs_model2 and not needs_rag)
            or suppressed_irrelevant_leaf_cards
        )
    ):
        # Pure Model 3 / Model 3.1 / Cob-Fill v2 corn flow (image or video)
        msg_parts: list[str] = []
        if model3_1_result is not None:
            m31_text = build_cob_count_response_text(
                query=final_query,
                cob_result=model3_1_result,
                is_video=has_video,
            )
            if m31_text:
                msg_parts.append(m31_text)
        if cob_fill_result is not None:
            cf_text = format_cob_fill_summary_text(cob_fill_result, query=final_query)
            if cf_text:
                msg_parts.append(cf_text)
        if model3_result is not None:
            m3_text = build_model3_response_text(
                query=final_query,
                model3=model3_result,
                is_video=has_video,
            )
            if m3_text:
                msg_parts.append(m3_text)
        assistant_message = "\n\n".join(msg_parts) if msg_parts else "Corn analysis completed."
        knowledge_data = {
            "status": (cob_fill_result or model3_1_result or model3_result or {}).get("status", "success"),
            "text": assistant_message,
            "model3": model3_result,
            "model3_1": model3_1_result,
            "cob_fill_analysis": cob_fill_result,
        }
    elif (
        image_result
        and image_result.get("validation", {}).get("valid") is False
        and model3_1_result is None
        and cob_fill_result is None
    ):
        val_msg = image_result.get("validation", {}).get("message") or image_result.get("message")
        assistant_message = val_msg
        knowledge_data = {
            "status": "validation_rejected",
            "reason_code": image_result.get("validation", {}).get("reason_code"),
            "text": assistant_message,
        }
    elif (
        image_result
        and image_result.get("crop_guard", {}).get("proceed_to_disease_detection") is False
        and model3_result is None
        and model3_1_result is None
        and not (cob_fill_result and cob_fill_result.get("assessable"))
    ):
        guard_msg = image_result.get("crop_guard", {}).get("user_message") or image_result.get("message")
        assistant_message = guard_msg
        knowledge_data = {
            "status": image_result.get("crop_guard", {}).get("crop_status"),
            "reason_code": image_result.get("crop_guard", {}).get("reason_code"),
            "text": assistant_message,
        }
    elif (
        video_result
        and model3_result is None
        and model3_1_result is None
        and not (cob_fill_result and cob_fill_result.get("assessable"))
        and (
            ((video_result.get("crop_guard") or {}).get("proceed_to_disease_detection") is False)
            or video_result.get("valid_plant_frames", 0) == 0
            or video_result.get("status") in ("rejected", "error")
        )
    ):
        video_guard = video_result.get("crop_guard") or {}
        video_msg = (
            video_guard.get("user_message")
            or video_result.get("model2", {}).get("message")
            or video_result.get("status_note")
            or video_result.get("message")
            or "No usable plant frames found in video."
        )
        assistant_message = video_msg
        knowledge_data = {
            "status": video_guard.get("crop_status") or video_result.get("crop_status", "video_rejected"),
            "reason_code": video_guard.get("reason_code") or video_result.get("reason_code", "non_plant_image"),
            "text": assistant_message,
        }
    else:
        try:
            kb_parts: list[str] = []
            kb_resp = None
            if visual_evidence is not None or not model3_result:
                kb_resp = await run_in_threadpool(
                    assistant.answer_query,
                    query=final_query,
                    visual_result=visual_evidence,
                )
                if kb_resp.text:
                    kb_parts.append(kb_resp.text)
                knowledge_data = kb_resp.to_dict()
                knowledge_sources = kb_resp.sources
            elif image_result and image_result.get("crop_guard", {}).get("proceed_to_disease_detection") is False:
                guard_msg = image_result.get("crop_guard", {}).get("user_message") or image_result.get("message")
                if guard_msg and not model3_1_result and not (cob_fill_result and cob_fill_result.get("assessable")):
                    kb_parts.append(guard_msg)
                knowledge_data = {"status": "partial_crop_guard", "text": guard_msg or ""}

            if model3_1_result is not None:
                m31_text = build_cob_count_response_text(
                    query=final_query,
                    cob_result=model3_1_result,
                    is_video=has_video,
                )
                if m31_text:
                    kb_parts.append(m31_text)

            if cob_fill_result is not None:
                cf_text = format_cob_fill_summary_text(cob_fill_result, query=final_query)
                if cf_text:
                    kb_parts.append(cf_text)

            if model3_result is not None:
                m3_text = build_model3_response_text(
                    query=final_query,
                    model3=model3_result,
                    is_video=has_video,
                )
                if m3_text:
                    kb_parts.append(m3_text)

            assistant_message = "\n\n".join(kb_parts) if kb_parts else "Analysis completed."
            if knowledge_data and isinstance(knowledge_data, dict):
                knowledge_data["text"] = assistant_message
        except Exception as exc:
            logger.error(f"AgriculturalAssistant reasoning error: {exc}", exc_info=True)
            assistant_message = (
                "I encountered an issue processing the agricultural knowledge for your request. "
                "Please try rephrasing your question or check the image clarity."
            )
            knowledge_data = {
                "status": "error",
                "error": str(exc),
                "text": assistant_message,
            }

    t_reason_ms = (time.perf_counter() - t_r0) * 1000
    t_total_ms = (time.perf_counter() - req_start_t) * 1000

    perf_timing = {
        "audio_ms": round(t_audio_ms, 2),
        "image_ms": round(t_image_ms, 2),
        "video_ms": round(t_video_ms, 2),
        "model3_ms": round(t_model3_ms, 2),
        "model3_1_ms": round(t_model3_1_ms, 2),
        "cob_fill_ms": round(t_cob_fill_ms, 2),
        "reasoning_ms": round(t_reason_ms, 2),
        "total_ms": round(t_total_ms, 2),
    }
    logger.info(
        f"[PERF_TIMING] /api/chat total={t_total_ms:.1f}ms "
        f"(audio={t_audio_ms:.1f}ms, image={t_image_ms:.1f}ms, video={t_video_ms:.1f}ms, reasoning={t_reason_ms:.1f}ms)"
    )

    inputs_dict = {
        "text": has_text,
        "audio": has_audio,
        "image": has_image,
        "video": has_video,
    }

    # Resolve structured disease treatment guidance strictly according to visible_cards/response_mode
    treatment_payload = None
    if visible_cards.get("treatment", True):
        if m2_data and m2_data.get("treatment"):
            treatment_payload = m2_data["treatment"]
        elif visual_evidence and visual_evidence.get("status") in ("diseased", "healthy", "uncertain"):
            treatment_payload = get_disease_treatment(
                crop=visual_evidence.get("crop"),
                disease=visual_evidence.get("disease"),
                status=visual_evidence.get("status"),
            )
        elif knowledge_data and isinstance(knowledge_data, dict) and knowledge_data.get("treatment"):
            treatment_payload = knowledge_data["treatment"]
        elif (
            knowledge_data
            and isinstance(knowledge_data, dict)
            and knowledge_data.get("structured_data")
            and knowledge_data["structured_data"].get("treatment")
        ):
            treatment_payload = knowledge_data["structured_data"]["treatment"]

    if knowledge_data and isinstance(knowledge_data, dict) and treatment_payload:
        if "treatment" not in knowledge_data:
            knowledge_data["treatment"] = treatment_payload

    # Structured API Response
    return {
        "id": message_id,
        "session_id": session_id,
        "message": assistant_message,
        "query": final_query,
        "original_query": text or final_query,
        "original_transcription": audio_transcription,
        "language": detected_language,
        "inputs": inputs_dict,
        "router": {
            "intent": routing.get("intent", "unknown"),
            "intent_type": routing.get("intent_type", routing.get("intent", "unknown")),
            "response_mode": response_mode,
            "visible_cards": visible_cards,
            "routing_metadata": routing_meta,
            "selected_models": selected_models,
        },
        "model1": m1_data or image_result,
        "video_inference": video_result,
        "model2": m2_data or {
            "status": "not_applicable",
            "message": "No visual media provided for disease detection." if not (has_image or has_video) else "Disease detection not requested for this instruction.",
        },
        "model3": model3_result,
        "model3_1": model3_1_result,
        "cob_fill_analysis": cob_fill_result,
        "treatment": treatment_payload,
        "knowledge": knowledge_data,
        "knowledge_sources": knowledge_sources,
        "annotated_preview_url": annotated_preview,
        "original_image_url": original_preview,
        "unified_state": {
            "input_types": inputs_dict,
            "language": detected_language,
            "original_text": text or audio_transcription or final_query,
            "normalized_text": final_query,
            "intent": routing.get("intent", "unknown"),
            "response_mode": response_mode,
            "visible_cards": visible_cards,
            "routing_metadata": routing_meta,
            "selected_models": selected_models,
        },
        "debug": {
            "input_types": inputs_dict,
            "language": detected_language,
            "intent": routing.get("intent", "unknown"),
            "response_mode": response_mode,
            "visible_cards": visible_cards,
            "needs_model1": routing_meta["needs_model1"],
            "needs_model2": routing_meta["needs_model2"],
            "needs_model3": routing_meta["needs_model3"],
            "needs_model3_1": routing_meta["needs_model3_1"],
            "needs_cob_fill_advisor": routing_meta["needs_cob_fill_advisor"],
            "needs_phenotyping": routing_meta["needs_phenotyping"],
            "needs_rag": routing_meta["needs_rag"],
            "selected_models": selected_models,
            "device": DEVICE_NAME,
            "perf_timing": perf_timing,
        },
    }


# ---------------------------------------------------------------------------
# Phase 1: Unified Multimodal Plant Analysis System Endpoint
# ---------------------------------------------------------------------------
@app.post("/api/analyze/unified", response_model=None)
@app.post("/api/unified/analyze", response_model=None)
async def analyze_unified_multimodal(
    file: UploadFile = File(..., description="Uploaded plant image or video file"),
    text: Optional[str] = Form(None, description="Optional text instruction describing desired analysis"),
    audio: Optional[UploadFile] = File(None, description="Optional audio recording with spoken instructions"),
    session_id: Optional[str] = Form(None),
):
    """
    Unified Multimodal Plant Analysis System Entry Point (Phase 1).
    Accepts:
      - Visual Media: Image (.jpg, .png, etc.) or Video (.mp4, .mov, etc.)
      - Instruction: Typed text and/or spoken voice audio
    Returns:
      Consolidated diagnostics containing Crop ID (Model 1), Disease Classification (Model 2),
      Fruit Counting / Video Tracking, Corn Kernel-Fill, and Evidence-Grounded Recommendations.
    """
    t_start = time.perf_counter()
    latencies: dict[str, float] = {}

    # 1. Inspect visual media
    filename = file.filename or "media"
    ext = Path(filename).suffix.lower()
    if ext not in (SUPPORTED_IMAGE_EXTS | SUPPORTED_VIDEO_EXTS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported visual media format '{ext}'. Supported: {sorted(list(SUPPORTED_IMAGE_EXTS | SUPPORTED_VIDEO_EXTS))}",
        )
    is_video = ext in SUPPORTED_VIDEO_EXTS
    media_bytes = await file.read()
    if not media_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # 2. Process Audio Instruction if provided
    audio_text = None
    if audio is not None:
        t_a0 = time.perf_counter()
        audio_bytes = await audio.read()
        if audio_bytes:
            try:
                async with _AUDIO_SEMAPHORE:
                    audio_res = await run_in_threadpool(
                        process_audio_file,
                        audio_bytes,
                        original_filename=audio.filename or "instruction.wav",
                    )
                audio_text = audio_res.get("text", "").strip()
            finally:
                import app.backend.services as srv
                srv.model_manager.unload_whisper()
        latencies["audio_transcription_ms"] = round((time.perf_counter() - t_a0) * 1000, 2)

    # 3. Combine Instructions & Route Query
    t_r0 = time.perf_counter()
    combined_query_parts = []
    if text and text.strip():
        combined_query_parts.append(text.strip())
    if audio_text:
        combined_query_parts.append(audio_text)
    instruction = " ".join(combined_query_parts) if combined_query_parts else ""

    routing = await run_in_threadpool(
        route_multimodal_query,
        text=instruction or None,
        image_path=filename if not is_video else None,
        video_path=filename if is_video else None,
    )
    latencies["query_routing_ms"] = round((time.perf_counter() - t_r0) * 1000, 2)

    # Determine required capabilities
    has_instruction = bool(instruction)
    needs_m1 = routing.needs_model1 or not has_instruction
    needs_m2 = routing.needs_model2 or not has_instruction
    needs_m3 = bool(getattr(routing, "needs_model3", False))
    needs_m3_1 = bool(getattr(routing, "needs_model3_1", False))
    needs_cob_fill = bool(getattr(routing, "needs_cob_fill_advisor", False))
    needs_fruit = routing.needs_fruit_counting
    needs_kernel = routing.needs_kernel_fill
    needs_rag = routing.needs_rag

    requested_caps = {
        "crop_identification": needs_m1,
        "disease_identification": needs_m2,
        "corn_phenotyping": needs_m3,
        "corn_cob_counting": needs_m3_1,
        "cob_fill_advisor": needs_cob_fill,
        "fruit_counting": needs_fruit,
        "kernel_fill_assessment": needs_kernel,
        "treatment_advisory": needs_rag,
    }

    # 4. Execute Visual Analysis (Model 1, Model 2, Model 3, Model 3.1 & Cob-Fill v2)
    crop_res = None
    disease_res = None
    vis_data = None
    vid_data = None
    m3_data = None
    m3_1_data = None
    cob_fill_data = None
    frames_analyzed = 1
    explicit_fill_req = bool((routing.visible_cards or {}).get("kernel_fill") or needs_kernel)
    m31_target_class = (getattr(routing, "context", None) or {}).get("model3_1_target_class")

    if not is_video:
        if needs_m1 or needs_m2:
            t_v0 = time.perf_counter()
            async with _INFERENCE_SEMAPHORE:
                vis_data = await run_in_threadpool(
                    process_image_inference,
                    media_bytes,
                    run_model2=needs_m2,
                )
            latencies["vision_inference_ms"] = round((time.perf_counter() - t_v0) * 1000, 2)

            if needs_m1:
                crop_res = {
                    "status": vis_data.get("status", "success"),
                    "crop": vis_data.get("predicted_crop"),
                    "confidence": vis_data.get("confidence", 0.0),
                    "is_plant": vis_data.get("is_plant", True),
                }
            if needs_m2:
                m2_sub = vis_data.get("model2") or {}
                disease_res = {
                    "status": m2_sub.get("status", "uncertain"),
                    "disease": m2_sub.get("primary_disease_slug") or m2_sub.get("primary_disease"),
                    "confidence": m2_sub.get("confidence", 0.0),
                    "is_healthy": m2_sub.get("status") == "healthy",
                }
        if needs_m3 or needs_kernel:
            t_m3_0 = time.perf_counter()
            async with _INFERENCE_SEMAPHORE:
                m3_data = await run_in_threadpool(
                    process_model3_image_inference,
                    media_bytes,
                    existing_image_result=vis_data,
                )
            latencies["model3_phenotyping_ms"] = round((time.perf_counter() - t_m3_0) * 1000, 2)
        if needs_m3_1:
            t_m31_0 = time.perf_counter()
            async with _INFERENCE_SEMAPHORE:
                m3_1_data = await run_in_threadpool(
                    process_model3_1_image_inference,
                    media_bytes,
                    target_class=m31_target_class,
                )
            latencies["model3_1_cob_detection_ms"] = round((time.perf_counter() - t_m31_0) * 1000, 2)
        if needs_cob_fill:
            t_cf0 = time.perf_counter()
            async with _INFERENCE_SEMAPHORE:
                cob_fill_data = await run_in_threadpool(
                    process_cob_fill_v2_image_inference,
                    media_bytes,
                    query=instruction,
                    existing_image_result=vis_data,
                    explicit_fill_requested=explicit_fill_req,
                )
            latencies["model3_cob_fill_v2_ms"] = round((time.perf_counter() - t_cf0) * 1000, 2)
    else:
        # Video input
        if needs_m1 or needs_m2:
            t_v0 = time.perf_counter()
            async with _VIDEO_SEMAPHORE:
                async with _INFERENCE_SEMAPHORE:
                    vid_data = await run_in_threadpool(
                        process_video_inference,
                        media_bytes,
                        original_filename=filename,
                        target_frames=12,
                        sample_fps=2.0,
                        run_model2=needs_m2,
                    )
            latencies["vision_inference_ms"] = round((time.perf_counter() - t_v0) * 1000, 2)
            frames_analyzed = vid_data.get("frames_processed", 12)

            if needs_m1:
                crop_res = {
                    "status": vid_data.get("status", "success"),
                    "crop": vid_data.get("predicted_crop"),
                    "confidence": vid_data.get("confidence", 0.0),
                }
            if needs_m2:
                m2_sub = vid_data.get("model2") or {}
                disease_res = {
                    "status": m2_sub.get("status", "uncertain"),
                    "disease": m2_sub.get("primary_disease_slug") or m2_sub.get("primary_disease"),
                    "confidence": m2_sub.get("confidence", 0.0),
                    "is_healthy": m2_sub.get("status") == "healthy",
                }
        if needs_m3 or needs_kernel:
            t_m3_0 = time.perf_counter()
            async with _VIDEO_SEMAPHORE:
                async with _INFERENCE_SEMAPHORE:
                    m3_data = await run_in_threadpool(
                        process_model3_video_inference,
                        media_bytes,
                        original_filename=filename,
                        target_frames=12,
                        sample_fps=2.0,
                        existing_video_result=vid_data,
                    )
            latencies["model3_phenotyping_ms"] = round((time.perf_counter() - t_m3_0) * 1000, 2)
            frames_analyzed = m3_data.get("frames_processed", frames_analyzed)
        if needs_m3_1:
            t_m31_0 = time.perf_counter()
            async with _VIDEO_SEMAPHORE:
                async with _INFERENCE_SEMAPHORE:
                    m3_1_data = await run_in_threadpool(
                        process_model3_1_video_inference,
                        media_bytes,
                        original_filename=filename,
                        target_frames=48,
                        sample_fps=4.0,
                        target_class=m31_target_class,
                    )
            latencies["model3_1_cob_detection_ms"] = round((time.perf_counter() - t_m31_0) * 1000, 2)
            frames_analyzed = m3_1_data.get("frames_processed", frames_analyzed)
        if needs_cob_fill:
            t_cf0 = time.perf_counter()
            async with _VIDEO_SEMAPHORE:
                async with _INFERENCE_SEMAPHORE:
                    cob_fill_data = await run_in_threadpool(
                        process_cob_fill_v2_video_inference,
                        media_bytes,
                        original_filename=filename,
                        query=instruction,
                        target_frames=8,
                        sample_fps=2.0,
                        existing_video_result=vid_data,
                        explicit_fill_requested=explicit_fill_req,
                    )
            latencies["model3_cob_fill_v2_ms"] = round((time.perf_counter() - t_cf0) * 1000, 2)

    # 5. Phenotyping: Fruit Counting & Video Tracking
    fruit_res = None
    tracking_sum = None
    if m3_data is not None and needs_m3:
        m3_ok = m3_data.get("status") in ("success", "partial_warning", "available")
        if is_video:
            t_sum_raw = m3_data.get("tracking_summary")
            if t_sum_raw:
                tracking_sum = TrackingSummary(**t_sum_raw)
            ear_total = int(m3_data.get("unique_ear_count") or 0)
            fruit_res = FruitCountResult(
                status="success" if m3_ok else str(m3_data.get("status", "unavailable")),
                total_unique_count=ear_total,
                visible_fruits=[],
                mean_confidence=0.0,
                uncertainty_flag=not m3_ok,
                uncertainty_reason=m3_data.get("suitability_reason") or m3_data.get("suitability_warning"),
                is_video=True,
                total_frames_analyzed=frames_analyzed,
            )
        else:
            ear_dets = m3_data.get("ear_detections") or []
            vis_fruits = [
                FruitDetection(
                    track_id=d.get("track_id"),
                    bbox=d.get("bbox_norm", [0.0, 0.0, 0.0, 0.0]),
                    confidence=float(d.get("confidence", 0.0)),
                    class_name="ear",
                )
                for d in ear_dets
            ]
            mean_c = round(sum(f.confidence for f in vis_fruits) / len(vis_fruits), 4) if vis_fruits else 0.0
            fruit_res = FruitCountResult(
                status="success" if m3_ok else str(m3_data.get("status", "unavailable")),
                total_unique_count=int(m3_data.get("ear_count") or 0),
                visible_fruits=vis_fruits,
                mean_confidence=mean_c,
                uncertainty_flag=not m3_ok,
                uncertainty_reason=m3_data.get("suitability_reason") or m3_data.get("suitability_warning"),
                is_video=False,
                total_frames_analyzed=1,
            )
    elif m3_1_data is not None:
        m31_ok = m3_1_data.get("status") in ("success", "partial_warning", "available")
        if is_video:
            t_sum_raw = m3_1_data.get("tracking_summary")
            if t_sum_raw:
                tracking_sum = TrackingSummary(**t_sum_raw)
            cob_total = int(m3_1_data.get("unique_cob_count") or 0)
            fruit_res = FruitCountResult(
                status="success" if m31_ok else str(m3_1_data.get("status", "unavailable")),
                total_unique_count=cob_total,
                visible_fruits=[],
                mean_confidence=0.0,
                uncertainty_flag=not m31_ok,
                uncertainty_reason=m3_1_data.get("suitability_reason") or m3_1_data.get("suitability_warning"),
                is_video=True,
                total_frames_analyzed=frames_analyzed,
            )
        else:
            cob_dets = m3_1_data.get("cob_detections") or []
            vis_fruits = [
                FruitDetection(
                    track_id=d.get("track_id"),
                    bbox=d.get("bbox_norm", [0.0, 0.0, 0.0, 0.0]),
                    confidence=float(d.get("confidence", 0.0)),
                    class_name=str(d.get("class_name") or "corn_cob"),
                    class_id=d.get("class_id"),
                )
                for d in cob_dets
            ]
            mean_c = round(sum(f.confidence for f in vis_fruits) / len(vis_fruits), 4) if vis_fruits else 0.0
            fruit_res = FruitCountResult(
                status="success" if m31_ok else str(m3_1_data.get("status", "unavailable")),
                total_unique_count=int(m3_1_data.get("cob_count") or 0),
                visible_fruits=vis_fruits,
                mean_confidence=mean_c,
                uncertainty_flag=not m31_ok,
                uncertainty_reason=m3_1_data.get("suitability_reason") or m3_1_data.get("suitability_warning"),
                is_video=False,
                total_frames_analyzed=1,
            )
    elif needs_fruit:
        fruit_res = FruitCountResult(
            status="foundation_ready",
            total_unique_count=0,
            visible_fruits=[],
            mean_confidence=0.0,
            uncertainty_flag=True,
            uncertainty_reason="Non-corn generic fruit detector weights pending; corn ear counting & video tracking active via Model 3.",
            is_video=is_video,
            total_frames_analyzed=frames_analyzed if is_video else 1,
        )
        if is_video:
            from corn_phenotyping.phenotyping.tracking import MultiFrameTracker
            tracker = MultiFrameTracker()
            tracking_sum = tracker.get_tracking_summary()
    else:
        fruit_res = FruitCountResult(
            status="not_requested",
            total_unique_count=0,
            uncertainty_flag=False,
            is_video=is_video,
        )

    # 6. Phenotyping: Corn Kernel-Fill Assessment
    kernel_res = None
    if needs_kernel or (m3_data is not None and needs_m3):
        cob_fill = (m3_data or {}).get("visible_cob_surface_fill") or {}
        if cob_fill.get("assessable"):
            kernel_res = KernelFillAssessment(
                status=cob_fill.get("status", "approximate_visible_cob_surface"),
                kernel_fill_percentage=cob_fill.get("filled_pct"),
                severity_grade=cob_fill.get("severity_grade"),
                is_immature_ear=False,
                recommendation=cob_fill.get("recommendation"),
            )
        else:
            kernel_res = KernelFillAssessment(
                status=(m3_data or {}).get("per_ear_seed_fill_status", "per_ear_fill_not_assessable"),
                kernel_fill_percentage=None,
                severity_grade=None,
                is_immature_ear=False,
                recommendation=cob_fill.get("reason") or "Per-ear kernel-fill % is not supported without paired ear-boundary and seed-region supervision.",
            )
    else:
        kernel_res = KernelFillAssessment(status="not_requested")

    # Suppress low-confidence non-corn leaf predictions (e.g. Carrot 0.489 on peeled cob) when Cob-Fill v2 succeeded
    if cob_fill_data and cob_fill_data.get("assessable") and crop_res is not None:
        _c_name = str(crop_res.get("crop") or "").lower()
        try:
            _c_conf = float(crop_res.get("confidence") or 0.0)
        except (TypeError, ValueError):
            _c_conf = 0.0
        if _c_name and "corn" not in _c_name and "maize" not in _c_name and _c_conf < 0.80:
            crop_res = None
            disease_res = None

    # 7. Agronomic Recommendations / RAG
    recs: list[str] = []
    if needs_rag and disease_res and not disease_res.get("is_healthy"):
        detected_crop = (crop_res or {}).get("crop")
        detected_dis = disease_res.get("disease")
        if detected_crop and detected_dis:
            treatment_info = get_disease_treatment(detected_crop, detected_dis)
            if treatment_info and treatment_info.get("treatment"):
                recs.append(treatment_info["treatment"])

    if m3_1_data is not None:
        m31_msg = build_cob_count_response_text(query=instruction, cob_result=m3_1_data, is_video=is_video)
        if m31_msg:
            recs.append(m31_msg)

    if m3_data is not None:
        m3_msg = build_model3_response_text(query=instruction, model3=m3_data, is_video=is_video)
        if m3_msg:
            recs.append(m3_msg)

    if cob_fill_data is not None:
        cf_msg = format_cob_fill_summary_text(cob_fill_data, query=instruction)
        if cf_msg:
            recs.append(cf_msg)

    latencies["total_pipeline_ms"] = round((time.perf_counter() - t_start) * 1000, 2)

    unified_output = UnifiedMultimodalAnalysisResult(
        media_type="video" if is_video else "image",
        instruction_text=instruction or None,
        audio_transcription=audio_text,
        requested_capabilities=requested_caps,
        crop_identification=crop_res,
        disease_identification=disease_res,
        fruit_count=fruit_res,
        tracking_summary=tracking_sum,
        kernel_fill=kernel_res,
        recommendations=recs,
        latency_ms=latencies,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    resp_dict = unified_output.model_dump()
    if m3_data is not None:
        resp_dict["model3"] = m3_data
    if m3_1_data is not None:
        resp_dict["model3_1"] = m3_1_data
    if cob_fill_data is not None:
        resp_dict["cob_fill_analysis"] = cob_fill_data
    return JSONResponse(content=resp_dict)


# ---------------------------------------------------------------------------
# Monolith Static Frontend Serving (Docker / Single-Service Deployments)
# ---------------------------------------------------------------------------
from fastapi.staticfiles import StaticFiles

FRONTEND_DIST = PROJECT_ROOT / "app" / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/")
    async def root_fallback():
        return await api_root()
