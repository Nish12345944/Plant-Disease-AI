"""
Model 3 (Plant Phenotyping) Main Orchestration Pipeline.
Coordinates image/video preprocessing, structural segmentation, measurements,
tracking, condition evaluation, and agronomic recommendations.
Integrates with Model 1 and Model 2 through established integration points.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image
import yaml

from corn_phenotyping.phenotyping.schemas import (
    BoundingBox,
    PhenotypingAction,
    PhenotypingAnalysisResult,
    StructureMeasurement,
)
from corn_phenotyping.phenotyping.preprocessing import preprocess_frame
from corn_phenotyping.phenotyping.segmentation import StructuralSegmentationEngine
from corn_phenotyping.phenotyping.measurements import (
    calculate_structural_ratios,
    measure_structure_mask,
)
from corn_phenotyping.phenotyping.tracking import MultiFrameTracker
from corn_phenotyping.phenotyping.condition_analysis import ConditionAnalyzer
from corn_phenotyping.phenotyping.recommendations import RecommendationEngine

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "phenotyping.yaml"


class PhenotypingPipeline:
    """
    Main orchestration class for Model 3 plant phenotyping.
    Can operate in standalone mode or seamlessly integrate with Model 1 and Model 2.
    """

    def __init__(
        self,
        config_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        enable_external_models: bool = True,
    ):
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self.config = self._load_config()
        self.enable_external_models = enable_external_models

        # Initialize sub-engines
        self.segmentation_engine = StructuralSegmentationEngine(
            config_path=self.config_path, device=device
        )
        self.tracker = MultiFrameTracker(
            iou_threshold=self.config.get("tracking", {}).get("iou_threshold", 0.30),
            max_lost_frames=self.config.get("tracking", {}).get("max_lost_frames", 5),
            min_hits_to_confirm=self.config.get("tracking", {}).get("min_hits", 2),
        )
        self.condition_analyzer = ConditionAnalyzer(config=self.config)
        self.recommendation_engine = RecommendationEngine(config=self.config)

    def _load_config(self) -> Dict[str, Any]:
        """Loads configuration from YAML file."""
        if not self.config_path.exists():
            logger.warning(f"Phenotyping config at {self.config_path} not found. Using defaults.")
            return {}
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def analyze_image(
        self,
        image_input: Union[str, Path, bytes, Image.Image, np.ndarray],
        crop_id: Optional[str] = None,
        crop_confidence: Optional[float] = None,
        disease_id: Optional[str] = None,
        disease_confidence: Optional[float] = None,
        has_disease: Optional[bool] = None,
    ) -> PhenotypingAnalysisResult:
        """
        Performs full Model 3 phenotyping analysis on a single image.

        Args:
            image_input: Raw bytes, file path, PIL Image, or numpy array.
            crop_id: Optional pre-computed Model 1 crop prediction.
            crop_confidence: Optional Model 1 confidence.
            disease_id: Optional pre-computed Model 2 disease diagnosis.
            disease_confidence: Optional Model 2 confidence.
            has_disease: Optional Model 2 disease flag.

        Returns:
            PhenotypingAnalysisResult typed contract.
        """
        # 1. Image Preprocessing
        target_size = self.config.get("preprocessing", {}).get("target_size", 256)
        tensor_batch, pil_target, meta = preprocess_frame(
            image_input, target_size=target_size, keep_aspect_ratio=True
        )

        # 2. Integrate with Model 1 and Model 2 if not provided and enabled
        if self.enable_external_models and (crop_id is None or disease_id is None):
            crop_id, crop_confidence, disease_id, disease_confidence, has_disease = (
                self._try_query_external_models(image_input, crop_id, crop_confidence, disease_id, disease_confidence, has_disease)
            )

        # 3. Structural Segmentation across the six classes
        measurements: Dict[str, StructureMeasurement] = {}
        predicted_masks: Dict[str, np.ndarray] = {}
        capability_statuses = self.segmentation_engine.get_all_statuses()
        classes_cfg = self.config.get("classes", {})

        for class_name in ["leaf", "stem", "tassel", "ear", "damaged_region", "weed"]:
            status = self.segmentation_engine.get_class_status(class_name)
            if status == "ready":
                mask, conf, res_status = self.segmentation_engine.predict_structure(
                    tensor_batch, class_name=class_name
                )
                predicted_masks[class_name] = mask
                m = measure_structure_mask(
                    binary_mask=mask,
                    class_name=class_name,
                    status=res_status,
                    confidence=conf,
                    min_area_pixels=self.config.get("thresholds", {}).get("min_component_area_pixels", 50),
                )
            else:
                dummy_m = np.zeros((target_size, target_size), dtype=np.uint8)
                predicted_masks[class_name] = dummy_m
                m = measure_structure_mask(
                    binary_mask=dummy_m,
                    class_name=class_name,
                    status="not_available",
                    confidence=0.0,
                    notes=f"Structural model for '{class_name}' is not ready (missing annotations/checkpoint).",
                )
            measurements[class_name] = m

        # 4. Calculate Structural Ratios
        ratios = calculate_structural_ratios(measurements)

        # 5. Condition Analysis
        plant_cond, detected_issues, evidence, overall_conf, findings = (
            self.condition_analyzer.analyze_condition(
                measurements=measurements,
                ratios=ratios,
                crop_id=crop_id,
                crop_confidence=crop_confidence,
                disease_id=disease_id,
                disease_confidence=disease_confidence,
                has_disease=has_disease,
            )
        )

        # 6. Agronomic Recommendation
        action = self.recommendation_engine.produce_recommendation(
            plant_condition=plant_cond,
            findings=findings,
            detected_issues=detected_issues,
            has_disease=has_disease,
            disease_id=disease_id,
            disease_confidence=disease_confidence,
        )

        # 7. Construct User-Facing Summary
        summary = self._format_summary_text(plant_cond, action, detected_issues, capability_statuses)

        # 8. Assemble Result
        # Internal analytical measurements stored separately from public summary
        internal_data = {
            "measurements": {k: v.model_dump() for k, v in measurements.items()},
            "predicted_masks": predicted_masks,
            "structural_ratios": ratios,
            "preprocessing_metadata": meta,
        }

        pipeline_status = "success" if any(s == "ready" for s in capability_statuses.values()) else "partial"

        return PhenotypingAnalysisResult(
            status=pipeline_status,
            crop_id=crop_id,
            crop_confidence=crop_confidence,
            disease_id=disease_id,
            disease_confidence=disease_confidence,
            plant_condition=plant_cond,
            detected_issues=detected_issues,
            evidence=evidence,
            confidence=round(overall_conf, 3),
            recommended_action=action,
            capability_statuses=capability_statuses,
            summary_text=summary,
            internal_measurements=internal_data,
        )

    def analyze_video_frames(
        self,
        frames: List[Union[str, Path, bytes, Image.Image, np.ndarray]],
        crop_id: Optional[str] = None,
        crop_confidence: Optional[float] = None,
        disease_id: Optional[str] = None,
        disease_confidence: Optional[float] = None,
        has_disease: Optional[bool] = None,
    ) -> PhenotypingAnalysisResult:
        """
        Performs Model 3 phenotyping across multiple video frames with object identity tracking
        to prevent duplicate counting.
        """
        self.tracker.reset()
        frame_results: List[PhenotypingAnalysisResult] = []
        all_detected_boxes: List[BoundingBox] = []

        for idx, frame in enumerate(frames):
            frame_res = self.analyze_image(
                frame,
                crop_id=crop_id,
                crop_confidence=crop_confidence,
                disease_id=disease_id,
                disease_confidence=disease_confidence,
                has_disease=has_disease,
            )
            frame_results.append(frame_res)

            # Collect bounding boxes for tracking
            if frame_res.internal_measurements:
                meas_dict = frame_res.internal_measurements.get("measurements", {})
                current_frame_boxes: List[BoundingBox] = []
                for c_name, m_data in meas_dict.items():
                    for b_dict in m_data.get("bounding_boxes", []):
                        current_frame_boxes.append(BoundingBox(**b_dict))

                self.tracker.update(current_frame_boxes, frame_idx=idx)

        # Deduplicated counts across the video sequence
        unique_counts = self.tracker.get_unique_counts(confirmed_only=False)

        # Select representative result (most confident frame)
        best_result = max(frame_results, key=lambda r: r.confidence) if frame_results else self.analyze_image(frames[0])

        # Attach deduplicated counts into internal measurements
        if best_result.internal_measurements:
            best_result.internal_measurements["deduplicated_video_counts"] = unique_counts
            best_result.internal_measurements["total_video_frames_analyzed"] = len(frames)

        return best_result

    def _try_query_external_models(
        self,
        image_input: Any,
        crop_id: Optional[str],
        crop_conf: Optional[float],
        disease_id: Optional[str],
        disease_conf: Optional[float],
        has_disease: Optional[bool],
    ) -> Tuple[Optional[str], Optional[float], Optional[str], Optional[float], Optional[bool]]:
        """Safely invokes Model 1 and Model 2 via app.backend.services if available."""
        try:
            from app.backend.services import process_image_inference
            import io

            # Convert input to bytes
            if isinstance(image_input, (bytes, bytearray)):
                b = bytes(image_input)
            elif isinstance(image_input, (str, Path)):
                b = Path(image_input).read_bytes()
            elif isinstance(image_input, Image.Image):
                buf = io.BytesIO()
                image_input.save(buf, format="JPEG")
                b = buf.getvalue()
            elif isinstance(image_input, np.ndarray):
                pil_im = Image.fromarray(image_input)
                buf = io.BytesIO()
                pil_im.save(buf, format="JPEG")
                b = buf.getvalue()
            else:
                return crop_id, crop_conf, disease_id, disease_conf, has_disease

            res = process_image_inference(b)
            m1 = res.get("model1", {})
            m2 = res.get("model2", {})

            c_id = crop_id or m1.get("predicted_crop")
            c_conf = crop_conf or m1.get("confidence")
            d_id = disease_id or m2.get("primary_disease")
            d_conf = disease_conf or m2.get("confidence")
            h_dis = has_disease if has_disease is not None else m2.get("has_disease")

            return c_id, c_conf, d_id, d_conf, h_dis
        except Exception as e:
            logger.debug(f"External Model 1/2 integration skipped or unavailable: {e}")
            return crop_id, crop_conf, disease_id, disease_conf, has_disease

    def _format_summary_text(
        self,
        plant_condition: str,
        action: PhenotypingAction,
        detected_issues: List[str],
        statuses: Dict[str, str],
    ) -> str:
        """Formats clear, user-facing summary emphasizing condition and action."""
        ready_classes = [c for c, s in statuses.items() if s == "ready"]
        pending_classes = [c for c, s in statuses.items() if s != "ready"]

        lines = [
            f"Plant Condition: {plant_condition.replace('_', ' ').title()}",
            f"Recommended Action: {action.action.upper()} ({action.urgency.title()} urgency)",
            f"Rationale: {action.primary_rationale}",
        ]
        if detected_issues:
            lines.append("Detected Issues: " + "; ".join(detected_issues))

        if pending_classes:
            lines.append(f"Note: Phenotyping capabilities for [{', '.join(pending_classes)}] are not available (annotations/models pending).")

        return "\n".join(lines)

    def _get_unified_predictor(self):
        if not hasattr(self, "_unified_predictor") or self._unified_predictor is None:
            from corn_phenotyping.phenotyping.unified_inference import UnifiedCornModel3Predictor
            self._unified_predictor = UnifiedCornModel3Predictor()
        return self._unified_predictor

    def analyze_unified_image(self, image_input: Union[str, Path, bytes, Image.Image, np.ndarray]) -> Dict[str, Any]:
        """Runs integrated Model 3 corn phenotyping inference on a single image."""
        return self._get_unified_predictor().analyze_image(image_input)

    def analyze_unified_video(self, frames: List[Union[str, Path, bytes, Image.Image, np.ndarray]]) -> Dict[str, Any]:
        """Runs integrated Model 3 corn phenotyping inference with MultiFrameTracker deduplication across video frames."""
        return self._get_unified_predictor().analyze_video_frames(frames)
