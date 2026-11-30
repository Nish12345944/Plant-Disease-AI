"""
Typed input and output data structures for Model 3 (Plant Phenotyping).
Strictly separates structural traits from disease labels.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Spatial bounding box with associated confidence and class."""
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    confidence: float = 1.0
    class_name: str
    class_id: Optional[int] = None
    track_id: Optional[int] = None

    @property
    def area(self) -> float:
        return max(0.0, self.xmax - self.xmin) * max(0.0, self.ymax - self.ymin)

    @property
    def aspect_ratio(self) -> float:
        h = max(1e-5, self.ymax - self.ymin)
        return (self.xmax - self.xmin) / h


class StructureMeasurement(BaseModel):
    """Quantitative measurement for a specific plant organ or structure."""
    class_name: str
    status: str = Field(
        default="available",
        description="One of: 'available', 'not_available', 'insufficient_evidence'"
    )
    mask_area_pixels: int = 0
    total_image_pixels: int = 0
    area_ratio: float = 0.0
    component_count: int = 0
    bounding_boxes: List[BoundingBox] = Field(default_factory=list)
    mean_confidence: float = 0.0
    notes: Optional[str] = None


class TrackedEntity(BaseModel):
    """Maintained object identity across consecutive video frames."""
    track_id: int
    class_name: str
    class_id: Optional[int] = None
    bbox: List[float] = Field(description="[xmin, ymin, xmax, ymax]")
    confidence: float
    first_frame_idx: int
    last_frame_idx: int
    hits: int = 1
    lost_frames: int = 0
    is_confirmed: bool = False


class ConditionFinding(BaseModel):
    """Categorized analytical finding regarding plant structural condition."""
    category: str = Field(description="'development', 'foliar_damage', 'weed_competition', 'structure'")
    severity: str = Field(description="'info', 'mild', 'moderate', 'severe'")
    title: str
    description: str
    evidence: List[str] = Field(default_factory=list)
    confidence: float = 0.0


class PhenotypingAction(BaseModel):
    """Evidence-based agronomic recommendation produced by Model 3."""
    action: str = Field(
        description="Allowed actions: 'retain', 'treat', 'monitor', 'further_inspection_required', 'not_available'"
    )
    urgency: str = Field(
        description="One of: 'routine', 'caution', 'immediate', 'deferred'"
    )
    primary_rationale: str
    supporting_evidence: List[str] = Field(default_factory=list)
    contraindicated_actions: List[str] = Field(default_factory=list)


class PhenotypingAnalysisResult(BaseModel):
    """
    Public output contract for Model 3.
    Emphasizes plant condition, detected issues, evidence, and next action.
    Raw counts are held in internal_measurements and not exposed by default.
    """
    status: str = Field(
        description="'success', 'partial', 'not_available', 'insufficient_evidence'"
    )
    crop_id: Optional[str] = None
    crop_confidence: Optional[float] = None
    disease_id: Optional[str] = None
    disease_confidence: Optional[float] = None
    plant_condition: str = Field(
        description="'healthy', 'minor_damage', 'pathology_detected', 'monitoring_needed', 'inconclusive'"
    )
    detected_issues: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    recommended_action: PhenotypingAction
    capability_statuses: Dict[str, str] = Field(
        default_factory=dict,
        description="Readiness status for each of the six structural classes"
    )
    summary_text: str
    internal_measurements: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Internal analytical traits for decision engine; hidden from default user presentation"
    )


# ---------------------------------------------------------------------------
# Unified Multimodal & Video Phenotyping Contracts (Phase 1)
# ---------------------------------------------------------------------------

class FruitDetection(BaseModel):
    """Localized visible fruit detection with spatial bounding box and track identity."""
    bbox: List[float] = Field(description="[xmin, ymin, xmax, ymax]")
    confidence: float = 1.0
    class_name: str = "fruit"
    class_id: Optional[int] = None
    track_id: Optional[int] = None
    is_blurred: bool = False


class FruitCountResult(BaseModel):
    """
    Structured result for image- and video-based fruit counting.
    Emphasizes visible fruit tally with uncertainty and deduplication telemetry.
    """
    status: str = Field(
        default="success",
        description="'success', 'insufficient_evidence', 'not_requested', 'foundation_ready'"
    )
    total_unique_count: int = 0
    visible_fruits: List[FruitDetection] = Field(default_factory=list)
    mean_confidence: float = 0.0
    uncertainty_flag: bool = False
    uncertainty_reason: Optional[str] = None
    is_video: bool = False
    total_frames_analyzed: int = 1


class TrackingSummary(BaseModel):
    """Multi-frame video tracking diagnostics and deduplication evidence."""
    total_tracks_confirmed: int = 0
    total_frames_processed: int = 0
    id_switches: int = 0
    re_identified_after_occlusion: int = 0
    active_tracks: List[TrackedEntity] = Field(default_factory=list)
    historical_track_ids: List[int] = Field(default_factory=list)


class KernelFillAssessment(BaseModel):
    """Maize cob kernel development and fill percentage evaluation."""
    status: str = Field(
        default="not_requested",
        description="'success', 'insufficient_evidence', 'not_requested', 'foundation_ready'"
    )
    kernel_fill_percentage: Optional[float] = None
    filled_region_area: Optional[float] = None
    void_region_area: Optional[float] = None
    severity_grade: Optional[str] = Field(
        default=None,
        description="'excellent', 'minor_tip_void', 'moderate_incomplete_fill', 'severe_pollination_failure'"
    )
    is_immature_ear: bool = False
    recommendation: Optional[str] = None


class UnifiedMultimodalAnalysisResult(BaseModel):
    """
    Unified public response contract across Image, Video, Audio, and Text inputs.
    Combines Model 1 (Crop), Model 2 (Disease), Fruit Counting, and Kernel-Fill.
    """
    media_type: str = Field(default="image", description="'image' or 'video'")
    instruction_text: Optional[str] = None
    audio_transcription: Optional[str] = None
    requested_capabilities: Dict[str, bool] = Field(default_factory=dict)
    crop_identification: Optional[Dict[str, Any]] = None
    disease_identification: Optional[Dict[str, Any]] = None
    fruit_count: Optional[FruitCountResult] = None
    tracking_summary: Optional[TrackingSummary] = None
    kernel_fill: Optional[KernelFillAssessment] = None
    recommendations: List[str] = Field(default_factory=list)
    latency_ms: Dict[str, float] = Field(default_factory=dict)
    timestamp: Optional[str] = None
