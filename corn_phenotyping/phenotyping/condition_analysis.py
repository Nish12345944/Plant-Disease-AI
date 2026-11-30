"""
Condition and Structural Evidence Analysis Engine for Model 3.
Evaluates physical traits, organ emergence, and damage evidence.
Synthesizes vision evidence with Model 1 and Model 2 without hallucinating claims.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from corn_phenotyping.phenotyping.schemas import ConditionFinding, StructureMeasurement

logger = logging.getLogger(__name__)


class ConditionAnalyzer:
    """
    Evaluates plant condition and structural evidence.
    Strictly observes domain constraints:
    - Never asserts nutrient deficiencies from image evidence alone.
    - Explicitly reports 'not_available' or 'insufficient_evidence' for uncalibrated traits.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        thresholds = self.config.get("thresholds", {})
        self.damage_warning_ratio = thresholds.get("damage_ratio_warning", 0.15)
        self.damage_severe_ratio = thresholds.get("damage_ratio_severe", 0.35)

    def analyze_condition(
        self,
        measurements: Dict[str, StructureMeasurement],
        ratios: Dict[str, Optional[float]],
        crop_id: Optional[str] = None,
        crop_confidence: Optional[float] = None,
        disease_id: Optional[str] = None,
        disease_confidence: Optional[float] = None,
        has_disease: Optional[bool] = None,
    ) -> Tuple[str, List[str], List[str], float, List[ConditionFinding]]:
        """
        Synthesizes structural measurements and external model predictions.

        Returns:
            plant_condition: 'healthy', 'minor_damage', 'pathology_detected', 'monitoring_needed', or 'inconclusive'
            detected_issues: List of concise issue statements
            evidence: List of supporting evidence strings
            overall_confidence: Aggregated assessment confidence (0.0 - 1.0)
            findings: List of structured ConditionFinding items
        """
        detected_issues: List[str] = []
        evidence: List[str] = []
        findings: List[ConditionFinding] = []
        confidences: List[float] = []

        # -------------------------------------------------------------------
        # 1. Evaluate Crop Context (Model 1 integration)
        # -------------------------------------------------------------------
        if crop_id:
            c_conf = crop_confidence or 0.0
            confidences.append(c_conf)
            if crop_id.lower() in ("corn", "maize"):
                evidence.append(f"Crop identified as Corn / Maize with {c_conf * 100:.1f}% confidence.")
            else:
                detected_issues.append(f"Image depicts {crop_id.capitalize()}, not corn.")
                evidence.append(f"Target crop mismatch: Model 1 detected '{crop_id}' ({c_conf * 100:.1f}%).")

        # -------------------------------------------------------------------
        # 2. Evaluate Reproductive Stage / Organs (Tassel, Ear)
        # -------------------------------------------------------------------
        tassel_m = measurements.get("tassel")
        if tassel_m and tassel_m.status == "available":
            confidences.append(tassel_m.mean_confidence)
            if tassel_m.component_count > 0:
                evidence.append(
                    f"Tassel structure identified (canopy area ratio {tassel_m.area_ratio * 100:.2f}%). "
                    "Indicates reproductive growth stage (VT/R1 tasseling/flowering)."
                )
                findings.append(ConditionFinding(
                    category="development",
                    severity="info",
                    title="Tasseling Stage Active",
                    description="Plant has reached the tassel emergence stage.",
                    evidence=[f"Detected tassel foreground covering {tassel_m.area_ratio * 100:.2f}% of canopy."],
                    confidence=tassel_m.mean_confidence,
                ))
            else:
                evidence.append("No emergent tassel structure detected in visible canopy.")
        else:
            evidence.append("Tassel phenotyping capability: not_available (evaluating without tassel evidence).")

        # Ear status
        ear_m = measurements.get("ear")
        if ear_m and ear_m.status != "available":
            evidence.append("Ear/cob structural segmentation capability: not_available.")

        # -------------------------------------------------------------------
        # 3. Evaluate Pathology and Foliar Damage
        # -------------------------------------------------------------------
        damage_m = measurements.get("damaged_region")
        damage_ratio = ratios.get("damage_to_foliage_ratio")

        if damage_m and damage_m.status == "available":
            confidences.append(damage_m.mean_confidence)
            if damage_ratio is not None and damage_ratio >= self.damage_severe_ratio:
                detected_issues.append(f"Extensive foliar damage detected ({damage_ratio * 100:.1f}% leaf tissue).")
                evidence.append(f"Damaged tissue accounts for {damage_ratio * 100:.1f}% of measured leaf area.")
                findings.append(ConditionFinding(
                    category="foliar_damage",
                    severity="severe",
                    title="Severe Foliar Damage",
                    description="Foliar lesion coverage exceeds critical severity threshold.",
                    evidence=[f"Damage-to-foliage ratio: {damage_ratio:.2f}"],
                    confidence=damage_m.mean_confidence,
                ))
            elif damage_ratio is not None and damage_ratio >= self.damage_warning_ratio:
                detected_issues.append(f"Moderate foliar lesions detected ({damage_ratio * 100:.1f}% leaf tissue).")
                evidence.append(f"Damaged tissue accounts for {damage_ratio * 100:.1f}% of measured leaf area.")
                findings.append(ConditionFinding(
                    category="foliar_damage",
                    severity="moderate",
                    title="Moderate Foliar Lesions",
                    description="Foliar lesions present above scout threshold.",
                    evidence=[f"Damage-to-foliage ratio: {damage_ratio:.2f}"],
                    confidence=damage_m.mean_confidence,
                ))
        else:
            evidence.append("Direct structural lesion area segmentation: not_available.")

        # Cross-reference with Model 2 disease diagnosis if present
        if disease_id:
            d_conf = disease_confidence or 0.0
            confidences.append(d_conf)
            if has_disease and disease_id.lower() not in ("healthy", "healthy specimen / no disease detected"):
                detected_issues.append(f"Foliar disease diagnosed: {disease_id} ({d_conf * 100:.1f}% confidence).")
                evidence.append(f"Model 2 diagnosed active pathology '{disease_id}'.")
                findings.append(ConditionFinding(
                    category="foliar_damage",
                    severity="moderate" if d_conf < 0.85 else "severe",
                    title=f"Pathology: {disease_id}",
                    description=f"Active infection consistent with {disease_id}.",
                    evidence=[f"Model 2 confidence: {d_conf * 100:.1f}%"],
                    confidence=d_conf,
                ))
            elif not has_disease:
                evidence.append(f"Model 2 confirmed healthy foliar status ({d_conf * 100:.1f}% confidence).")

        # -------------------------------------------------------------------
        # 4. Weed Pressure
        # -------------------------------------------------------------------
        weed_m = measurements.get("weed")
        if weed_m and weed_m.status == "available" and weed_m.component_count > 0:
            detected_issues.append(f"Weed pressure observed in frame ({weed_m.component_count} weed instances).")
            evidence.append(f"Weed coverage accounts for {weed_m.area_ratio * 100:.2f}% of total frame area.")
            findings.append(ConditionFinding(
                category="weed_competition",
                severity="mild",
                title="Weed Competition Detected",
                description="Weed vegetation detected near crop rows.",
                evidence=[f"Weed instances: {weed_m.component_count}"],
                confidence=weed_m.mean_confidence,
            ))
        else:
            evidence.append("Weed detection capability: not_available.")

        # -------------------------------------------------------------------
        # 5. Determine Overall Plant Condition
        # -------------------------------------------------------------------
        if any(f.severity == "severe" for f in findings):
            plant_condition = "pathology_detected"
        elif any(f.severity == "moderate" for f in findings):
            plant_condition = "pathology_detected"
        elif any(f.severity == "mild" for f in findings):
            plant_condition = "minor_damage"
        elif has_disease is False and not detected_issues:
            plant_condition = "healthy"
        elif not detected_issues and len(confidences) > 0:
            plant_condition = "healthy"
        else:
            plant_condition = "monitoring_needed"

        # Explicit safeguard: Disallow nutrient deficiency claims from image alone
        evidence.append("Note: Nutrient deficiency cannot be definitively confirmed without soil/tissue tests.")

        overall_conf = float(sum(confidences) / len(confidences)) if confidences else 0.50

        return plant_condition, detected_issues, evidence, overall_conf, findings
