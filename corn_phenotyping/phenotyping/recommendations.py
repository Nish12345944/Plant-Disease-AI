"""
Agronomic Recommendation Engine for Model 3.
Generates cautious, evidence-based recommendations.
Strictly disallows plant removal recommendations based solely on image evidence.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from corn_phenotyping.phenotyping.schemas import ConditionFinding, PhenotypingAction

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """
    Produces cautious agronomic next actions from synthesized condition evidence.
    Rules:
    - Never recommends plant removal on image evidence alone.
    - Recommends 'treat' only when actionable disease is confirmed with sufficient confidence.
    - Recommends 'monitor' or 'retain' for healthy or borderline conditions.
    - Explicitly details contraindicated actions.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

    def produce_recommendation(
        self,
        plant_condition: str,
        findings: List[ConditionFinding],
        detected_issues: List[str],
        has_disease: Optional[bool] = None,
        disease_id: Optional[str] = None,
        disease_confidence: Optional[float] = None,
    ) -> PhenotypingAction:
        """
        Derives actionable next step with explicit supporting rationale.

        Returns:
            PhenotypingAction data structure.
        """
        # Case 1: Healthy Plant Condition
        if plant_condition == "healthy":
            return PhenotypingAction(
                action="retain",
                urgency="routine",
                primary_rationale="Foliar canopy and structural indicators indicate healthy development.",
                supporting_evidence=[
                    "No active foliar pathogens detected above diagnostic threshold.",
                    "Normal canopy structure observed.",
                ],
                contraindicated_actions=[
                    "Do not apply synthetic fungicide or curative chemical sprays to healthy foliage.",
                    "Avoid premature leaf stripping or mechanical disturbance.",
                ],
            )

        # Case 2: Confirmed Foliar Disease (Pathology Detected)
        if plant_condition == "pathology_detected":
            d_name = disease_id or "Foliar Blight / Leaf Infection"
            conf_str = f"{disease_confidence * 100:.1f}%" if disease_confidence else "diagnostic"

            rationale = (
                f"Pathological infection ({d_name}) identified with {conf_str} confidence. "
                "Targeted disease management protocol recommended."
            )
            supporting_ev = [
                f"Visual symptoms consistent with {d_name}.",
                "Pathology confirmed by Model 2 classifier.",
            ]
            for issue in detected_issues:
                supporting_ev.append(issue)

            return PhenotypingAction(
                action="treat",
                urgency="immediate" if (disease_confidence and disease_confidence > 0.85) else "caution",
                primary_rationale=rationale,
                supporting_evidence=supporting_ev,
                contraindicated_actions=[
                    "Do NOT uproot or discard standing plants based on surface leaf lesions alone.",
                    "Avoid broad-spectrum pesticide spraying without verifying pathogen registration.",
                    "Do not spray in midday heat or windy conditions.",
                ],
            )

        # Case 3: Minor Foliar Damage or Weed Pressure
        if plant_condition == "minor_damage":
            return PhenotypingAction(
                action="monitor",
                urgency="caution",
                primary_rationale=(
                    "Minor foliar damage or localized stress observed. "
                    "Current symptom density does not warrant aggressive chemical intervention."
                ),
                supporting_evidence=[
                    "Foliar damage remains within sub-economic threshold.",
                    "Conduct regular weekly scouting on middle canopy leaves to track progression.",
                ],
                contraindicated_actions=[
                    "Do not apply emergency chemical treatments for sub-threshold symptoms.",
                    "Do not prune green leaf tissue which contributes to photosynthetic grain filling.",
                ],
            )

        # Case 4: Ambiguous, Weed Competition, or Inconclusive
        if plant_condition == "monitoring_needed":
            return PhenotypingAction(
                action="monitor",
                urgency="routine",
                primary_rationale=(
                    "Visual evidence indicates early development or minor canopy anomalies requiring observation."
                ),
                supporting_evidence=detected_issues or ["Visual markers within acceptable field variance."],
                contraindicated_actions=[
                    "Do not conclude nutrient deficiency without corroborating soil/leaf tissue analysis.",
                    "Do not remove standing crop plants.",
                ],
            )

        # Case 5: Inconclusive / Insufficient Evidence Fallback
        return PhenotypingAction(
            action="further_inspection_required",
            urgency="routine",
            primary_rationale=(
                "Visual evidence was insufficient to establish a definitive structural diagnosis."
            ),
            supporting_evidence=[
                "Structural segmentation heads for multiple organ classes are not yet available.",
                "Capture clearer, close-up imagery under uniform lighting for re-evaluation.",
            ],
            contraindicated_actions=[
                "Do not take irreversible agronomic actions (such as plant culling or chemical spraying) on inconclusive visual data.",
            ],
        )
