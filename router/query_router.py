"""
Query Understanding & Intent Router Layer
=========================================
Processes multimodal agricultural inputs:
  USER INPUT -> TEXT NORMALIZATION -> ENTITY EXTRACTION -> INTENT CLASSIFICATION -> CONTEXT-AWARE ROUTING

Maintains 100% backward compatibility for existing pipeline/services while exposing
the rich 12-intent taxonomy, confidence calibration, and entity context.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

from router.entity_extractor import extract_entities
from router.intent_classifier import classify_intent_from_text
from router.normalizer import normalize_text
from router.response_mode import ResponseMode, detect_response_mode, resolve_model3_1_target_class
from router.taxonomy import (
    INTENT_ROUTING_MAP,
    ExtractedEntities,
    Intent,
    QueryUnderstandingResult,
)

logger = logging.getLogger(__name__)

# Backward-compatibility intent string mappings for legacy callers
LEGACY_INTENT_MAP = {
    Intent.IDENTIFY_CROP: "plant_identification",
    Intent.CHECK_HEALTH: "disease_detection",
    Intent.DIAGNOSE_PLANT: "disease_detection",
    Intent.IDENTIFY_DISEASE: "disease_detection",
    Intent.SYMPTOMS: "disease_detection",
    Intent.CAUSE: "treatment_information",
    Intent.TREATMENT: "treatment_information",
    Intent.PREVENTION: "treatment_information",
    Intent.GENERAL_PLANT_INFO: "general_plant_information",
    Intent.FOLLOW_UP: "treatment_information",
    Intent.COUNT_FRUITS: "fruit_counting",
    Intent.COUNT_CORN_COBS: "corn_cob_counting",
    Intent.ASSESS_KERNEL_FILL: "kernel_fill_assessment",
    Intent.CORN_PHENOTYPING: "corn_phenotyping",
    Intent.FULL_PLANT_ANALYSIS: "comprehensive_plant_analysis",
    Intent.AMBIGUOUS: "unknown",
    Intent.INSUFFICIENT_INFORMATION: "unknown",
}

INTENTS = tuple(i.value for i in Intent)


def classify_intent(query: str) -> str:
    """Legacy helper: classifies raw string into legacy intent name."""
    res = route_multimodal_query(text=query)
    return LEGACY_INTENT_MAP.get(Intent(res.intent), "unknown")



def generate_clarification_message(
    intent: Intent,
    entities: ExtractedEntities,
    has_visual_context: bool,
    reason: Optional[str] = None,
) -> str:
    """Generates helpful, non-hallucinatory guidance when intent is ambiguous or information is missing."""
    if intent == Intent.INSUFFICIENT_INFORMATION or not has_visual_context:
        return (
            "Please tell me what you want to know—for example, whether the plant is healthy, "
            "what disease it has, or how to treat it. You can also upload a clear leaf photo for automated diagnosis."
        )
    return (
        "I couldn't quite understand your request. You can ask me to identify the plant, "
        "check if it is healthy, diagnose leaf spots or damage, or suggest disease treatment and prevention."
    )


def route_multimodal_query(
    text: Optional[str] = None,
    visual_result: Optional[dict[str, Any]] = None,
    session_context: Optional[dict[str, Any]] = None,
    image_path: Optional[str] = None,
    video_path: Optional[str] = None,
    audio_transcript: Optional[str] = None,
) -> QueryUnderstandingResult:
    """
    Main entry point for multimodal query understanding and intent routing.
    """
    # 1. Combine typed text and audio transcript if present
    query_text = (text or "").strip()
    if not query_text and audio_transcript:
        query_text = audio_transcript.strip()

    has_visual = visual_result is not None or image_path is not None or video_path is not None

    # 2. Text Normalization
    normalized_text, language = normalize_text(query_text)

    # 3. Entity Extraction
    entities = extract_entities(normalized_text, language=language)

    # 4. Merge Visual Context into Entities if missing from text
    active_context = {}
    if visual_result:
        crop_from_vis = visual_result.get("crop")
        disease_from_vis = visual_result.get("disease")
        status_from_vis = visual_result.get("status")

        if crop_from_vis and not entities.crop:
            entities.crop = crop_from_vis.lower()
        if disease_from_vis and not entities.disease:
            entities.disease = disease_from_vis

        active_context = {
            "crop": crop_from_vis,
            "disease": disease_from_vis,
            "status": status_from_vis,
            "crop_confidence": visual_result.get("crop_confidence"),
            "disease_confidence": visual_result.get("disease_confidence"),
        }

    # Merge session context if available
    if session_context:
        for k, v in session_context.items():
            if k not in active_context and v is not None:
                active_context[k] = v

    # 5. Intent Classification & Response Mode Resolution
    # Run response_mode on normalized text when raw missed Hinglish synonyms, merging seamlessly
    mode_input = normalized_text if language == "hi-Latn" else query_text
    mode_result = detect_response_mode(mode_input, has_media=has_visual)
    if mode_result.is_unrecognized and normalized_text and normalized_text != query_text.lower().strip():
        norm_mode = detect_response_mode(normalized_text, has_media=has_visual)
        if not norm_mode.is_unrecognized:
            mode_result = norm_mode

    intent, confidence, needs_clarification, reason = classify_intent_from_text(
        normalized_text=normalized_text,
        entities=entities,
        has_visual_context=has_visual,
    )

    # If response mode detected an unrecognized non-empty instruction, flag for clarification
    if mode_result.is_unrecognized and query_text:
        intent = Intent.AMBIGUOUS
        confidence = 0.30
        needs_clarification = True
        reason = "User instruction could not be classified or related to agricultural tasks."

    # 6. Resolve Routing Capabilities
    m1, m2, rag, domain = INTENT_ROUTING_MAP.get(
        intent, (False, False, False, "general")
    )

    # Honor specific aspect requests detected from the instruction
    if mode_result.requested_crop:
        m1 = True
    if mode_result.requested_disease:
        m2 = True

    needs_fruit_counting = bool(
        mode_result.requested_fruit_count
        or intent == Intent.COUNT_FRUITS
        or intent == Intent.FULL_PLANT_ANALYSIS
    )
    needs_kernel_fill = bool(
        mode_result.requested_kernel_fill
        or intent == Intent.ASSESS_KERNEL_FILL
    )
    needs_cob_fill_advisor = bool(
        has_visual
        and mode_result.requested_cob_fill_advisor
        and intent != Intent.COUNT_CORN_COBS
    )
    needs_model3 = bool(
        mode_result.requested_phenotyping
        or (needs_kernel_fill and not needs_cob_fill_advisor)
        or intent == Intent.CORN_PHENOTYPING
        or (intent == Intent.ASSESS_KERNEL_FILL and not needs_cob_fill_advisor)
    )
    needs_model3_1 = bool(
        mode_result.requested_cob_count
        or intent == Intent.COUNT_CORN_COBS
    )
    if needs_model3_1:
        active_context["model3_1_target_class"] = resolve_model3_1_target_class(query_text)

    # Disambiguate: explicit cob-fill / half-filled corn queries skip irrelevant leaf Model 1/2
    # unless the user explicitly requested crop identification or foliar disease diagnosis.
    if needs_cob_fill_advisor and not (
        mode_result.requested_crop
        or mode_result.requested_disease
        or mode_result.requested_treatment
    ):
        m1 = False
        m2 = False
        rag = False

    # Disambiguate: "Identify the plant and count how many corns are visible"
    # keeps crop ID (m1) + cob counting (needs_model3_1) without triggering unrelated M2
    if mode_result.requested_cob_count and not mode_result.requested_disease and intent != Intent.FULL_PLANT_ANALYSIS:
        if not (mode_result.requested_treatment or entities.action in ("treatment", "diagnosis")):
            m2 = False

    if intent == Intent.FULL_PLANT_ANALYSIS:
        m1 = True
        m2 = True
        needs_fruit_counting = True

    needs_phenotyping = bool(
        needs_fruit_counting
        or needs_kernel_fill
        or needs_model3
        or needs_model3_1
        or needs_cob_fill_advisor
    )

    # If visual result is ALREADY provided, ML inference was already run
    if visual_result:
        m1 = False
        m2 = False
        needs_model3 = False
        needs_model3_1 = False
        needs_cob_fill_advisor = False

    clarification_msg = None
    if needs_clarification:
        if mode_result.is_unrecognized and mode_result.clarification_message:
            clarification_msg = mode_result.clarification_message
        else:
            clarification_msg = generate_clarification_message(
                intent=intent,
                entities=entities,
                has_visual_context=has_visual,
                reason=reason,
            )

    return QueryUnderstandingResult(
        raw_text=query_text,
        normalized_text=normalized_text,
        intent=intent.value,
        intent_confidence=confidence,
        entities=entities,
        needs_model1=m1,
        needs_model2=m2,
        needs_model3=needs_model3,
        needs_model3_1=needs_model3_1,
        needs_cob_fill_advisor=needs_cob_fill_advisor,
        needs_rag=rag,
        needs_fruit_counting=needs_fruit_counting,
        needs_kernel_fill=needs_kernel_fill,
        needs_phenotyping=needs_phenotyping,
        target_knowledge_domain=domain,
        needs_clarification=needs_clarification,
        clarification_reason=reason,
        suggested_clarification=clarification_msg,
        context=active_context,
        response_mode=mode_result.mode.value,
        visible_cards=mode_result.visible_cards,
    )


def route_query(query: Union[str, dict[str, Any]]) -> dict[str, Any]:
    """
    Backward-compatible wrapper returning the classic dictionary format
    while attaching the full QueryUnderstandingResult.
    """
    if isinstance(query, dict):
        text = query.get("text", "")
        vis = query.get("visual_result")
        ctx = query.get("session_context")
    else:
        text = str(query) if query is not None else ""
        vis = None
        ctx = None

    result = route_multimodal_query(
        text=text,
        visual_result=vis,
        session_context=ctx,
    )

    # Map to legacy intent name if needed by older callers
    legacy_intent = LEGACY_INTENT_MAP.get(Intent(result.intent), "unknown")

    return {
        "intent": legacy_intent,
        "official_intent": result.intent,
        "intent_confidence": result.intent_confidence,
        "response_mode": result.response_mode,
        "visible_cards": result.visible_cards,
        "needs_model1": result.needs_model1,
        "needs_model2": result.needs_model2,
        "needs_model3": result.needs_model3,
        "needs_model3_1": result.needs_model3_1,
        "needs_cob_fill_advisor": result.needs_cob_fill_advisor,
        "needs_rag": result.needs_rag,
        "needs_fruit_counting": result.needs_fruit_counting,
        "needs_kernel_fill": result.needs_kernel_fill,
        "needs_phenotyping": result.needs_phenotyping,
        "entities": result.entities.to_dict(),
        "normalized_text": result.normalized_text,
        "needs_clarification": result.needs_clarification,
        "clarification_reason": result.clarification_reason,
        "suggested_clarification": result.suggested_clarification,
        "context": result.context,
    }


if __name__ == "__main__":
    import sys
    test_q = " ".join(sys.argv[1:]) or "my tamato patte are yelow what happend"
    res = route_multimodal_query(text=test_q)
    import pprint
    pprint.pprint(res.to_dict())
