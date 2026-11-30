"""
Intent Classification Engine for Agricultural Query Understanding
==================================================================
Deterministic, fast, multi-pattern intent classifier with calibrated confidence
scoring, ambiguity detection, and clarification reasoning.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

from router.taxonomy import (
    CONFIDENCE_THRESHOLDS,
    ExtractedEntities,
    Intent,
)

# Core Intent Phrase Patterns (Ordered by specificity)
INTENT_PATTERNS = {
    Intent.CAUSE: [
        r"\b(why (did|is|are|does|happened|has))\b",
        r"\b(why did this disease happen)\b",
        r"\b(what (causes|caused|is the cause of|is the reason for))\b",
        r"\b(cause|causes|reason|reasons|karan) of\b",
        r"\b(kyun (hua|hota hai))\b",
    ],
    Intent.IDENTIFY_DISEASE: [
        r"\b(what|which) (disease|infection|fungus|virus|bacteria|problem)\b",
        r"\b(name (of |the )?(disease|infection))\b",
        r"\b(identify (the |this )?(disease|infection))\b",
        r"\b(which disease|what disease)\b",
        r"\b(koun si bimari|kon si bimari)\b",
        r"\b(what is|what's|explain|describe|tell me about) (a |an |the )?([a-z_ ]+ (blight|rust|rot|spot|mildew|virus|wilt|scab|canker|disease|infection))\b",
        r"\b(what is|what's|explain|describe|tell me about) (early blight|late blight|powdery mildew|downy mildew|leaf spot|bacterial spot|septoria|anthracnose|black rot|apple scab|cedar rust)\b",
    ],
    Intent.TREATMENT: [
        r"\b(how (do i|to|can i) (treat|cure|control|manage|get rid of|heal|fix))\b",
        r"\b(what (should|to|can) i (do|spray|apply|use))\b",
        r"\b(which|what) (pesticide|fungicide|insecticide|medicine|spray|chemical|treatment|remedy)\b",
        r"\b(treatment|cure|remedy|solution|medicine|dawa|dawai|upchar|ilaj) (for|of|kya)\b",
        r"\b(how to (treat|cure|remedy))\b",
        r"\b(kya (karu|kare|karna chahiye|ilaj|dawa))\b",
        r"\b(ilaj|ilaaj|upchar|dawai|chhidkao)\b",
        r"\b(what to do|what do)\b",
    ],
    Intent.PREVENTION: [
        r"\b(how (can i|to|do i) (prevent|avoid|stop|protect|reduce))\b",
        r"\b(prevention|preventative|precaution|protection) (tips|methods|guide|measures)\b",
        r"\b(how to (stop|protect) (from|spreading))\b",
        r"\b(roktham|bachav|kaise bache)\b",
    ],
    Intent.SYMPTOMS: [
        r"\b(what are the (symptoms|signs|indicators))\b",
        r"\b(symptoms|signs|indicators|lakshan) of\b",
        r"\b(how to (identify|recognize|spot) (the disease|symptoms))\b",
    ],
    Intent.CHECK_HEALTH: [
        r"\b(is (my|this|the)? (plant|crop|leaf|specimen) (healthy|normal|okay|fine|sick))\b",
        r"\b(healthy or (diseased|sick|infected|damaged))\b",
        r"\b(check (plant |leaf )?health)\b",
        r"\b(is it healthy)\b",
        r"\b(kya ye healthy hai|kya plant sahi hai)\b",
    ],
    Intent.IDENTIFY_CROP: [
        r"\b(what|which) (plant|crop|flower|tree|specimen|species) (is this|is it)\b",
        r"\b(name of (this|the) (plant|crop|flower))\b",
        r"\b(identify (this|the) (plant|crop|flower))\b",
        r"\b(what is this (plant|crop|flower))\b",
        r"\b(koun sa paudha|ye koun sa plant hai)\b",
    ],
    Intent.DIAGNOSE_PLANT: [
        r"\b(what (happened|is wrong with|is affecting) (to|with)? (my|this)? (plant|leaves|crop)?)\b",
        r"\b(leaves (are|turning|have) (yellow|brown|spots|drying|falling))\b",
        r"\b(plant (is )?(dying|sick|drying|damaged|not growing))\b",
        r"\b(patte (sukh|peele|kharab|gir) rhe)\b",
        r"\b(kya hua|kya ho gya|kya problem hai)\b",
        r"\b(plant kharab)\b",
    ],
    Intent.GENERAL_PLANT_INFO: [
        r"\b(tell me about|information about|info on|details about|guide for)\b",
        r"\b(how to (grow|plant|care for|water|cultivate))\b",
        r"\b(care (tips|guide)|watering schedule|best fertilizer for|fertilizer|fertiliser|manure|compost)\b",
        r"\b(uses of|benefits of)\b",
    ],
    Intent.FULL_PLANT_ANALYSIS: [
        r"\b(identify (this|the)? (plant|crop).*check.*disease.*count.*fruit)\b",
        r"\b(plant.*disease.*fruit.*count)\b",
        r"\b(check.*disease.*and count.*fruit)\b",
    ],
    Intent.COUNT_FRUITS: [
        r"\b(count|how many|number of|tally|estimate)\s+(?:(?:the|all|these|those|visible)\s+)*(fruits?|cucumbers?|peppers?|pods?|berries|produce|yield)\b",
        r"\b(fruit count|count fruits|count fruit|kitne phal|phal gino|fruit counting)\b",
        r"\bhow many (fruits?)\s+(are there|can you see|visible)\b",
    ],
    Intent.ASSESS_KERNEL_FILL: [
        r"\b(kernel[- ]fill|ear fill|cob fill|grain fill|tip void|blank cob|kernel development)\b",
        r"\b(assess|check|evaluate|calculate|inspect) (the )?(kernel|ear|cob) (fill|development|kernels)\b",
        r"\b(filled|empty|underdeveloped)\s+(and\s+(empty|filled|underdeveloped)\s+)?(seed|kernel)?\s*regions?\b",
        r"(%|\bpercent\w*)\s*(of\s+)?(this\s+|the\s+|cob\s+|corn\s+)?(filled|empty|diseased)",
        r"\b(filled|empty|diseased|damaged)\s+(?:kernels?\s+|seeds?\s+|regions?\s+|area\s+)?(?:%|percent(?:age)?|ratio|share)\b",
        r"\b(filled\s+and\s+empty|empty\s+and\s+filled|half[- ]?filled|poorly[- ]?filled|empty\s+kernel\s+percent\w*|how\s+much(?:\s+of\s+this\s+(?:corn|cob|ear))?\s+is\s+(?:filled|empty)|(?:kitn[aei]|how\s+many)\s+bhar[aei]|bhar[aei]\s+hai)\b",
    ],
    Intent.COUNT_CORN_COBS: [
        r"\b(how many|count|number of|total count|total number of|tally|estimate|counting)\b.*\b(corns?|corn cobs?|cobs?|maize cobs?|pieces of corn|corn fruits?|bhutt(?:a|e|on)|makk(?:a|e|i|ai)|chhalli|tomato(?:es)?|cherry tomato(?:es)?|tamatar|tamatr|apples?|seb(?:on)?)\b(?!\s*(?:plant|leaf|leaves|tree|trees|crop)\b)",
        r"\b(corns?|corn|maize|bhutt(?:a|e|on)|makk(?:a|e|i|ai)|chhalli|tomato(?:es)?|tamatar|tamatr|apples?|seb(?:on)?)\b.*\b(how many|count|counting|number of|total|kitne|kitna|kitni|gino|ginti)\b",
        r"\b(kitne|kitna|kitni)\s+(?:the\s+|ye\s+|yeh\s+|all\s+|visible\s+|makk(?:a|e|i)\s+ke\s+)*(corns?|corn cobs?|cobs?|ears?|bhutt(?:a|e|on)|makk(?:a|e|i)|chhalli|tomato(?:es)?|tamatar|tamatr|apples?|seb(?:on)?)\b",
        r"\b(seb|apples?|tamatar|tomato(?:es)?)\s+(gino|ginti|count)\b",
        r"\b(detect|find|spot|locate|identify|show|mark|box)\s+(?:all\s+|every\s+|the\s+|these\s+|those\s+|visible\s+)*(corns?|corn cobs?|cobs?|bhutt(?:a|e|on)|tomato(?:es)?|tamatar|apples?|seb)\b",
        r"\b(track|tracking)\s+(?:all\s+|the\s+|unique\s+|visible\s+)*(corns?|corn cobs?|cobs?|tomato(?:es)?|tamatar|apples?|seb)\b",
    ],
    Intent.CORN_PHENOTYPING: [
        r"\b(corn|maize)\s+(phenotyp\w*|structur\w*|organs?|parts?|ears?|tassels?|silks?|husks?|stems?|stalks?|leaves|leaf)\b",
        r"\b(how many|count|number of|tally|estimate)\s+(?:(?:the|all|these|those|visible)\s+)*(?:corn\s+)?(ears?|tassels?|silks?|husks?|stems?|stalks?|corn\s+leaves|plant\s+parts?)\b",
        r"\b(?:how\s+many|count)\s+(?:the\s+|all\s+|visible\s+)*leaves\b",
        r"\b(identify|detect|show|find|segment|highlight|locate|list|what)\s+(?:(?:the|all|these|those|visible|any)\s+)*(plant\s+parts?|corn\s+parts?|ears?|tassels?|silks?|husks?|stems?|stalks?|damaged\s+regions?|disease\s+regions?|seed\s+regions?|filled\s+(?:and\s+empty\s+)?(?:seed\s+)?regions?|empty\s+(?:seed\s+)?regions?|underdeveloped\s+(?:seed\s+)?regions?)\b",
        r"\b(damaged\s+regions?|disease\s+regions?|filled\s+regions?|empty\s+regions?|underdeveloped\s+regions?)\b",
        r"\b(analyze|inspect|examine|evaluate|phenotyp\w*)\s+(?:this\s+|the\s+|my\s+)?(?:corn|maize)(?:\s+(?:image|photo|picture|video|clip|plant|ear))?\b",
        r"\b(analyze|track|count)\s+(?:this\s+|the\s+)?(?:video|clip)\s+.*\b(ears?|tassels?)\b",
        r"\b(track|tracking)\s+(?:corn\s+)?(ears?)\b",
    ],
}


def classify_intent_from_text(
    normalized_text: str,
    entities: ExtractedEntities,
    has_visual_context: bool = False,
) -> Tuple[Intent, float, bool, Optional[str]]:
    """
    Classifies intent from normalized text and extracted entities.
    Returns: (intent, confidence, needs_clarification, clarification_reason)
    """
    if not normalized_text or not normalized_text.strip():
        if has_visual_context:
            return Intent.DIAGNOSE_PLANT, 0.85, False, None
        return Intent.INSUFFICIENT_INFORMATION, 0.0, True, "No question or image provided."

    text = " " + normalized_text.lower() + " "
    tokens = text.strip().split()

    # Exact Ambiguity check (only when standalone without actionable intent)
    exact_ambiguous_phrases = {"what do", "not good", "plant problem", "problem", "help", "bad", "kharab", "kya"}
    if text.strip() in exact_ambiguous_phrases:
        if has_visual_context:
            return Intent.DIAGNOSE_PLANT, 0.70, False, None
        return (
            Intent.AMBIGUOUS,
            0.30,
            True,
            "User intent is ambiguous or too brief without visual or conversational context."
        )

    # Visual-context count follow-ups (e.g. "How many are there?", "Count them.", "Give me the total count.")
    if has_visual_context and not re.search(r"\b(tomato(?:es)?|apple(?:s)?|cucumber(?:s)?|banana(?:s)?|pepper(?:s)?|leaves|leaf|disease)\b", text):
        if re.match(
            r"^\s*(how many(\s+(are\s+there|can\s+you\s+see|do\s+you\s+see|are\s+visible|visible))?\??|"
            r"count\s+(them|it|all|all\s+of\s+them|these|those)|give\s+me\s+the\s+total\s+count|"
            r"what\s+is\s+the\s+total\s+count|total\s+count|count|gino)\s*[\.\?!]*\s*$",
            text.strip(),
        ):
            return Intent.COUNT_CORN_COBS, 0.90, False, None

    matched_scores: dict[Intent, float] = {}

    for intent, patterns in INTENT_PATTERNS.items():
        score = 0.0
        for pat in patterns:
            if re.search(pat, text):
                score += 1.0
        if score > 0:
            matched_scores[intent] = score

    # Disambiguate Hinglish cob fill ("bhutta/corn kitna bhara hai") from cob counting
    if Intent.COUNT_CORN_COBS in matched_scores and Intent.ASSESS_KERNEL_FILL in matched_scores:
        if re.search(r"\b(bhar[aei]|khal[aei]|fill|filled|empty)\b", text) and not re.search(r"\b(how many|count\w*|gino|kitne\s+(?:corns?|cobs?|bhutt|pieces))\b", text):
            matched_scores.pop(Intent.COUNT_CORN_COBS, None)

    # Factor in Entity Actions with high weighting
    if entities.action:
        if entities.action == "cause":
            matched_scores[Intent.CAUSE] = matched_scores.get(Intent.CAUSE, 0.0) + 2.0
        elif entities.action == "treatment":
            matched_scores[Intent.TREATMENT] = matched_scores.get(Intent.TREATMENT, 0.0) + 2.0
        elif entities.action == "prevention":
            matched_scores[Intent.PREVENTION] = matched_scores.get(Intent.PREVENTION, 0.0) + 2.0
        elif entities.action == "identification":
            # Only boost IDENTIFY_CROP when not specifically asking about disease, phenotyping organs, kernel regions, or cob counting
            if not any(k in matched_scores for k in (Intent.IDENTIFY_DISEASE, Intent.CORN_PHENOTYPING, Intent.ASSESS_KERNEL_FILL, Intent.COUNT_CORN_COBS)):
                matched_scores[Intent.IDENTIFY_CROP] = matched_scores.get(Intent.IDENTIFY_CROP, 0.0) + 1.5
            elif Intent.CORN_PHENOTYPING in matched_scores:
                matched_scores[Intent.CORN_PHENOTYPING] += 1.0
            elif Intent.COUNT_CORN_COBS in matched_scores:
                matched_scores[Intent.COUNT_CORN_COBS] += 1.0
            elif Intent.ASSESS_KERNEL_FILL in matched_scores:
                matched_scores[Intent.ASSESS_KERNEL_FILL] += 1.0
        elif entities.action == "symptoms":
            matched_scores[Intent.SYMPTOMS] = matched_scores.get(Intent.SYMPTOMS, 0.0) + 2.0
        elif entities.action == "diagnosis":
            matched_scores[Intent.DIAGNOSE_PLANT] = matched_scores.get(Intent.DIAGNOSE_PLANT, 0.0) + 1.2

    # If disease is named with no explicit action -> IDENTIFY_DISEASE
    if entities.disease and not matched_scores:
        is_disease_query = any(w in text for w in ("what is", "what's", "explain", "describe", "tell me about", "about"))
        matched_scores[Intent.IDENTIFY_DISEASE] = 2.0 if is_disease_query else 1.2

    # Factor in Symptom Mentions without explicit action (e.g. "tomato leaves are yellow") -> DIAGNOSE_PLANT
    elif entities.symptoms and not matched_scores:
        matched_scores[Intent.DIAGNOSE_PLANT] = 1.0

    # If no intent matched:
    if not matched_scores:
        # Check if crop only is mentioned (e.g. "tomato", "tell me about tomato")
        if entities.crop and len(tokens) <= 3:
            return Intent.GENERAL_PLANT_INFO, 0.75, False, None
        
        if has_visual_context:
            return Intent.DIAGNOSE_PLANT, 0.65, False, None

        return (
            Intent.AMBIGUOUS,
            0.35,
            True,
            "Could not determine intent with sufficient confidence."
        )

    # Sort matches by score
    sorted_matches = sorted(matched_scores.items(), key=lambda x: x[1], reverse=True)
    best_intent, best_score = sorted_matches[0]

    # Calibrate confidence score
    confidence = min(0.98, 0.70 + (best_score * 0.10))

    # Check minimum confidence threshold
    min_thresh = CONFIDENCE_THRESHOLDS["min_intent_threshold"]
    if confidence < min_thresh:
        return (
            Intent.AMBIGUOUS,
            confidence,
            True,
            f"Classification confidence ({confidence:.2f}) below threshold ({min_thresh:.2f})."
        )

    return best_intent, confidence, False, None
