"""
Response Mode Classification for Instruction-Driven Agricultural Responses
==========================================================================
Determines what diagnostic information, advice, and frontend cards to display
based strictly on the user's explicit instruction.

MODES SUPPORTED:
- MODE 1: Disease identification ("What disease is this?", "What is wrong with this plant?")
          -> Crop (as context) + Disease name/confidence. No treatment plan or sources.
- MODE 2: Plant/crop identification ("What plant is this?", "Identify this crop.")
          -> Crop name/confidence only. No disease or treatment.
- MODE 3: Treatment/cure ("How do I cure this disease?", "What is the treatment?")
          -> Crop + Disease (as brief context) + Sourced treatment/management advisory.
- MODE 4: General plant information ("Tell me about this plant.", "How often should I water it?")
          -> Crop name + agronomic requirements (watering, soil, care).
- MODE 5: Image/video uploaded WITHOUT instruction (empty text/speech)
          -> Combined analysis: Crop + Disease/Healthy + brief treatment/next steps if diseased.
- MODE 6: Multiple requests in one instruction ("Identify the disease and tell me how to treat it.")
          -> Returns all sections explicitly requested.
- UNRECOGNIZED: Non-empty text that cannot be classified ("Who won the World Cup?")
          -> Safe polite clarification; does NOT fall back to default combined analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ResponseMode(str, Enum):
    DISEASE_IDENTIFICATION = "disease_identification"    # Mode 1
    CROP_IDENTIFICATION = "crop_identification"          # Mode 2
    TREATMENT = "treatment"                              # Mode 3
    GENERAL_PLANT_INFO = "general_plant_info"            # Mode 4
    MEDIA_DEFAULT_ANALYSIS = "media_default_analysis"    # Mode 5
    COMPOSITE_REQUEST = "composite_request"              # Mode 6
    FRUIT_COUNTING = "fruit_counting"                    # Mode 7
    KERNEL_FILL = "kernel_fill"                          # Mode 8
    CORN_PHENOTYPING = "corn_phenotyping"                # Mode 9 (Model 3 Corn Phenotyping)
    CORN_COB_COUNTING = "corn_cob_counting"              # Mode 10 (Model 3.1 Corn Cob Counting)
    UNRECOGNIZED = "unrecognized_instruction"            # Unrecognized non-empty query


# ---------------------------------------------------------------------------
# Targeted Regex Patterns for Aspect Detection
# ---------------------------------------------------------------------------

FRUIT_COUNT_PATTERNS = [
    r"\b(count|how many|number of|tally|estimate)\s+(?:(?:the|all|these|those|visible)\s+)*(fruits?|cucumbers?|peppers?|pods?|berries|produce|yield)\b",
    r"\b(fruit count|count fruits|count fruit|kitne phal|phal gino|fruit counting)\b",
    r"\bhow many (fruits?)\s+(are there|can you see|visible)\b",
]

KERNEL_FILL_PATTERNS = [
    r"\b(kernel[- ]fill|ear fill|cob fill|grain fill|tip void|blank cob|kernel development)\b",
    r"\b(assess|check|evaluate|calculate|inspect) (the )?(kernel|ear|cob) (fill|development|kernels)\b",
    r"\b(filled|empty|underdeveloped)\s+(and\s+(empty|filled|underdeveloped)\s+)?(seed|kernel)?\s*regions?\b",
]

# Dedicated Model 3 Cob-Fill v2 + Agronomic Advisor gating patterns (strictly requires uploaded media)
COB_FILL_EXPLICIT_PATTERNS = [
    r"\b(cob\s*fill|kernel[- ]?fill|ear\s*fill|grain\s*fill|tip\s*void|blank\s*cob|half[- ]?filled|poorly[- ]?filled|unfilled\s+kernels?|missing\s+kernels?)\b",
    r"(%|\bpercent\w*)\s*(?:of\s+)?(?:this\s+|the\s+|cob\s+|corn\s+)?(filled|empty|diseased)",
    r"\b(filled|empty|diseased|damaged)\s+(?:kernels?\s+|seeds?\s+|regions?\s+|area\s+)?(?:%|percent(?:age)?|ratio|share)\b",
    r"\b(filled|empty|diseased|damaged)\s*(?:and|\/|,|&)\s*(empty|filled|diseased|damaged)\b",
    r"\b(?:how\s+much(?:\s+of\s+this\s+(?:corn|cob|ear))?\s+is\s+(?:filled|empty)|(?:filled|empty|diseased)\s+(?:percentage|percent|ratio))\b",
    r"\b(filled|empty)\s+(?:seed|kernel)\s*regions?\b",
    r"\b(?:corn|cob|bhutt[ae]|makk[aei])\s+(?:kitn[aei]|how\s+many)\s+bhar[aei]\b|\b(?:aadh[aei]\s+khal[aei]|kitn[aei]\s+percent\s+bhar[aei]|dan[aei]\s+(?:kitn[aei]|how\s+many)\s+bhar[aei]|(?:kitn[aei]|how\s+many)\s+bhar[aei]\s+hai|bhar[aei]\s+hai)\b",
]

COB_FILL_CONDITION_PATTERNS = [
    r"\bwhat(?:'s|\s+is)\s+(?:wrong|the\s+matter|happening|the\s+problem|the\s+issue)\s+with\s+(?:this|the|my)?\s*(?:plant|corn|maize|cob|ear)\b",
    r"\bwhat\s+(?:should|can|to)\s+(?:i\s+)?do\s+(?:with|about|for)\s+(?:this|the|my)?\s*(?:half[- ]?filled|poorly[- ]?filled|empty|diseased|damaged)?\s*(?:corn|maize|cob|ear|plant)\b",
    r"\bwhy\s+(?:is|are)\s+(?:this|the|my)?\s*(?:corn|maize|cob|ear|kernels?)\s+(?:half[- ]?empty|empty|half[- ]?filled|unfilled|missing|diseased|rotten|not\s+filling)\b",
    r"\b(?:solution|treatment|cure|fix|save|remedy|management|prevent(?:ion)?|advice|what\s+to\s+do)\s+(?:for|with|about)\s+(?:this|the|my)?\s*(?:corn\s*cob|cob|ear|half[- ]?filled\s+corn)\b",
    r"\b(?:is\s+(?:corn|cob|paudhe|bhutt[ae]|makk[aei])\s+(?:mein|me|ka|ke)\s+(?:kya\s+)?(?:dikkat|problem|kharabi|ilaj|treatment|upay|kar[eo]n|kare)|is\s+bhutte\s+ka\s+kya\s+(?:ilaj|upay|kar[eo]n))\b",
]

NON_CORN_OR_FOLIAR_EXCLUSION = re.compile(
    r"\b(tomato(?:es)?|potato(?:es)?|apple(?:s)?|cucumber(?:s)?|banana(?:s)?|pepper(?:s)?|capsicum|rice|wheat|grape(?:s)?|citrus|mango|peach(?:es)?|strawberry|soybean|eggplant|brinjal|cabbage|cauliflower|broccoli|"
    r"leaf|leaves|foliage|patte|patta|blight|rust|mildew|leaf\s+spot|bacterial\s+spot)\b",
    re.IGNORECASE,
)

EXPLICIT_COB_OR_FILL_WORD = re.compile(
    r"\b(cob|cobs|ear|ears|kernel|kernels|fill|filled|empty|bhutta|bhutte|tip\s+void)\b|%",
    re.IGNORECASE,
)

CORN_PHENOTYPING_PATTERNS = [
    r"\b(corn|maize)\s+(phenotyp\w*|structur\w*|organs?|parts?|ears?|cobs?|tassels?|silks?|husks?|stems?|stalks?|leaves|leaf)\b",
    r"\b(how many|count|number of|tally|estimate)\s+(?:(?:the|all|these|those|visible)\s+)*(?:corn\s+)?(ears?|cobs?|tassels?|silks?|husks?|stems?|stalks?|corn\s+leaves|plant\s+parts?)\b",
    r"\b(?:how\s+many|count)\s+(?:the\s+|all\s+|visible\s+)*leaves\b",
    r"\b(identify|detect|show|find|segment|highlight|locate|list|what)\s+(?:(?:the|all|these|those|visible|any)\s+)*(plant\s+parts?|corn\s+parts?|ears?|cobs?|tassels?|silks?|husks?|stems?|stalks?|damaged\s+regions?|disease\s+regions?|seed\s+regions?|filled\s+(?:and\s+empty\s+)?(?:seed\s+)?regions?|empty\s+(?:seed\s+)?regions?|underdeveloped\s+(?:seed\s+)?regions?)\b",
    r"\b(damaged\s+regions?|disease\s+regions?|filled\s+regions?|empty\s+regions?|underdeveloped\s+regions?|seed\s+regions?|plant\s+parts?)\b",
    r"\b(analyze|inspect|examine|evaluate|phenotyp\w*)\s+(?:this\s+|the\s+|my\s+)?(?:corn|maize)(?:\s+(?:image|photo|picture|video|clip|plant|cob|ear))?\b",
    r"\b(analyze|track|count)\s+(?:this\s+|the\s+)?(?:video|clip)\s+.*\b(ears?|cobs?|tassels?|corn)\b",
    r"\b(track|tracking)\s+(?:corn\s+)?(ears?|cobs?)\b",
]

COB_COUNT_PATTERNS = [
    r"\b(how many|count|number of|total count|total number of|tally|estimate|counting)\b.*\b(corns?|corn cobs?|cobs?|ears?|corn ears?|maize cobs?|maize ears?|pieces of corn|corn fruits?|bhutt(?:a|e|on)|makk(?:a|e|i|ai)|chhalli|tomato(?:es)?|cherry tomato(?:es)?|tamatar|tamatr|apples?|seb(?:on)?)\b(?!\s*(?:plant|leaf|leaves|tree|trees|crop)\b)",
    r"\b(corns?|corn|maize|bhutt(?:a|e|on)|makk(?:a|e|i|ai)|chhalli|tomato(?:es)?|tamatar|tamatr|apples?|seb(?:on)?)\b.*\b(how many|count|counting|number of|total|kitne|kitna|kitni|gino|ginti)\b",
    r"\b(kitne|kitna|kitni)\s+(?:the\s+|ye\s+|yeh\s+|all\s+|visible\s+|makk(?:a|e|i)\s+ke\s+)*(corns?|corn cobs?|cobs?|ears?|bhutt(?:a|e|on)|makk(?:a|e|i)|chhalli|tomato(?:es)?|tamatar|tamatr|apples?|seb(?:on)?)\b",
    r"\b(seb|apples?|tamatar|tomato(?:es)?)\s+(gino|ginti|count)\b",
    r"\b(detect|find|spot|locate|identify|show|mark|box)\s+(?:all\s+|every\s+|the\s+|these\s+|those\s+|visible\s+)*(corns?|corn cobs?|cobs?|corn ears?|bhutt(?:a|e|on)|tomato(?:es)?|tamatar|apples?|seb)\b",
    r"\b(track|tracking)\s+(?:all\s+|the\s+|unique\s+|visible\s+)*(corns?|corn cobs?|cobs?|corn ears?|bhutt(?:a|e|on)|tomato(?:es)?|tamatar|apples?|seb)\b",
]


def resolve_model3_1_target_class(text: Optional[str]) -> Optional[str]:
    """Return 'corn_cob', 'tomato', 'apple', or None (multiple/all) from counting query."""
    norm = (text or "").lower()
    has_corn = bool(re.search(r"\b(corns?|corn cobs?|cobs?|maize|bhutt(?:a|e|on)|makk(?:a|e|i|ai)|chhalli)\b", norm))
    has_tomato = bool(re.search(r"\b(tomato(?:es)?|tamatar|tamatr)\b", norm))
    has_apple = bool(re.search(r"\b(apples?|seb(?:on)?)\b", norm))
    matched = [cls for cls, flag in (("corn_cob", has_corn), ("tomato", has_tomato), ("apple", has_apple)) if flag]
    if len(matched) == 1:
        return matched[0]
    return None

FOLLOWUP_VISUAL_COUNT_PATTERNS = [
    r"^\s*(how many(\s+(are\s+there|can\s+you\s+see|do\s+you\s+see|are\s+visible|visible))?\??)\s*$",
    r"^\s*(count\s+(them|it|all|all\s+of\s+them|these|those)|give\s+me\s+the\s+total\s+count|what\s+is\s+the\s+total\s+count|total\s+count|count|gino|kitne\s+hain)\s*[\.\?!]*\s*$",
]

NON_CORN_FRUIT_WORDS = re.compile(
    r"\b(cucumber(?:s)?|banana(?:s)?|pepper(?:s)?|berr(?:y|ies)|pods?|grape(?:s)?|peach(?:es)?)\b",
    re.IGNORECASE,
)

EXPLICIT_DISEASE_DIAGNOSIS_PATTERN = re.compile(
    r"\b(what|which)\s+(disease|infection|fungus|virus|bacteria|blight|rust|spot|mildew|rot|scab|illness)\b"
    r"|\bidentify\s+(?:the\s+|this\s+|my\s+)?(?:disease|infection|illness)\b"
    r"|\bwhat is wrong\b|\bdiagnose\b|\bis\s+(?:this|the|my)?\s*(?:plant|crop|corn|leaf)\s+(?:healthy|sick|diseased|infected)\b"
    r"|\bhealthy\s+or\s+(?:diseased|sick|infected)\b"
    r"|\b(?:koun si bimari|bimari)\b"
)

CROP_PATTERNS = [
    r"\b(what|which) (plant|crop|flower|tree|specimen|species)(?!\s+parts?)\b",
    r"\bidentify (this|the|my)? (plant|crop|flower|species)(?!\s+parts?)\b",
    r"\bname of (this|the|my)? (plant|crop|flower)\b",
    r"\bwhat is this (plant|crop|flower)\b",
    r"\bwhich (crop|plant) is (this|shown|it)\b",
    r"\b(what|which) vegetable\b",
    r"\bwhat is this\b",
    r"\b(koun sa paudha|ye koun sa plant|paudhe ka naam)\b",
]

DISEASE_PATTERNS = [
    r"\b(what|which) (disease|infection|fungus|virus|bacteria|blight|rot|spot|pathogen|illness|issue|problem)\b",
    r"\bidentify (the |this |my )?(disease|infection|problem|issue|illness)\b",
    r"\bname (of )?(the |this |my )?(disease|infection|illness|issue)\b",
    r"\bwhat(?:'s|\s+is) (wrong|the matter) with (this|the|my)? (plant|crop|corn|maize|cob|ear|leaf|leaves)?\b",
    r"\bwhat happened to (this|the|my)? (plant|crop|leaf|leaves)\b",
    r"\bwhat is affecting (this|the|my)? (plant|crop|leaf|leaves)\b",
    r"\bdiagnose (this|the|my)? (plant|crop|leaf|disease|video|image|photo)?\b",
    r"\b(check|analyze|inspect|examine|scan) (this |the |my )?(plant|crop|leaf|disease|video|image|photo)?\b",
    r"\bis (this|the|my)? (plant|crop|leaf|it) (healthy|sick|diseased|infected|damaged|normal)\b",
    r"\b(check (plant |leaf )?health)\b",
    r"\bhealthy or (diseased|sick|infected)\b",
    r"\b(koun si bimari|bimari ka naam|kya bimari hai|kya problem hai)\b",
    r"\b(why are|why is) (the |my )?(leaves|leaf|plant) (yellow|brown|turning|dying)\b",
    r"\b(what is|what's|explain|describe|tell me about) (a |an |the )?([a-z_ ]+ (blight|rust|rot|spot|mildew|virus|wilt|scab|canker|disease|infection))\b",
    r"\b(what is|what's|explain|describe|tell me about) (early blight|late blight|powdery mildew|downy mildew|leaf spot|bacterial spot|septoria|anthracnose|black rot|apple scab|cedar rust)\b",
]

TREATMENT_PATTERNS = [
    r"\b(how (do i|to|can i) (treat|cure|control|manage|get rid of|heal|fix|remedy))\b",
    r"\b(what (should|to|can) i (do|spray|apply|use))\b",
    r"\b(how to get rid of (it|this|the disease|the infection))\b",
    r"\b(treatment|cure|remedy|remedies|medicine|management plan|sprays?|pesticide|fungicide|chemicals?)\b",
    r"\bhow (can i|to|do i) prevent\b",
    r"\b(prevention|preventative|precaution|protection) (tips|methods|guide|measures)?\b",
    r"\bhow (can i|to) (stop|prevent) (it |this )?(from )?spreading\b",
    r"\bhow should i manage\b",
    r"\b(ilaj|ilaaj|upchar|dawa|dawai|chhidkao|bachav|roktham)\b",
]

GENERAL_PATTERNS = [
    r"\btell me about (this|the)? (plant|crop)\b",
    r"\b(growing requirements|cultivation guide|how to grow|how to cultivate)\b",
    r"\bhow often (should i|to) water\b",
    r"\bwatering (schedule|requirements|needs)\b",
    r"\bcare (tips|guide|instructions)|plant care\b",
    r"\bbest (fertilizer|soil) for\b",
    r"\b(sunlight|soil|climate) (requirements|needs)\b",
    r"\b(uses of|benefits of)\b",
]

SYMPTOM_CAUSE_PATTERNS = [
    r"\b(symptom|symptoms|sign|signs|lesion|lesions|indication|indications)\b",
    r"\b(cause|causes|caused by|causal|pathogen|organism)\b",
    r"\b(favorable|conditions?|weather|environment|spread|transmi|overwinter)\b",
    r"\b(lakshan|karan|vajah)\b",
]


@dataclass
class ResponseModeResult:
    mode: ResponseMode
    requested_crop: bool = False
    requested_disease: bool = False
    requested_treatment: bool = False
    requested_general_info: bool = False
    requested_fruit_count: bool = False
    requested_kernel_fill: bool = False
    requested_phenotyping: bool = False
    requested_cob_count: bool = False
    requested_cob_fill_advisor: bool = False
    is_instruction_free: bool = False
    is_unrecognized: bool = False
    visible_cards: dict[str, bool] = field(default_factory=lambda: {
        "crop": True,
        "disease": True,
        "treatment": True,
        "fruit_count": False,
        "kernel_fill": False,
        "phenotyping": False,
        "cob_count": False,
        "cob_fill_analysis": False,
    })
    mode_label: str = "Mode 5: Default Media Analysis"
    clarification_message: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "mode_label": self.mode_label,
            "requested_crop": self.requested_crop,
            "requested_disease": self.requested_disease,
            "requested_treatment": self.requested_treatment,
            "requested_general_info": self.requested_general_info,
            "requested_fruit_count": self.requested_fruit_count,
            "requested_kernel_fill": self.requested_kernel_fill,
            "requested_phenotyping": self.requested_phenotyping,
            "requested_cob_count": self.requested_cob_count,
            "requested_cob_fill_advisor": self.requested_cob_fill_advisor,
            "is_instruction_free": self.is_instruction_free,
            "is_unrecognized": self.is_unrecognized,
            "visible_cards": self.visible_cards,
            "clarification_message": self.clarification_message,
        }


def detect_response_mode(
    text: Optional[str],
    has_media: bool = False,
) -> ResponseModeResult:
    """
    Classifies user instruction into one of 6 deterministic response modes.
    """
    clean_text = (text or "").strip()

    # 1. Genuinely absent instruction
    if not clean_text:
        if has_media:
            return ResponseModeResult(
                mode=ResponseMode.MEDIA_DEFAULT_ANALYSIS,
                is_instruction_free=True,
                requested_crop=True,
                requested_disease=True,
                requested_treatment=True,
                visible_cards={"crop": True, "disease": True, "treatment": True},
                mode_label="Mode 5: Media Upload Without Instruction",
            )
        return ResponseModeResult(
            mode=ResponseMode.UNRECOGNIZED,
            is_instruction_free=True,
            is_unrecognized=True,
            visible_cards={"crop": False, "disease": False, "treatment": False},
            mode_label="No Input",
            clarification_message="Please upload a plant photo or ask a question.",
        )

    norm = clean_text.lower()

    # 2. Check for requested aspects
    c_match = any(re.search(p, norm) for p in CROP_PATTERNS)
    d_match = any(re.search(p, norm) for p in DISEASE_PATTERNS)
    t_match = any(re.search(p, norm) for p in TREATMENT_PATTERNS)
    g_match = any(re.search(p, norm) for p in GENERAL_PATTERNS)
    fc_match = any(re.search(p, norm) for p in FRUIT_COUNT_PATTERNS)
    kf_match = any(re.search(p, norm) for p in KERNEL_FILL_PATTERNS)
    ph_match = any(re.search(p, norm) for p in CORN_PHENOTYPING_PATTERNS)
    cob_match = any(re.search(p, norm) for p in COB_COUNT_PATTERNS)
    followup_cob = bool(
        has_media
        and not NON_CORN_FRUIT_WORDS.search(norm)
        and any(re.search(p, norm) for p in FOLLOWUP_VISUAL_COUNT_PATTERNS)
    )
    if followup_cob:
        cob_match = True

    cfa_explicit = bool(has_media and any(re.search(p, norm) for p in COB_FILL_EXPLICIT_PATTERNS))
    cfa_cond = bool(has_media and any(re.search(p, norm) for p in COB_FILL_CONDITION_PATTERNS))

    # Do not treat Hinglish fill queries ("corn/bhutta kitna bhara hai") as cob counting
    if cfa_explicit and cob_match and re.search(r"\b(bhar[aei]|khal[aei]|fill|filled|empty)\b", norm):
        if not re.search(r"\b(count\w*|gino|kitne\s+(?:corns?|cobs?|bhutt|pieces)|number of cobs?|how many\s+(?:corns?|cobs?|bhutt\w*|pieces|ears?))\b", norm):
            cob_match = False

    # Strict exclusions for Cob-Fill v2 + Agronomic Advisor gating:
    # 1. Foliar/non-corn queries without explicit cob/fill cues NEVER activate it.
    if NON_CORN_OR_FOLIAR_EXCLUSION.search(norm) and not EXPLICIT_COB_OR_FILL_WORD.search(norm):
        cfa_explicit = False
        cfa_cond = False
    # 2. Cob counting only ("how many corns are there") NEVER activates it unless fill was asked.
    if cob_match and not cfa_explicit:
        cfa_cond = False
    # 3. Pure crop identification ("identify this crop") NEVER activates it unless fill/condition was asked.
    if c_match and not (cfa_explicit or cfa_cond):
        cfa_explicit = False
        cfa_cond = False

    cfa_match = bool(has_media and (cfa_explicit or cfa_cond))

    # Ensure general corn phenotyping vs dedicated cob counting separation
    explicit_m3_pheno = bool(
        re.search(
            r"\b(plant\s+parts?|corn\s+parts?|leaves|leaf|stems?|stalks?|tassels?|silks?|husks?|"
            r"seed\s+regions?|filled\s+(?:and\s+empty\s+)?(?:seed\s+)?regions?|"
            r"empty\s+(?:seed\s+)?regions?|underdeveloped\s+(?:seed\s+)?regions?|"
            r"damaged\s+regions?|disease\s+regions?|kernel[- ]?fill|ear\s+fill|cob\s+fill|phenotyp\w*|ears?)\b",
            norm,
        )
        or re.search(r"\b(analyze|inspect|examine|evaluate)\s+(?:this\s+|the\s+|my\s+)?(?:corn|maize)\s+(?:image|photo|picture|plant|video|clip)\b", norm)
    )
    if ph_match and not explicit_m3_pheno:
        ph_match = False

    # Avoid misclassifying crop-id/disease-id on pure corn cob queries, fill queries, or phenotyping instructions
    explicit_crop_id_req = bool(
        re.search(
            r"\b(what|which)\s+(plant|crop|species|vegetable)|identify\s+(this|the|my)?\s*(plant|crop|species)\b",
            norm,
        )
    )
    explicit_foliar_req = bool(NON_CORN_OR_FOLIAR_EXCLUSION.search(norm))

    if (ph_match or kf_match or cob_match or cfa_explicit) and d_match:
        if not EXPLICIT_DISEASE_DIAGNOSIS_PATTERN.search(norm) or (cfa_explicit and not explicit_foliar_req):
            d_match = False
    if cfa_explicit and t_match and not explicit_crop_id_req and not explicit_foliar_req:
        t_match = False
    if (cob_match or cfa_explicit) and c_match:
        # Only keep crop_id if user explicitly asked to identify plant/crop, not "identify corn cobs" or cob fill
        if not explicit_crop_id_req:
            c_match = False

    active_aspects = []
    if c_match:
        active_aspects.append("crop")
    if d_match:
        active_aspects.append("disease")
    if t_match:
        active_aspects.append("treatment")
    if g_match:
        active_aspects.append("general")
    if fc_match:
        active_aspects.append("fruit_count")
    if cob_match:
        active_aspects.append("cob_count")
    if kf_match and not ph_match:
        active_aspects.append("kernel_fill")
    elif kf_match and ph_match:
        # Both kernel-fill and phenotyping patterns matched (e.g. filled/empty seed regions): keep unified aspect
        active_aspects.append("kernel_fill" if not re.search(r"\b(ears?|cobs?|leaves|stems?|tassels?|silks?|husks?|damaged|plant parts?)\b", norm) else "phenotyping")
    elif ph_match:
        active_aspects.append("phenotyping")
    elif (cfa_explicit or cfa_match) and not active_aspects:
        active_aspects.append("cob_fill_analysis")

    # 3. Composite Request (Mode 6): Multiple explicit requests
    if len(active_aspects) >= 2:
        vis_crop = "crop" in active_aspects or "disease" in active_aspects or "treatment" in active_aspects
        vis_disease = "disease" in active_aspects or "treatment" in active_aspects
        vis_treatment = "treatment" in active_aspects
        vis_fruit = "fruit_count" in active_aspects
        vis_kernel = "kernel_fill" in active_aspects
        vis_pheno = "phenotyping" in active_aspects or kf_match
        vis_cob = "cob_count" in active_aspects
        return ResponseModeResult(
            mode=ResponseMode.COMPOSITE_REQUEST,
            requested_crop="crop" in active_aspects,
            requested_disease="disease" in active_aspects,
            requested_treatment="treatment" in active_aspects,
            requested_general_info="general" in active_aspects,
            requested_fruit_count=vis_fruit,
            requested_kernel_fill=vis_kernel or bool(kf_match or cfa_explicit),
            requested_phenotyping=vis_pheno,
            requested_cob_count=vis_cob,
            requested_cob_fill_advisor=cfa_match,
            visible_cards={
                "crop": vis_crop,
                "disease": vis_disease,
                "treatment": vis_treatment,
                "fruit_count": vis_fruit,
                "kernel_fill": vis_kernel or bool(kf_match or cfa_explicit),
                "phenotyping": vis_pheno,
                "cob_count": vis_cob,
                "cob_fill_analysis": cfa_match,
            },
            mode_label="Mode 6: Multiple Requests in One Instruction",
        )

    # 4. Single aspect matching
    if len(active_aspects) == 1:
        aspect = active_aspects[0]
        if aspect == "crop":
            return ResponseModeResult(
                mode=ResponseMode.CROP_IDENTIFICATION,
                requested_crop=True,
                visible_cards={"crop": True, "disease": False, "treatment": False, "fruit_count": False, "kernel_fill": False, "cob_fill_analysis": False},
                mode_label="Mode 2: Plant/Crop Identification",
            )
        elif aspect == "disease":
            # Per Mode 1 requirement: If media was uploaded, include crop context; if text query without crop, do not force crop
            req_crop = True if has_media else False
            return ResponseModeResult(
                mode=ResponseMode.DISEASE_IDENTIFICATION,
                requested_crop=req_crop,
                requested_disease=True,
                requested_cob_fill_advisor=cfa_match,
                visible_cards={"crop": req_crop, "disease": True, "treatment": False, "fruit_count": False, "kernel_fill": False, "cob_fill_analysis": cfa_match},
                mode_label="Mode 1: Disease Identification",
            )
        elif aspect == "treatment":
            # Per Mode 3 requirement: If media is present, crop context is attached; if text-only without crop, do not assume crop
            req_crop = True if has_media else False

            # Check if query is specifically asking for prevention without requesting curative treatment
            is_prevention_only = False
            prev_patterns = [
                r"\bhow (can i|to|do i) prevent\b",
                r"\b(prevention|preventative|precaution|protection) (tips|methods|guide|measures)?\b",
                r"\bhow (can i|to) (stop|prevent) (it |this )?(from )?spreading\b",
                r"\b(bachav|roktham)\b",
            ]
            curative_patterns = [
                r"\b(treat|cure|control|manage|heal|fix|remedy)\b",
                r"\b(spray|apply|pesticide|fungicide|chemicals?|medicine)\b",
                r"\b(ilaj|ilaaj|upchar|dawa|dawai|chhidkao)\b",
            ]
            if any(re.search(p, norm) for p in prev_patterns) and not any(re.search(p, norm) for p in curative_patterns):
                is_prevention_only = True

            return ResponseModeResult(
                mode=ResponseMode.TREATMENT,
                requested_crop=req_crop,
                requested_disease=True,
                requested_treatment=not is_prevention_only,
                requested_cob_fill_advisor=cfa_match,
                visible_cards={"crop": req_crop, "disease": True, "treatment": not is_prevention_only, "fruit_count": False, "kernel_fill": False, "cob_fill_analysis": cfa_match},
                mode_label="Mode 3: Disease Prevention Guidelines" if is_prevention_only else "Mode 3: Treatment & Management Advisory",
            )
        elif aspect == "general":
            return ResponseModeResult(
                mode=ResponseMode.GENERAL_PLANT_INFO,
                requested_crop=True,
                requested_general_info=True,
                visible_cards={"crop": True, "disease": False, "treatment": False, "fruit_count": False, "kernel_fill": False, "cob_fill_analysis": False},
                mode_label="Mode 4: General Plant Care & Cultivation",
            )
        elif aspect == "fruit_count":
            return ResponseModeResult(
                mode=ResponseMode.FRUIT_COUNTING,
                requested_crop=has_media,
                requested_fruit_count=True,
                visible_cards={"crop": has_media, "disease": False, "treatment": False, "fruit_count": True, "kernel_fill": False, "cob_fill_analysis": False},
                mode_label="Mode 7: Visible Fruit Counting & Tracking",
            )
        elif aspect == "kernel_fill":
            return ResponseModeResult(
                mode=ResponseMode.KERNEL_FILL,
                requested_crop=False,
                requested_kernel_fill=True,
                requested_phenotyping=True,
                requested_cob_fill_advisor=cfa_match,
                visible_cards={"crop": False, "disease": False, "treatment": False, "fruit_count": False, "kernel_fill": True, "phenotyping": True, "cob_fill_analysis": cfa_match},
                mode_label="Mode 8: Corn Seed-Region & Kernel-Fill Assessment",
            )
        elif aspect == "cob_fill_analysis":
            return ResponseModeResult(
                mode=ResponseMode.KERNEL_FILL,
                requested_crop=False,
                requested_kernel_fill=True,
                requested_phenotyping=False,
                requested_cob_fill_advisor=True,
                visible_cards={"crop": False, "disease": False, "treatment": False, "fruit_count": False, "kernel_fill": True, "phenotyping": False, "cob_fill_analysis": True},
                mode_label="Mode 8b: Corn Cob Fill & Agronomic Advisor (Model 3 v2)",
            )
        elif aspect == "phenotyping":
            return ResponseModeResult(
                mode=ResponseMode.CORN_PHENOTYPING,
                requested_crop=False,
                requested_kernel_fill=bool(kf_match),
                requested_phenotyping=True,
                requested_cob_count=bool(re.search(r"\b(analyze\s+(?:this\s+|the\s+)?corn|ears?|cobs?)\b", norm)),
                requested_cob_fill_advisor=cfa_match,
                visible_cards={
                    "crop": False,
                    "disease": False,
                    "treatment": False,
                    "fruit_count": False,
                    "kernel_fill": bool(kf_match),
                    "phenotyping": True,
                    "cob_count": bool(re.search(r"\b(analyze\s+(?:this\s+|the\s+)?corn|ears?|cobs?)\b", norm)),
                    "cob_fill_analysis": cfa_match,
                },
                mode_label="Mode 9: Corn Phenotyping & Structural Analysis (Model 3)",
            )
        elif aspect == "cob_count":
            return ResponseModeResult(
                mode=ResponseMode.CORN_COB_COUNTING,
                requested_crop=False,
                requested_cob_count=True,
                requested_cob_fill_advisor=cfa_match,
                visible_cards={
                    "crop": False,
                    "disease": False,
                    "treatment": False,
                    "fruit_count": False,
                    "kernel_fill": False,
                    "phenotyping": False,
                    "cob_count": True,
                    "cob_fill_analysis": cfa_match,
                },
                mode_label="Mode 10: Corn Cob Detection & Counting (Model 3.1)",
            )

    # 5. Check if query is agricultural context (e.g., named crop or disease entity)
    # Check words against known plant vocabulary
    known_agri_keywords = {
        "tomato", "potato", "apple", "grape", "corn", "maize", "rice", "wheat",
        "citrus", "orange", "lemon", "soybean", "bell pepper", "pepper", "capsicum",
        "eggplant", "brinjal", "strawberry", "blueberry", "cherry", "peach",
        "leaf", "leaves", "stem", "fruit", "root", "foliage", "seedling",
        "ear", "ears", "cob", "cobs", "tassel", "tassels", "silk", "silks",
        "husk", "husks", "kernel", "kernels", "stalk", "stalks",
        "blight", "rust", "rot", "scab", "mildew", "wilt", "spot", "virus",
    }
    has_agri_word = any(kw in norm for kw in known_agri_keywords)

    if has_agri_word:
        # User named a plant or symptom without explicit verb (e.g., "Tomato" or "Eggplant leaves")
        if has_media:
            # Default to media diagnosis with full context
            return ResponseModeResult(
                mode=ResponseMode.MEDIA_DEFAULT_ANALYSIS,
                requested_crop=True,
                requested_disease=True,
                requested_treatment=True,
                visible_cards={"crop": True, "disease": True, "treatment": True},
                mode_label="Mode 5: Media Analysis with Crop Context",
            )
        else:
            return ResponseModeResult(
                mode=ResponseMode.GENERAL_PLANT_INFO,
                requested_crop=True,
                requested_general_info=True,
                visible_cards={"crop": True, "disease": False, "treatment": False},
                mode_label="Mode 4: General Crop Information",
            )

    # 6. Unrecognized instruction (non-empty, non-agricultural)
    # Strict requirement: Do not silently switch to default combined analysis!
    return ResponseModeResult(
        mode=ResponseMode.UNRECOGNIZED,
        is_unrecognized=True,
        visible_cards={"crop": False, "disease": False, "treatment": False},
        mode_label="Unrecognized Instruction",
        clarification_message=(
            "I couldn't relate your instruction to plant identification, disease diagnosis, or crop care. "
            "You can ask me to identify a plant, check for visible disease symptoms, or explain treatments and care guidelines."
        ),
    )
