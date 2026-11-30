"""Agronomic Cob & Plant Condition Advisor for Model 3 Cob-Fill v2.

Translates pixel-derived cob percentages (`filled_pct`, `empty_pct`, `diseased_pct`)
into grounded physiological diagnoses, immediate harvest/crop actions, and next-season
preventative agronomy.
"""

from __future__ import annotations

from typing import Any, Dict, List


def _is_hinglish_query(query: str) -> bool:
    q = (query or "").lower()
    markers = (
        "paudhe", "paudha", "bhutta", "bhutte", "makka", "makke", "dikkat", "bimari",
        "ilaj", "upay", "kya kare", "karein", "kaisa", "kitna", "bhara", "khali", "aadha",
    )
    return any(m in q for m in markers)


def advise_cob_and_plant_condition(
    filled_pct: float,
    empty_pct: float,
    diseased_pct: float,
    assessable: bool = True,
    cob_area_ratio: float = 0.0,
    query: str = "",
) -> Dict[str, Any]:
    """Generate structured agronomic diagnosis, immediate actions, and next-season plan."""
    hi_hint = _is_hinglish_query(query)

    if not assessable:
        return {
            "assessable": False,
            "condition_label": "Insufficient Cob Surface Visible",
            "severity": "inconclusive",
            "plant_diagnosis": (
                "No clear corn cob grain surface (filled, empty, or diseased kernels) was segmented "
                "reliably in this frame. Move closer to an exposed or partially husked ear in diffuse daylight."
            ),
            "immediate_actions": [
                "Peel back the outer husk gently on sample field ears and capture a close, well-lit photo of the cob length from base to tip.",
                "If diagnosing foliar leaf blight/rust instead of cob kernel fill, upload a close-up of the affected corn leaves.",
            ],
            "next_season_prevention": [
                "Scout 10–15 representative ears across field rows at R3–R5 (milk to dent stage) to track pollination and ear-rot incidence.",
            ],
            "hinglish_summary": (
                "Is image mein makke ke dane aur bhutte ki satah saaf nahi dikh rahi. Kripya chhilka thoda hatakar bhutte ki kareeb se saaf photo bhejein."
                if hi_hint else None
            ),
        }

    f = float(filled_pct)
    e = float(empty_pct)
    d = float(diseased_pct)

    immediate_actions: List[str] = []
    diagnosis_parts: List[str] = []
    severity = "healthy"

    # 1. Cob Fill Physiological Band
    if f >= 85.0 and d < 5.0:
        condition_label = "Excellent Kernel Fill (Healthy Cob)"
        severity = "healthy"
        diagnosis_parts.append(
            f"Strong kernel set ({f:.1f}% filled, {e:.1f}% empty) shows that pollen shed synchronized cleanly "
            "with silk emergence during R1 and moisture/Potassium remained sufficient through grain-fill."
        )
        immediate_actions.append(
            "Verify physiological maturity (black layer at kernel base) and harvest promptly at safe moisture."
        )
        immediate_actions.append(
            "Dry shelled grain cleanly down to 13–14% moisture before bulk bin or bag storage to preserve quality."
        )
    elif f >= 65.0:
        condition_label = "Moderate Incomplete Fill (Tip-Back / Partial Stress)"
        severity = "moderate"
        diagnosis_parts.append(
            f"Moderate incomplete fill ({f:.1f}% filled, {e:.1f}% empty) points to classic tip-back or scattered kernel loss "
            "driven by mid-to-late reproductive moisture/heat stress during R1–R3 (silking to milk stage), silk emergence delay, "
            "or marginal Potassium and Boron supply limiting tip kernel retention."
        )
        immediate_actions.append(
            "If plants are still green in R1–R3, stabilize soil moisture urgently with steady irrigation (avoid alternate flooding and wilt)."
        )
        immediate_actions.append(
            "Apply targeted foliar Potassium (SOP/0-0-50) + Boron only if ears are still actively pollinating/early milk stage and soil reserves are low."
        )
        immediate_actions.append(
            "At harvest, adjust combine/thresher concave settings gently so smaller tip kernels are not cracked, and dry grain to 13–14% moisture."
        )
    elif f >= 40.0:
        condition_label = "Significant Pollination Deficit (Half-Filled Cob)"
        severity = "high"
        diagnosis_parts.append(
            f"Markedly poor kernel set ({f:.1f}% filled, {e:.1f}% empty) indicates pollination disruption during active silking: "
            "heat (>35°C) desiccating pollen grains, drought delaying silk emergence past pollen shed (anthesis-silking interval widening), "
            "or silk clipping by rootworm beetles / corn earworms."
        )
        immediate_actions.append(
            "Scout neighboring ears immediately for silk-clipping insects or chewed ear tips; treat active pests only if silks are still fresh."
        )
        immediate_actions.append(
            "Maintain consistent soil moisture through R3–R5 to maximize weight on the kernels that did successfully pollinate."
        )
        immediate_actions.append(
            "Harvest at safe moisture, clean out chaff/unfilled tips, and dry clean grain rapidly to 13–14% moisture."
        )
    else:
        condition_label = "Severe Pollination Failure / Barren Cob"
        severity = "severe"
        diagnosis_parts.append(
            f"Severe barrenness ({f:.1f}% filled, {e:.1f}% empty) reflects acute pollination failure during R1 "
            "caused by severe drought or extreme heat at tassel/silk window, heavy silk clipping, extreme plant density shading, or acute Nitrogen/Boron deficiency."
        )
        immediate_actions.append(
            "Skip extra late-stage Nitrogen or fungicide sprays on mature barren ears—they cannot regenerate unpollinated kernels."
        )
        immediate_actions.append(
            "Evaluate heavily affected blocks (<40% fill) for salvage as chopped silage or green fodder before stalks dry down (check nitrate levels after severe drought)."
        )

    # 2. Diseased / Ear Rot / Damage Overlay Logic
    if d >= 5.0:
        if severity == "healthy":
            severity = "moderate" if d < 15.0 else "high"
            condition_label = f"Ear Disease / Rot Alert ({d:.1f}% Diseased)"
        else:
            severity = "severe" if d >= 15.0 or severity == "high" else "high"
            condition_label = f"{condition_label} + Diseased/Damaged Area ({d:.1f}%)"

        diagnosis_parts.append(
            f"Detected {d:.1f}% diseased/damaged cob area consistent with fungal ear rot (Fusarium, Gibberella, Diplodia, or Aspergillus) "
            "and/or insect entry feeding (corn earworm) enabling opportunistic mold colonization."
        )
        immediate_actions.insert(
            0,
            f"HIGH PRIORITY STORAGE WARNING ({d:.1f}% diseased/damaged): Sort out and separate moldy, discolored, or insect-damaged cobs BEFORE storage to prevent rapid mycotoxin/aflatoxin spread across healthy grain.",
        )
        immediate_actions.append(
            "Harvest affected fields earlier with minimal mechanical kernel cracking, then dry clean grain immediately below 13–14% moisture."
        )
        if d >= 20.0:
            immediate_actions.append(
                "Do NOT mix severely rotted ears (>=20% diseased) into livestock feed or food grain without mycotoxin testing."
            )

    # 3. Always include Next-Season Prevention Pillars
    next_season_prevention: List[str] = [
        "Split Nitrogen application properly: apply a key side-dress boost around V6 and prior to tasseling/silking (VT–R1) to prevent kernel abortion.",
        "Soil-test before planting and balance Potassium + Boron levels, which directly support pollen tube growth, silk vigor, and grain filling to the cob tip.",
        "Plant corn in 4 or more adjacent rows (block layout) rather than 1–2 isolated rows so wind pollination blankets all silks evenly.",
        "Select locally adapted heat- and drought-tolerant hybrids and avoid scheduling silking during peak heatwaves.",
    ]

    hi_summary = None
    if hi_hint:
        if d >= 5.0:
            hi_summary = (
                f"Yeh bhutta {f:.1f}% bhara, {e:.1f}% khali aur {d:.1f}% kharab/sadan (diseased) hai. "
                "Kharab ya fafundi lage bhutton ko alag chhant kar hi bhandaran karein aur saf danon ko 13–14% nami tak sukhayein."
            )
        elif f >= 85.0:
            hi_summary = (
                f"Bhutta {f:.1f}% acchi tarah bhara hua hai. Sahi samay par katai karke danon ko 13–14% nami tak sukhakar surakshit bhandaran karein."
            )
        elif f >= 40.0:
            hi_summary = (
                f"Bhutta {f:.1f}% bhara aur {e:.1f}% khali hai (tip-back / adhoore paragan ka asar). "
                "R1–R3 stage par niyamit sinchai aur zaroorat par Potash + Boron ka santulit upyog karein; agli fasal mein 4+ line ke block mein buvai karein."
            )
        else:
            hi_summary = (
                f"Bhutte mein gambhir paragan kami ({f:.1f}% bhara, {e:.1f}% khali) dikh rahi hai. "
                "Naye dane ab nahi banenge, isliye prabhavit paudhon ko chara/silage ke liye upyog karne par vichar karein aur agli bar garmi-sahan hybrid aur split Nitrogen apnayein."
            )

    return {
        "assessable": True,
        "condition_label": condition_label,
        "severity": severity,
        "plant_diagnosis": " ".join(diagnosis_parts),
        "immediate_actions": immediate_actions,
        "next_season_prevention": next_season_prevention,
        "metrics_used": {
            "filled_pct": round(f, 2),
            "empty_pct": round(e, 2),
            "diseased_pct": round(d, 2),
            "cob_coverage_ratio": round(float(cob_area_ratio), 4),
        },
        "hinglish_summary": hi_summary,
    }


def classify_cob_health(
    filled_pct: float,
    empty_pct: float,
    diseased_pct: float,
) -> Dict[str, Any]:
    """Classify an individual corn cob and flag whether roguing / plant removal is required."""
    f = float(filled_pct)
    e = float(empty_pct)
    d = float(diseased_pct)
    remove_plant = bool(d >= 20.0 or (f < 40.0 and d >= 10.0))

    if remove_plant:
        return {
            "condition_label": "Diseased / Remove Plant",
            "status_badge": "Diseased / Remove Plant",
            "action_tag": "REMOVE PLANT",
            "badge_tone": "danger",
            "remove_plant": True,
        }
    if d >= 5.0:
        return {
            "condition_label": "Sort & Isolate (Moderate Disease)",
            "status_badge": "Sort & Isolate",
            "action_tag": "SORT & ISOLATE",
            "badge_tone": "warn",
            "remove_plant": False,
        }
    if f < 40.0:
        return {
            "condition_label": "Severe Low Fill (Silage Salvage)",
            "status_badge": "Cull / Silage Salvage",
            "action_tag": "SILAGE SALVAGE",
            "badge_tone": "warn",
            "remove_plant": False,
        }
    if f < 65.0:
        return {
            "condition_label": "Poor Fill (Pollination Stress)",
            "status_badge": "Poor Fill",
            "action_tag": "POOR FILL",
            "badge_tone": "warn",
            "remove_plant": False,
        }
    if f < 85.0:
        return {
            "condition_label": "Moderate Tip-Back",
            "status_badge": "Moderate Tip-Back",
            "action_tag": "TIP-BACK",
            "badge_tone": "moderate",
            "remove_plant": False,
        }
    return {
        "condition_label": "Healthy",
        "status_badge": "Healthy",
        "action_tag": "HEALTHY",
        "badge_tone": "ok",
        "remove_plant": False,
    }


def advise_per_cob_and_field(
    per_cob_results: List[Dict[str, Any]],
    collective_metrics: Dict[str, Any],
    query: str = "",
) -> Dict[str, Any]:
    """Combine individual Cob #1..#N inspection with collective averages to flag bad-plant removal."""
    hi_hint = _is_hinglish_query(query)
    coll_f = float(collective_metrics.get("filled_pct") or 0.0)
    coll_e = float(collective_metrics.get("empty_pct") or 0.0)
    coll_d = float(collective_metrics.get("diseased_pct") or 0.0)
    assessable = bool(collective_metrics.get("assessable", bool(per_cob_results)))
    cov_ratio = float(collective_metrics.get("cob_coverage_ratio") or 0.0)

    base_adv = advise_cob_and_plant_condition(
        filled_pct=coll_f,
        empty_pct=coll_e,
        diseased_pct=coll_d,
        assessable=assessable,
        cob_area_ratio=cov_ratio,
        query=query,
    )
    if not assessable or not per_cob_results:
        return {
            "advisory": base_adv,
            "flagged_cobs_for_removal": [],
            "collective_summary": {
                "total_cobs_analyzed": 0,
                "flagged_removal_count": 0,
                "cull_silage_count": 0,
                "healthy_cob_count": 0,
                "avg_filled_pct": round(coll_f, 2) if assessable else None,
                "avg_empty_pct": round(coll_e, 2) if assessable else None,
                "avg_diseased_pct": round(coll_d, 2) if assessable else None,
            },
        }

    flagged = sorted([c for c in per_cob_results if c.get("remove_plant")], key=lambda c: int(c.get("cob_id") or 0))
    cull_silage = sorted(
        [c for c in per_cob_results if (not c.get("remove_plant")) and float(c.get("filled_pct") or 0.0) < 40.0],
        key=lambda c: int(c.get("cob_id") or 0),
    )
    healthy_cobs = sorted(
        [
            c
            for c in per_cob_results
            if (not c.get("remove_plant"))
            and float(c.get("filled_pct") or 0.0) >= 80.0
            and float(c.get("diseased_pct") or 0.0) < 5.0
        ],
        key=lambda c: int(c.get("cob_id") or 0),
    )

    n_total = len(per_cob_results)
    avg_f = round(sum(float(c.get("filled_pct") or 0.0) for c in per_cob_results) / n_total, 2)
    avg_e = round(sum(float(c.get("empty_pct") or 0.0) for c in per_cob_results) / n_total, 2)
    avg_d = round(sum(float(c.get("diseased_pct") or 0.0) for c in per_cob_results) / n_total, 2)

    collective_summary = {
        "total_cobs_analyzed": n_total,
        "flagged_removal_count": len(flagged),
        "cull_silage_count": len(cull_silage),
        "healthy_cob_count": len(healthy_cobs),
        "avg_filled_pct": avg_f,
        "avg_empty_pct": avg_e,
        "avg_diseased_pct": avg_d,
    }

    flagged_out = [
        {
            "cob_id": int(c["cob_id"]),
            "label": f"Cob #{c['cob_id']}",
            "filled_pct": c["filled_pct"],
            "empty_pct": c["empty_pct"],
            "diseased_pct": c["diseased_pct"],
            "reason": (
                f"Diseased/damaged region ({c['diseased_pct']:.1f}% >= 20%)"
                if float(c["diseased_pct"]) >= 20.0
                else f"Low fill ({c['filled_pct']:.1f}% < 40%) combined with ear disease ({c['diseased_pct']:.1f}% >= 10%)"
            ),
        }
        for c in flagged
    ]

    if not flagged and not cull_silage:
        return {
            "advisory": base_adv,
            "flagged_cobs_for_removal": [],
            "collective_summary": collective_summary,
        }

    adv = dict(base_adv)
    actions: List[str] = []
    diag_parts: List[str] = []

    if flagged:
        ids_str = ", ".join(f"Cob #{c['cob_id']}" for c in flagged)
        worst_d = max(float(c.get("diseased_pct") or 0.0) for c in flagged)
        adv["severity"] = "severe" if (worst_d >= 30.0 or len(flagged) >= 2) else "high"
        adv["condition_label"] = f"Remove & Isolate {ids_str} ({len(flagged)}/{n_total} Cobs Infected)"

        detail_str = "; ".join(
            f"Cob #{c['cob_id']} ({c['diseased_pct']:.1f}% diseased, {c['filled_pct']:.1f}% filled)"
            for c in flagged
        )
        diag_parts.append(
            f"Per-cob inspection flagged {ids_str} for immediate removal ({detail_str}), even though collective average fill is {avg_f:.1f}%. "
            "Severe localized ear rot / borer damage threatens nearby ears with fungal spore spread (Fusarium/Aspergillus) and mycotoxins."
        )
        actions.append(
            f"IMMEDIATE PLANT REMOVAL (ROGUING) — {ids_str}: Cut and remove infected ear(s) and heavily rotted stalk(s) into a closed bag—do not drop infected kernels onto soil or mix with healthy cobs to prevent Fusarium/Aspergillus spore spread and aflatoxin/fumonisin contamination."
        )

    if healthy_cobs:
        healthy_str = ", ".join(f"Cob #{c['cob_id']}" for c in healthy_cobs)
        actions.append(
            f"REMAINING HEALTHY COBS ({healthy_str}): Keep clean healthy cobs separate from culled ears, harvest promptly, and dry shelled grain cleanly to 13–14% moisture."
        )

    if cull_silage:
        cull_str = ", ".join(f"Cob #{c['cob_id']}" for c in cull_silage)
        if not flagged:
            adv["severity"] = "high" if len(cull_silage) < n_total else "severe"
            adv["condition_label"] = f"Cull / Silage Salvage Recommended ({cull_str})"
        diag_parts.append(
            f"Poor kernel set on {cull_str} (<40% fill) indicates acute R1 pollination/silk failure, severe moisture stress, or Boron/Nitrogen deficiency during silking."
        )
        actions.append(
            f"CULL / SILAGE SALVAGE — {cull_str}: Divert barren/under-filled cobs (<40% fill) to chopped silage or green fodder rather than binning low-density grain."
        )

    for act in base_adv.get("immediate_actions") or []:
        if act not in actions and len(actions) < 5:
            actions.append(act)

    if base_adv.get("plant_diagnosis"):
        diag_parts.append(base_adv["plant_diagnosis"])

    prevention = list(base_adv.get("next_season_prevention") or [])
    roguing_prev = (
        "Scout neighboring plants early for corn earworm/borer silk-entry wounds, avoid late overhead irrigation during R3–R5, and rotate crops or plant ear-rot resistant hybrids next season."
    )
    if roguing_prev not in prevention:
        prevention.insert(0, roguing_prev)

    adv["plant_diagnosis"] = " ".join(diag_parts)
    adv["immediate_actions"] = actions
    adv["next_season_prevention"] = prevention
    if hi_hint and flagged:
        ids_hi = ", ".join(f"Cob #{c['cob_id']}" for c in flagged)
        adv["hinglish_summary"] = (
            f"Per-cob jaanch mein {ids_hi} par gambhir sadan/bimari ({worst_d:.1f}% diseased) payi gayi hai. "
            "Prabhavit bhutte aur sade paudhe ko turant khet se alag thaili mein nikal dein taaki fafundi aur mycotoxin baki swasth bhutton mein na faile."
        )

    return {
        "advisory": adv,
        "flagged_cobs_for_removal": flagged_out,
        "collective_summary": collective_summary,
    }


def format_cob_fill_summary_text(
    cob_fill_result: Optional[dict[str, Any]],
    query: str = "",
) -> str:
    """Format a concise conversational summary from Model 3 Cob-Fill v2 + Advisor output."""
    if not cob_fill_result:
        return ""
    adv = cob_fill_result.get("advisory") or {}
    if not cob_fill_result.get("assessable"):
        return (
            adv.get("plant_diagnosis")
            or cob_fill_result.get("message")
            or "No clear corn cob surface was segmented for fill percentage estimation."
        )

    f = float(cob_fill_result.get("filled_pct") or 0.0)
    e = float(cob_fill_result.get("empty_pct") or 0.0)
    d = float(cob_fill_result.get("diseased_pct") or 0.0)
    cond = adv.get("condition_label", "Corn Cob Fill Assessment")
    sev = str(adv.get("severity", "info")).upper()
    prefix = "Video Cob-Fill Summary" if cob_fill_result.get("is_video") else "Cob-Fill Assessment"

    lines = [
        f"**{prefix} — {cond} ({sev}):** Collective Filled `{f:.1f}%` | Empty `{e:.1f}%` | Diseased/Damaged `{d:.1f}%`.",
    ]

    per_cob = cob_fill_result.get("per_cob_results") or []
    flagged = cob_fill_result.get("flagged_cobs_for_removal") or []
    if per_cob:
        cob_snippets = [
            f"Cob #{c['cob_id']} (`{c['filled_pct']:.1f}%` filled, `{c['empty_pct']:.1f}%` empty, `{c['diseased_pct']:.1f}%` diseased — {c['action_tag']})"
            for c in per_cob[:8]
        ]
        lines.append("**Per-Cob Breakdown:** " + "; ".join(cob_snippets))
    if flagged:
        rem_ids = ", ".join(f"Cob #{fc['cob_id']}" for fc in flagged)
        lines.append(f"**Plant Removal Alert:** Flagged for roguing & isolation: **{rem_ids}**.")

    if adv.get("plant_diagnosis"):
        lines.append(f"**Plant Diagnosis:** {adv['plant_diagnosis']}")
    actions = adv.get("immediate_actions") or []
    if actions:
        lines.append("**Immediate Actions:** " + " ".join(actions[:2]))
    prev = adv.get("next_season_prevention") or []
    if prev:
        lines.append("**Next-Season Prevention:** " + " ".join(prev[:2]))
    if adv.get("hinglish_summary"):
        lines.append(f"**Hindi/Hinglish Summary:** {adv['hinglish_summary']}")
    return "\n\n".join(lines)
