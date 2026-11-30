"""Deterministic Grounded Response Builder for Corn Phenotyping Model 3.

Composes factual, transparent natural-language answers directly from Model 3
image or video outputs without fabricating counts, confidence scores, named
diseases, or unsupported measurements.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


_DISPLAY_PART_NAMES: Dict[str, str] = {
    "leaf": "Leaf",
    "stem": "Stem",
    "silk": "Silk",
    "husk": "Husk",
    "tassel": "Tassel",
    "kernel": "Generic Kernel (experimental overlap note)",
    "filled_region": "Filled Seed Region",
    "empty_region": "Empty Seed Region",
    "underdeveloped_region": "Underdeveloped Seed Region",
    "disease_region": "Disease Region",
    "damaged_region": "Damaged Region",
}


def _pct(ratio: Optional[float]) -> str:
    if ratio is None:
        return "0.0%"
    return f"{float(ratio) * 100.0:.1f}%"


def _build_plant_parts_bullets(model3: Dict[str, Any]) -> tuple[List[str], List[str]]:
    """Return (detected_lines, absent_names) for supported plant-part segmentation."""
    parts = model3.get("plant_parts") or {}
    supported_order = ("leaf", "stem", "silk", "husk", "tassel")
    detected_lines: List[str] = []
    absent_names: List[str] = []

    for key in supported_order:
        entry = parts.get(key) or {}
        area_px = int(entry.get("mask_area_pixels") or 0)
        comp = int(entry.get("component_count") or 0)
        area_ratio = float(entry.get("area_ratio") or 0.0)
        label = _DISPLAY_PART_NAMES.get(key, key.title())
        if area_px > 0 and entry.get("status") == "available":
            detected_lines.append(
                f"• **{label}**: {comp} estimated connected region(s) covering {_pct(area_ratio)} of the frame"
            )
        else:
            absent_names.append(label.lower())
    return detected_lines, absent_names


def build_model3_response_text(
    query: str,
    model3: Optional[Dict[str, Any]],
    is_video: bool = False,
) -> str:
    """Format grounded Model 3 phenotyping results for the conversational UI."""
    if not model3:
        return "Model 3 corn phenotyping did not return results for this request."

    status = model3.get("status", "")
    if status == "unavailable":
        return str(
            model3.get("message")
            or "Model 3 (Corn Phenotyping) checkpoint is currently unavailable on this server."
        )

    if status == "not_suitable_for_corn_phenotyping":
        reason = model3.get("suitability_reason") or model3.get("message") or (
            "The uploaded media does not appear to contain a suitable corn specimen."
        )
        return (
            f"**Not Suitable for Corn Phenotyping:** {reason}\n\n"
            "No corn ear counts, seed-region ratios, or plant-part metrics were estimated. "
            "Please upload a clear image or video showing corn plants, ears, tassels, leaves, stems, or cob seed surfaces."
        )

    if status == "error":
        return str(model3.get("message") or "Model 3 phenotyping failed to analyze the uploaded media.")

    q_lower = (query or "").strip().lower()
    lines: List[str] = []

    suitability_warning = model3.get("suitability_warning")
    if suitability_warning:
        lines.append(f"*Suitability Note:* {suitability_warning}")

    if is_video:
        unique_ears = int(model3.get("unique_ear_count") or 0)
        provisional_ears = int(model3.get("provisional_ear_count") or unique_ears)
        frames_proc = int(model3.get("frames_processed") or 0)
        sample_fps = float(model3.get("sample_fps") or 0.0)
        track_sum = model3.get("tracking_summary") or {}
        per_frame_counts = model3.get("per_frame_ear_counts") or []
        min_f = min(per_frame_counts) if per_frame_counts else 0
        max_f = max(per_frame_counts) if per_frame_counts else 0

        lines.append(
            f"**Corn Video Tracking (Model 3):** Detected **{unique_ears}** confirmed unique tracked corn ear(s) "
            f"across {frames_proc} sampled frame(s) (per-frame raw ear detections ranged from {min_f} to {max_f})."
        )
        if provisional_ears > unique_ears:
            lines.append(
                f"• Unconfirmed single-frame / short-lived ear candidates: {provisional_ears - unique_ears} "
                f"(excluded from confirmed track total to prevent double-counting)."
            )
        re_ids = int(track_sum.get("re_identified_after_occlusion") or 0)
        if re_ids > 0:
            lines.append(f"• Re-identified after brief occlusion/motion: {re_ids} track(s).")

        # Summarize dominant plant parts & peak pathology observed across sampled frames
        agg_parts = model3.get("aggregated_plant_parts") or {}
        visible_parts = [
            f"{_DISPLAY_PART_NAMES.get(k, k)} (up to {v.get('max_components', 0)} est. regions, peak {_pct(v.get('max_area_ratio'))})"
            for k, v in agg_parts.items()
            if (v.get("frames_present") or 0) > 0
        ]
        if visible_parts:
            lines.append("**Visible Corn Plant Parts Across Sampled Frames (Segmentation Estimates):**")
            for vp in visible_parts:
                lines.append(f"• {vp}")

        peak_path = model3.get("peak_pathology") or {}
        dis_cov = float(peak_path.get("disease_region_max_coverage") or 0.0)
        dmg_cov = float(peak_path.get("damaged_region_max_coverage") or 0.0)
        if dis_cov > 0 or dmg_cov > 0:
            lines.append("**Pathology / Damage Regions Observed in Video:**")
            if dis_cov > 0:
                lines.append(
                    f"• **Disease Region** (spatial localization only — no pathogen name): peak {_pct(dis_cov)} frame coverage"
                )
            if dmg_cov > 0:
                lines.append(
                    f"• **Damaged Region** *(domain-limited in v1)*: peak {_pct(dmg_cov)} frame coverage"
                )

        if sample_fps > 0:
            lines.append(
                f"*Sampling Caveat:* Multi-frame ear tracking ran on sampled frames (~{sample_fps:.1f} fps). "
                "Rapid camera movement, blur, or prolonged occlusion between sampled frames can cause missed detections or track fragmentation."
            )
        lines.append(
            "*Capability Limits:* Ear counts use FCOS object detection with tracking IDs; other plant parts use segmentation connected components without count confidence; per-ear seed fill % and whole-plant detection are disabled."
        )
        return "\n\n".join(lines)

    # Single-image response formatting
    ear_count = int(model3.get("ear_count") or 0)
    ear_dets = model3.get("ear_detections") or []
    parts_detected, parts_absent = _build_plant_parts_bullets(model3)
    seed_fill = model3.get("visible_cob_surface_fill") or {}
    seed_regions = model3.get("seed_regions") or {}
    pathology = model3.get("pathology") or {}

    asks_ears = bool(re.search(r"\b(ears?|cobs?|how many)\b", q_lower))
    asks_parts = bool(re.search(r"\b(plant\s+parts?|leaves|leaf|stems?|stalks?|tassels?|silks?|husks?|buds?)\b", q_lower))
    asks_seed = bool(re.search(r"\b(seed|filled|empty|underdeveloped|kernel|fill)\b", q_lower))
    asks_damage = bool(re.search(r"\b(damag\w*|disease\s+regions?|lesion\w*)\b", q_lower))

    # Lead summary focused directly on user's question (or full summary for general analysis)
    general_analysis = not (asks_ears or asks_parts or asks_seed or asks_damage)

    if asks_ears or general_analysis:
        if ear_count > 0:
            confs = ", ".join(f"{float(d.get('confidence', 0.0)) * 100:.1f}%" for d in ear_dets)
            lines.append(
                f"**Corn Ear Detection (Model 3 FCOS):** Detected **{ear_count}** corn ear(s) "
                f"(detection confidence: {confs})."
            )
        else:
            lines.append(
                "**Corn Ear Detection (Model 3 FCOS):** **0** corn ears detected above the validation-tuned score threshold."
            )

    if asks_parts or general_analysis:
        if parts_detected:
            lines.append(
                "**Supported Plant Parts (Segmentation Connected-Component Estimates):**\n"
                + "\n".join(parts_detected)
                + (
                    f"\n• Not detected in this image: {', '.join(parts_absent)}."
                    if parts_absent
                    else ""
                )
                + "\n*Note:* Plant-part counts are estimated connected foreground regions (min area filtered), not calibrated object-detector confidence scores."
            )
        else:
            lines.append(
                "**Supported Plant Parts:** None of `leaf`, `stem`, `silk`, `husk`, or `tassel` showed significant foreground segmentation in this image."
            )
        if re.search(r"\bbuds?\b", q_lower):
            lines.append("*Note on `bud`:* Bud is not an established supported class in Corn Model 3 v1.")
        if re.search(r"\bwhole\s+plant\b|\bplant\b", q_lower):
            lines.append("*Whole-Plant Detection:* Disabled in Model 3 v1 (`disabled_no_annotations`).")

    if asks_seed or general_analysis:
        filled = seed_regions.get("filled_region") or {}
        empty = seed_regions.get("empty_region") or {}
        underdev = seed_regions.get("underdeveloped_region") or {}

        seed_bullets = []
        if int(filled.get("mask_area_pixels") or 0) > 0:
            seed_bullets.append(
                f"• **Filled Seed Region**: {int(filled.get('component_count') or 0)} estimated region(s), "
                f"{_pct(filled.get('area_ratio'))} image coverage"
            )
        else:
            seed_bullets.append("• **Filled Seed Region**: 0.0% detected")

        if int(empty.get("mask_area_pixels") or 0) > 0:
            seed_bullets.append(
                f"• **Empty Seed Region**: {int(empty.get('component_count') or 0)} estimated region(s), "
                f"{_pct(empty.get('area_ratio'))} image coverage"
            )
        else:
            seed_bullets.append("• **Empty Seed Region**: 0.0% detected")

        if int(underdev.get("mask_area_pixels") or 0) > 0 or "underdeveloped" in q_lower:
            seed_bullets.append(
                f"• **Underdeveloped Seed Region** *(experimental / unreliable in v1 — low Dice)*: "
                f"{int(underdev.get('component_count') or 0)} region(s), {_pct(underdev.get('area_ratio'))} image coverage"
            )

        lines.append("**Seed Region Segmentation (Mutually Exclusive Pixel Classification):**\n" + "\n".join(seed_bullets))

        if seed_fill.get("status") == "assessable":
            lines.append(
                f"**Visible Cob-Surface Seed Ratios (Approximate):** "
                f"Filled {seed_fill.get('filled_percentage', 0):.1f}% | "
                f"Empty {seed_fill.get('empty_percentage', 0):.1f}% | "
                f"Underdeveloped *(experimental)* {seed_fill.get('underdeveloped_percentage', 0):.1f}%.\n"
                "*Caveat:* This reflects only the visible segmented cob area; per-ear kernel fill % remains `per_ear_fill_not_assessable`."
            )
        else:
            reason = seed_fill.get("reason") or "Visible cob seed surface could not be isolated cleanly."
            lines.append(
                f"**Per-Ear Seed-Fill %:** `per_ear_fill_not_assessable` ({reason})"
            )

    if asks_damage or general_analysis:
        dis = pathology.get("disease_region") or {}
        dmg = pathology.get("damaged_region") or {}
        path_lines = []
        if int(dis.get("mask_area_pixels") or 0) > 0:
            path_lines.append(
                f"• **Disease Region** *(spatial localization only; does not identify a specific pathogen)*: "
                f"{int(dis.get('component_count') or 0)} estimated region(s), {_pct(dis.get('area_ratio'))} coverage"
            )
        else:
            path_lines.append("• **Disease Region**: No notable diseased surface area segmented.")

        if int(dmg.get("mask_area_pixels") or 0) > 0:
            path_lines.append(
                f"• **Damaged Region** *(domain-limited / low Dice in Model 3 v1)*: "
                f"{int(dmg.get('component_count') or 0)} estimated region(s), {_pct(dmg.get('area_ratio'))} coverage"
            )
        elif asks_damage:
            path_lines.append(
                "• **Damaged Region** *(domain-limited in Model 3 v1)*: 0.0% detected above threshold."
            )

        lines.append("**Damage & Disease Region Localization:**\n" + "\n".join(path_lines))

    return "\n\n".join(lines)
