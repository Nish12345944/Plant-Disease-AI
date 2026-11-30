"""Grounded Natural-Language Response Builder for Model 3.1 (Corn Cob, Tomato & Apple Detection)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def _detect_hi_latn(query: str) -> bool:
    q = (query or "").lower()
    markers = (
        "kitne", "kitna", "bhutta", "bhutte", "bhutton", "makka", "makke",
        "tamatar", "tamatr", "seb", "sebon", "gino", "batao", "dikh", "hain", "hai", "mein", "karo", "chahiye",
    )
    return any(f" {m} " in f" {q} " for m in markers)


def _format_count_phrase(corn_cnt: int, tom_cnt: int, app_cnt: int, target_class: Optional[str]) -> str:
    if target_class == "apple":
        noun = "apple" if app_cnt == 1 else "apples"
        return f"**{app_cnt} {noun}**"
    if target_class == "tomato":
        noun = "tomato" if tom_cnt == 1 else "tomatoes"
        return f"**{tom_cnt} {noun}**"
    if target_class == "corn_cob":
        noun = "corn cob" if corn_cnt == 1 else "corn cobs"
        return f"**{corn_cnt} {noun}**"

    parts: List[str] = []
    if corn_cnt > 0:
        parts.append(f"**{corn_cnt} {'corn cob' if corn_cnt == 1 else 'corn cobs'}**")
    if tom_cnt > 0:
        parts.append(f"**{tom_cnt} {'tomato' if tom_cnt == 1 else 'tomatoes'}**")
    if app_cnt > 0:
        parts.append(f"**{app_cnt} {'apple' if app_cnt == 1 else 'apples'}**")

    if len(parts) > 1:
        total = corn_cnt + tom_cnt + app_cnt
        joined = f"{', '.join(parts[:-1])}, and {parts[-1]}" if len(parts) == 3 else f"{parts[0]} and {parts[1]}"
        return f"{joined} (**{total} total**)"
    if len(parts) == 1:
        return parts[0]
    return "**0 objects**"


def build_cob_count_response_text(
    query: str,
    cob_result: Optional[Dict[str, Any]],
    is_video: bool = False,
) -> str:
    """Format grounded Model 3.1 corn-cob, tomato, and apple detection & counting results."""
    if not cob_result:
        return "Model 3.1 detection did not return results for this input."

    status = str(cob_result.get("status", ""))
    if status == "unavailable":
        return str(
            cob_result.get("message")
            or "Model 3.1 detector checkpoint is currently unavailable on this server."
        )
    if status == "error":
        return str(
            cob_result.get("message")
            or "Model 3.1 counting encountered an error while processing the media."
        )
    if status == "not_suitable_for_corn_cob_counting":
        reason = cob_result.get("suitability_reason") or cob_result.get("message") or (
            "The uploaded media could not be validated for detection and counting."
        )
        return (
            f"**Input Validation Notice:** {reason}\n\n"
            "No corn cobs, tomatoes, or apples were counted. Please upload a clear image or video."
        )

    hi_hint = _detect_hi_latn(query)
    target_class = cob_result.get("target_class")
    lines: List[str] = []

    if is_video:
        u_counts = cob_result.get("unique_counts_by_class") or {}
        unique_total = int(cob_result.get("unique_total_count") or cob_result.get("unique_cob_count") or 0)
        unique_corn = int(u_counts.get("corn_cob", cob_result.get("unique_corn_cobs", unique_total if target_class == "corn_cob" or target_class is None and not u_counts else 0)))
        unique_tom = int(u_counts.get("tomato", cob_result.get("unique_tomatoes", unique_total if target_class == "tomato" else 0)))
        unique_app = int(u_counts.get("apple", cob_result.get("unique_apples", unique_total if target_class == "apple" else 0)))
        provisional = int(cob_result.get("provisional_cob_count") or 0)
        frames_proc = int(cob_result.get("frames_processed") or 0)
        sample_fps = float(cob_result.get("sample_fps") or 0.0)
        track_sum = cob_result.get("tracking_summary") or {}
        recovered = int(track_sum.get("re_identified_after_occlusion") or 0)
        per_frame = cob_result.get("per_frame_cob_counts") or []
        peak_f = max(per_frame) if per_frame else 0

        if unique_total == 0 and provisional == 0:
            zero_target = "apples" if target_class == "apple" else ("tomatoes" if target_class == "tomato" else "corn cobs")
            lines.append(
                f"I analyzed **{frames_proc} sampled frames** ({sample_fps:.1f} fps) from this video "
                f"using **Model 3.1 (Multi-Crop Detector + Multi-Frame Tracker)** and detected **0 {zero_target}**."
            )
            if hi_hint:
                if target_class == "apple":
                    lines.append("Is video mein koi saaf seb (apple) detect nahi hua.")
                elif target_class == "tomato":
                    lines.append("Is video mein koi saaf tamatar detect nahi hua.")
                else:
                    lines.append("Is video mein koi saaf makke ka bhutta detect nahi hua.")
        else:
            phrase = _format_count_phrase(unique_corn, unique_tom, unique_app, target_class)
            lines.append(
                f"Detected {phrase} unique tracked object(s) across the video "
                f"(analyzed {frames_proc} sampled frames at {sample_fps:.1f} fps; peak single-frame count: {peak_f})."
            )
            if hi_hint:
                if target_class == "apple":
                    lines.append(f"Is video mein kul **{unique_app} alag-alag seb (apples)** track kiye gaye hain.")
                elif target_class == "tomato":
                    lines.append(f"Is video mein kul **{unique_tom} alag-alag tamatar (tomatoes)** track kiye gaye hain.")
                elif target_class == "corn_cob" or (unique_tom == 0 and unique_app == 0):
                    lines.append(f"Is video mein kul **{unique_corn} alag-alag bhutte (corn cobs)** track kiye gaye hain.")
                else:
                    hi_parts = []
                    if unique_corn > 0:
                        hi_parts.append(f"**{unique_corn} bhutte**")
                    if unique_tom > 0:
                        hi_parts.append(f"**{unique_tom} tamatar**")
                    if unique_app > 0:
                        hi_parts.append(f"**{unique_app} seb**")
                    lines.append(f"Is video mein {' aur '.join(hi_parts)} track kiye gaye hain.")
            if provisional > 0:
                lines.append(
                    f"• *Transient/unconfirmed detections (single-frame only):* {provisional} low-persistence candidate(s) did not reach multi-frame confirmation."
                )
            if recovered > 0:
                lines.append(
                    f"• *Occlusion recovery:* {recovered} track(s) were re-identified after temporary occlusion without double-counting."
                )

        note = cob_result.get("uncertainty_note")
        if note:
            lines.append(f"• *Note:* {note}")
        return "\n".join(lines)

    # Single-image response
    total_cnt = int(cob_result.get("total_count") or cob_result.get("cob_count") or 0)
    c_map = cob_result.get("counts_by_class") or {}
    corn_cnt = int(c_map.get("corn_cob", cob_result.get("corn_cob_count", total_cnt if target_class == "corn_cob" or (target_class is None and not c_map) else 0)))
    tom_cnt = int(c_map.get("tomato", cob_result.get("tomato_count", total_cnt if target_class == "tomato" else 0)))
    app_cnt = int(c_map.get("apple", cob_result.get("apple_count", total_cnt if target_class == "apple" else 0)))
    detections = cob_result.get("cob_detections") or []
    unc_status = cob_result.get("uncertainty_status", "confident")

    if total_cnt == 0:
        zero_target = "apples" if target_class == "apple" else ("tomatoes" if target_class == "tomato" else "corn cobs")
        lines.append(
            f"Using **Model 3.1 (Multi-Crop Detection & Counting)**, **0 {zero_target}** are detected in this image."
        )
        if hi_hint:
            if target_class == "apple":
                lines.append("Is photo mein koi seb (apple) detect nahi hua.")
            elif target_class == "tomato":
                lines.append("Is photo mein koi tamatar (tomato) detect nahi hua.")
            else:
                lines.append("Is photo mein koi corn cob (bhutta) detect nahi hua.")
        return "\n".join(lines)

    phrase = _format_count_phrase(corn_cnt, tom_cnt, app_cnt, target_class)
    verb = "is" if total_cnt == 1 else "are"
    lines.append(f"There {verb} {phrase} visible in this image.")
    if hi_hint:
        if target_class == "apple":
            lines.append(f"Is image mein **{app_cnt} seb (apples)** dikh rahe hain.")
        elif target_class == "tomato":
            lines.append(f"Is image mein **{tom_cnt} tamatar (tomatoes)** dikh rahe hain.")
        elif target_class == "corn_cob" or (tom_cnt == 0 and app_cnt == 0):
            lines.append(f"Is image mein **{corn_cnt} bhutte (corn cobs)** dikh rahe hain.")
        else:
            hi_parts = []
            if corn_cnt > 0:
                hi_parts.append(f"**{corn_cnt} bhutte (corn cobs)**")
            if tom_cnt > 0:
                hi_parts.append(f"**{tom_cnt} tamatar (tomatoes)**")
            if app_cnt > 0:
                hi_parts.append(f"**{app_cnt} seb (apples)**")
            lines.append(f"Is image mein {' aur '.join(hi_parts)} dikh rahe hain.")

    conf_items = []
    for det in detections[:15]:
        lbl = det.get("label") or f"Object #{det.get('cob_id', '')}"
        conf = float(det.get("confidence") or 0.0)
        conf_items.append(f"• **{lbl}** — confidence {conf * 100.0:.1f}%")
    if detections:
        lines.extend(conf_items)
        if len(detections) > 15:
            lines.append(f"• ... plus {len(detections) - 15} additional detection(s).")

    if unc_status == "low_confidence_borderline":
        lines.append(
            "*Note:* One or more detections had borderline confidence due to occlusion, heavy overlap, or clutter."
        )
    return "\n".join(lines)
