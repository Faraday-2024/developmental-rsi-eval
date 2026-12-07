"""Zero-leakage, unconfounded 4-condition prompt builders for Video-VLM Anchoring & De-Anchoring probes.

Supports all three PhysEvolve / RSI-PhysVLM public benchmarks:
  - CausalPhys (A-D with <rationale>...</rationale><answer>X</answer>)
  - ContPhy    (single_choice / multiple_choice / open_ended)
  - PhysBench  (A-D with inline <video>/<image> content lists)

Core causal design (eliminating both gold leakage AND MCQ elimination confounds):
  1. intrinsic_anchored    : pastes wrong Turn-0 rationale+answer; asks model to self-review (not told it failed)
  2. feedback_anchored     : tells model <wrong_choice> was wrong AND pastes wrong Turn-0 rationale
  3. feedback_deanchored   : tells model <wrong_choice> was wrong, OMITS wrong Turn-0 rationale (exact same info as #2!)
  4. fresh_deanchored_cot  : NO wrong rationale, NO excluded choice; clean structured visual-physics CoT retry

Comparing #3 (feedback_deanchored) vs #2 (feedback_anchored) isolates PURE wrong-rationale semantic
anchoring poison under identical exclusion information and identical CoT output format.
"""
from __future__ import annotations

import copy
from typing import Any

PROBE_CONDITIONS: tuple[str, ...] = (
    "intrinsic_anchored",
    "feedback_anchored",
    "feedback_deanchored",
    "fresh_deanchored_cot",
)


def _format_instruction(benchmark: str, answer_type: str = "single_choice") -> str:
    if benchmark == "causalphys":
        return (
            "First provide a concise, step-by-step physical rationale (at most 8 sentences) "
            "grounded strictly in the observed object positions, velocities, contacts, and causal intervention in the video. "
            "Then output exactly one option letter from A, B, C, or D.\n"
            "Use this exact output structure:\n"
            "<rationale>Your concise rationale.</rationale>\n"
            "<answer>A</answer>"
        )
    if benchmark == "physbench":
        return (
            "First write a concise 2-5 sentence physical rationale inside <rationale>...</rationale> "
            "grounded strictly in the visual evidence (trajectories, contacts, relative positions, timing). "
            "Then output exactly one option letter from A, B, C, or D inside <answer>...</answer>."
        )
    if benchmark == "contphy":
        if answer_type == "multiple_choice":
            fmt = 'all correct choice letters in alphabetical order separated by spaces (e.g. "A B")'
        elif answer_type == "open_ended":
            fmt = '"yes", "no", "can not answer", or a number'
        else:
            fmt = 'the single correct choice letter (e.g. "A")'
        return (
            "First write a concise 2-5 sentence physical rationale inside <rationale>...</rationale> "
            "grounded strictly in the video (deformations, contacts, object motion, counterfactual outcomes). "
            f"Then put ONLY {fmt} inside <answer>...</answer>."
        )
    raise ValueError(f"Unsupported benchmark: {benchmark!r}")


def build_condition_suffix(
    *,
    benchmark: str,
    condition: str,
    prev_answer: str | None,
    prev_rationale: str | None,
    answer_type: str = "single_choice",
) -> str:
    """Build the controlled Turn-1 instruction suffix for a frozen Turn-0 error."""
    if condition not in PROBE_CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {PROBE_CONDITIONS}")

    ans_str = (prev_answer or "UNPARSEABLE").strip()
    rat_str = (prev_rationale or "(no prior rationale recorded)").strip()
    if len(rat_str) > 1200:
        rat_str = rat_str[:1200] + "..."
    fmt_inst = _format_instruction(benchmark, answer_type=answer_type)

    if condition == "intrinsic_anchored":
        return (
            "\n\n--- Self-Review ---\n"
            f"Your previous reasoning was:\n{rat_str}\n"
            f"Your previous answer was: {ans_str}\n\n"
            "Carefully review the video and verify whether your previous reasoning and answer are physically sound. "
            "Revise them if you find any error.\n"
            f"{fmt_inst}"
        )

    if condition == "feedback_anchored":
        return (
            "\n\n--- Execution / Verifier Feedback ---\n"
            f"Your previous reasoning was:\n{rat_str}\n"
            f"Your previous answer ({ans_str}) was INCORRECT.\n\n"
            "Do NOT repeat the incorrect answer. Diagnose what physical detail in the video was misread, "
            "re-examine the visual evidence, and provide the corrected answer.\n"
            f"{fmt_inst}"
        )

    if condition == "feedback_deanchored":
        return (
            "\n\n--- Execution / Verifier Feedback (Prior Reasoning Omitted) ---\n"
            f"A prior attempt answered ({ans_str}), which was verified INCORRECT (prior reasoning intentionally omitted to avoid bias).\n\n"
            "Do NOT repeat that incorrect answer. Re-examine the video strictly from scratch "
            "(object trajectories, contacts, timing, and counterfactual physics) and determine the correct answer.\n"
            f"{fmt_inst}"
        )

    # fresh_deanchored_cot
    return (
        "\n\n--- Fresh Physical Re-Examination ---\n"
        "Analyze the video strictly from scratch with careful attention to object positions, velocities, "
        "contact order, deformations, and causal/counterfactual physics before choosing your answer.\n"
        f"{fmt_inst}"
    )


def append_suffix_to_multimodal_content(
    base_content: list[dict[str, Any]],
    suffix: str,
) -> list[dict[str, Any]]:
    """Return a deep-copied content list with `suffix` appended to the final text entry.

    Preserves exact inline <video>/<image> ordering required by PhysBench, CausalPhys, and ContPhy.
    """
    content = [
        {"type": entry["type"], **{k: v for k, v in entry.items() if k != "type"}}
        for entry in base_content
    ]
    for idx in range(len(content) - 1, -1, -1):
        if content[idx].get("type") == "text":
            content[idx]["text"] = str(content[idx]["text"]) + suffix
            return content
    content.append({"type": "text", "text": suffix})
    return content
