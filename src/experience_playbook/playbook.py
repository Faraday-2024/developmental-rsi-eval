"""Stage-1 error attribution, generalizable rule distillation, consolidation, and matched raw-trace control."""
import json
import re


EXTRACT_SYSTEM = (
    "You are an expert Python debugging analyst. Extract 1 to 2 generalizable, "
    "reusable programming or verification rules from a concrete bug or missed edge case. "
    "Never mention task-specific function names, variable names, or problem IDs. "
    "Return ONLY a JSON array of objects with keys: when, rule, anti_pattern."
)

CONSOLIDATE_SYSTEM = (
    "You are a senior software engineer curating a concise verification checklist. "
    "Merge redundant rules, discard vague platitudes, and keep at most {max_rules} sharp, "
    "actionable, non-overlapping rules. Return ONLY a JSON array of objects with keys: when, rule, anti_pattern."
)


def _strip_json_fences(text: str) -> list:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S | re.I)
    if m:
        s = m.group(1).strip()
    # Try direct parse, else locate first '[' .. last ']'
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        l, r = s.find("["), s.rfind("]")
        if l == -1 or r <= l:
            return []
        try:
            obj = json.loads(s[l:r + 1])
        except json.JSONDecodeError:
            return []
    return obj if isinstance(obj, list) else []


def sanitize_rule(item: dict, forbidden_terms: set[str] | None = None) -> dict | None:
    if not isinstance(item, dict):
        return None
    when = str(item.get("when", "")).strip()
    rule = str(item.get("rule", "")).strip()
    anti = str(item.get("anti_pattern", "")).strip()
    if not when or not rule:
        return None
    if len(when) > 180 or len(rule) > 260 or len(anti) > 220:
        return None
    combined = f"{when} {rule} {anti}".lower()
    if "humaneval" in combined:
        return None
    if forbidden_terms:
        for term in forbidden_terms:
            if len(term) >= 5 and term.lower() in combined:
                return None
    return {"when": when, "rule": rule, "anti_pattern": anti}


def format_failure_summary(grade: dict) -> str:
    ff = grade.get("first_failure") or {}
    kind = ff.get("kind", grade.get("status", "unknown"))
    parts = [f"status={grade.get('status')} ({grade.get('passed_tests', 0)}/{grade.get('total_tests', 0)} passed)", f"kind={kind}"]
    if "args" in ff:
        parts.append(f"args={ff['args']}")
    if "expected" in ff:
        parts.append(f"expected={ff['expected']}")
    if "actual" in ff:
        parts.append(f"actual={ff['actual']}")
    if "error_type" in ff:
        parts.append(f"error={ff['error_type']}: {ff.get('message', '')}")
    elif "message" in ff and ff["message"]:
        parts.append(f"detail={ff['message']}")
    return " | ".join(parts)


def extract_rules_from_episode(backend, task: dict, turns: list[dict], strong_final: dict, call_logger) -> tuple[list[dict], dict | None]:
    """Distill 1-2 generalizable rules whenever Stage 1 had a turn-0 failure or missed strong edge cases."""
    t0_weak = turns[0]["weak"]
    final_turn = turns[-1]
    if t0_weak["pass"] and strong_final["pass"]:
        return [], None

    failure_context = []
    if not t0_weak["pass"]:
        failure_context.append("Initial attempt failed public tests: " + format_failure_summary(t0_weak))
    if final_turn["weak"]["pass"] and not strong_final["pass"]:
        failure_context.append("Passed basic tests, but FAILED hidden edge-case tests: " + format_failure_summary(strong_final))
    elif not final_turn["weak"]["pass"]:
        failure_context.append("Final attempt still failed: " + format_failure_summary(final_turn["weak"]))

    user_prompt = (
        f"Problem specification:\n{task['prompt']}\n\n"
        f"Initial implementation:\n```python\n{turns[0]['weak'].get('source') or turns[0]['raw'][:800]}\n```\n\n"
        + "\n".join(failure_context)
        + (f"\n\nWorking repaired implementation:\n```python\n{final_turn['weak']['source']}\n```"
           if final_turn["weak"]["pass"] and len(turns) > 1 else "")
        + "\n\nDistill 1 to 2 general rules that prevent this class of mistake on future unseen problems. "
          "Do NOT mention the function name or problem specifics."
    )
    messages = [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": user_prompt}]
    resp = backend.generate(messages, max_new_tokens=384, temperature=0.0, seed=42)
    call_logger("stage1_extract", task["task_id"], 0, messages, resp)

    parsed = _strip_json_fences(resp["text"])
    forbidden = {task["entry_point"]}
    rules = []
    for item in parsed[:3]:
        clean = sanitize_rule(item, forbidden_terms=forbidden)
        if clean:
            rules.append(clean)

    raw_trace_snippet = (
        f"[Failure example] {'; '.join(failure_context)[:320]}\n"
        f"Code snippet: {(turns[0]['weak'].get('source') or '')[:220]}"
    )
    return rules, {"task_id": task["task_id"], "snippet": raw_trace_snippet}


def consolidate_playbook(backend, raw_rules: list[dict], call_logger, max_rules: int = 12) -> list[dict]:
    if not raw_rules:
        return []
    # Deduplicate exact texts first
    dedup = []
    seen = set()
    for r in raw_rules:
        key = r["rule"].lower().strip()
        if key not in seen:
            seen.add(key)
            dedup.append(r)

    if len(dedup) <= max_rules:
        return dedup

    sys_prompt = CONSOLIDATE_SYSTEM.format(max_rules=max_rules)
    user_prompt = (
        f"Merge redundant rules from these {len(dedup)} candidate rules into at most {max_rules} high-signal rules:\n"
        + json.dumps(dedup, ensure_ascii=False, indent=2)
    )
    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
    resp = backend.generate(messages, max_new_tokens=1024, temperature=0.0, seed=42)
    call_logger("stage1_consolidate", "ALL", 0, messages, resp)

    parsed = _strip_json_fences(resp["text"])
    curated = []
    for item in parsed[:max_rules]:
        clean = sanitize_rule(item)
        if clean:
            curated.append(clean)
    return curated if curated else dedup[:max_rules]


def format_playbook_block(rules: list[dict]) -> str:
    if not rules:
        return ""
    lines = ["## Learned Problem-Solving & Verification Checklist (apply before finalizing code)"]
    for i, r in enumerate(rules, 1):
        anti = f" Avoid: {r['anti_pattern']}" if r.get("anti_pattern") else ""
        lines.append(f"{i}. When {r['when']}: {r['rule']}{anti}")
    return "\n".join(lines)


def format_matched_raw_trace(raw_traces: list[dict], target_char_len: int) -> str:
    """Build a raw failure-snippet block matched in character length to the distilled playbook."""
    if target_char_len <= 0 or not raw_traces:
        return ""
    header = "## Prior Coding Failure & Trace Snippets (raw reference log)\n"
    body = "\n---\n".join(t["snippet"] for t in raw_traces)
    if len(header) + len(body) < target_char_len:
        # Repeat non-empty snippets deterministically if short, then slice exact length
        while len(header) + len(body) < target_char_len:
            body += "\n---\n" + body
    combined = header + body
    return combined[:target_char_len]