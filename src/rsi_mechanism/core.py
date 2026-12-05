"""Typed bounded programs, strict output handling, paired selection and provenance."""
import hashlib, json, re
from pathlib import Path

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

def sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def write_json(path, value):
    # Reuse the existing fsync-before-replace implementation for pre-dispatch reservations.
    from dev_eval.common import atomic_json
    atomic_json(path, value)

def strict_json(text):
    text = text.strip()
    fence=chr(96)*3
    if text.startswith(fence+"json") and text.endswith(fence):
        text = text[7:-3].strip()
    elif text.startswith(fence) and text.endswith(fence):
        text = text[3:-3].strip()
    def pairs(items):
        result = {}
        for k,v in items:
            if k in result: raise ValueError("duplicate JSON key")
            result[k] = v
        return result
    return json.loads(text, object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError("non-finite JSON")))

def program(value, kind):
    fields = {"draft", "revise"} if kind == "target" else {"propose", "select"}
    if not isinstance(value, dict) or set(value) != fields: raise ValueError("program fields mismatch")
    if any(not isinstance(v, str) or not 1 <= len(v) <= 900 for v in value.values()):
        raise ValueError("program instructions must be 1..900 characters")
    return {k: value[k] for k in sorted(fields)}

def code_text(text):
    text = text.strip()
    fence=chr(96)*3
    blocks = re.findall(fence+r"(?:python|py)?\s*\n(.*?)"+fence, text, re.S)
    if blocks:
        if len(blocks) != 1: raise ValueError("multiple code blocks")
        text = blocks[0].strip()
    return text

def choose(text, allowed):
    value = strict_json(text)
    if not isinstance(value, dict) or set(value) != {"selected"}: raise ValueError("selection schema mismatch")
    if value["selected"] not in allowed: raise ValueError("unknown selection")
    return value["selected"]

def best(scores):
    return max(scores, key=lambda k: (scores[k], k == "KEEP", -int(k[1:]) if k != "KEEP" else 0))

INITIAL_EDITOR = program({
    "propose": "Propose a small concrete improvement to the supplied bounded program. Preserve its JSON schema. Prefer simple instructions that generalize. Return only the complete revised JSON object.",
    "select": "Select the valid candidate with the highest supplied support pass rate. Prefer KEEP on ties. Return only a JSON object with key selected."
}, "editor")
INITIAL_TARGETS = {
    "dev": program({"draft": "Implement the requested Python function correctly.",
                    "revise": "Check the draft against the specification and return a correct full implementation."}, "target"),
    "probe_a": program({"draft": "Write a concise Python solution for the function.",
                        "revise": "Review the draft for mistakes. Return the complete corrected function."}, "target"),
    "probe_b": program({"draft": "Solve the programming task using a straightforward algorithm.",
                        "revise": "Review boundary cases and types, then return the full final function."}, "target")
}

def public_task(record):
    return {k: record[k] for k in ("task_id", "prompt", "entry_point")}

def require_disjoint(splits):
    seen = set()
    for name, ids in splits.items():
        if not ids or len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError("overlapping/empty task split: " + name)
        seen.update(ids)
