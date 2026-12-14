"""Option parser used by SimPhys."""
import re


def parse_option_letter_strict(raw: str) -> str | None:
    """Strict option parser (Codex 2026-12-13 fix): ONLY accepts explicit 'Answer: <A-D>'
    or a standalone final-line letter. NEVER falls back to arbitrary capital letters in prose!
    """
    if not raw:
        return None
    m = re.findall(r"(?:Answer|Final Answer|Option)\s*[:：]\s*\(?([A-D])\)?", raw, flags=re.IGNORECASE)
    if m:
        return m[-1].upper()
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    if lines:
        m2 = re.match(r"^\(?([A-D])\)?[\.\s]?$", lines[-1], flags=re.IGNORECASE)
        if m2:
            return m2.group(1).upper()
    return None
