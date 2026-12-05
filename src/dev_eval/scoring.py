import math, re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/\d+)?"

def normalize_number(text):
    value = text.strip().replace(",", "").replace("$", "")
    try:
        if "/" in value:
            result = Fraction(value)
            return str(Decimal(result.numerator) / Decimal(result.denominator))
        number = Decimal(value)
        if not number.is_finite():
            return None
        return str(number.normalize())
    except (ValueError, InvalidOperation, ZeroDivisionError):
        return None

def numeric_answer(raw, require_marker=True):
    # Frozen strict final-answer format. Never take an incidental reasoning number.
    match = re.search(r"(?:^|\n)\s*####\s*("+NUMBER+r")\s*\.?\s*$", raw)
    if not match and not require_marker:
        match = re.fullmatch(r"\s*("+NUMBER+r")\s*", raw)
    return normalize_number(match.group(1)) if match else None

def arc_answer(raw, n_choices):
    match = re.search(r"(?:^|\n)\s*####\s*([A-Z])\s*\.?\s*$", raw)
    if not match:
        match = re.fullmatch(r"\s*([A-Z])\s*", raw)
    value = match.group(1) if match else None
    return value if value in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n_choices]) else None

def probability(raw):
    text = raw.strip()
    if not re.fullmatch(r"(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+)", text):
        return None
    value = float(text)
    return value if math.isfinite(value) and 0 <= value <= 1 else None

def score(item, raw, gold):
    parsed = numeric_answer(raw) if item["dataset"] == "gsm8k" else arc_answer(raw, len(item["choices"]))
    if parsed is None:
        return None, 0, "answer_format"
    if item["dataset"] == "gsm8k":
        correct = Decimal(parsed) == Decimal(gold)
    else:
        correct = parsed == gold
    return parsed, int(correct), None
