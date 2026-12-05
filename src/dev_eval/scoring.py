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
    # Explicit unique markers, a unique boxed number, or an entirely numeric reply.
    marked = re.findall(r"(?:^|\n)\s*####\s*("+NUMBER+r")\s*\.?\s*(?=\n|$)", raw)
    if marked:
        values={normalize_number(x) for x in marked}
        return values.pop() if len(values)==1 and None not in values else None
    boxed = re.findall(r"\\boxed\{\s*("+NUMBER+r")\s*\}",raw)
    if boxed:
        values={normalize_number(x) for x in boxed}
        return values.pop() if len(values)==1 and None not in values else None
    bare = re.fullmatch(r"\s*("+NUMBER+r")\s*",raw)
    return normalize_number(bare.group(1)) if bare else None

def arc_answer(raw,n_choices):
    allowed=set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n_choices])
    marked=re.findall(r"(?:^|\n)\s*####\s*([A-Z])(?=[\s.)\:]|$)",raw)
    if marked:
        unique=set(marked)
        return next(iter(unique)) if len(unique)==1 and unique<=allowed else None
    bare=re.fullmatch(r"\s*([A-Z])\s*",raw)
    if bare:
        return bare.group(1) if bare.group(1) in allowed else None
    # Explicit leading option label; reject an echoed list or conflicting labels.
    lead=re.match(r"^\s*([A-Z])(?:[.)]|\s*\n)",raw)
    labels=set(re.findall(r"(?:^|\n)\s*([A-Z])(?:[.)]|\s*(?=\n|$))",raw))
    return lead.group(1) if lead and len(labels)==1 and labels<=allowed else None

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
