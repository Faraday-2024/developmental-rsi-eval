import math, re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

SCORING_VERSION = "exp001-scoring-v3"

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

def numeric_answer(raw,require_marker=True):
    marked=re.findall(r"(?:^|\n)\s*####\s*("+NUMBER+r")\s*\.?\s*(?=\n|$)",raw)
    if marked:
        values={normalize_number(x) for x in marked}
        return values.pop() if len(values)==1 and None not in values else None
    boxed=re.findall(r"\\boxed\{\s*("+NUMBER+r")\s*\}",raw)
    if boxed:
        values={normalize_number(x) for x in boxed}
        return values.pop() if len(values)==1 and None not in values else None
    lines=[x.strip() for x in raw.strip().splitlines() if x.strip()]
    if not lines:
        return None
    last=lines[-1]
    bare=re.fullmatch(r"\s*("+NUMBER+r")\s*",last)
    if bare:
        return normalize_number(bare.group(1))
    # Only an explicit final conclusion with one number; never arbitrary reasoning.
    if re.search(r"\b(answer|total|therefore|thus|so)\b",last,re.I) and not re.search(r"[=<>]|\b(cannot|unsure|uncertain|unable)\b",last,re.I):
        candidates=re.findall(NUMBER,last)
        if len(candidates)==1:
            return normalize_number(candidates[0])
    return None

def arc_answer(raw,n_choices,choices=None):
    allowed=set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n_choices])
    def unique(values):
        values=set(values)
        return next(iter(values)) if len(values)==1 and values<=allowed else None
    marked=re.findall(r"(?:^|\n)\s*####\s*([A-Z])(?=[\s.)\:]|$)",raw)
    boxed=re.findall(r"\\boxed\{\s*([A-Z])\s*\}",raw)
    if marked or boxed:
        return unique(marked+boxed)
    explicit=re.findall(r"(?i:(?:the\s+)?(?:correct\s+|final\s+|best\s+)?answer)(?:\s+(?i:is)\s*:|\s+(?i:is)|\s*:)\s*\(?([A-Z])(?=[\s.)\:]|$)",raw)
    if explicit:
        return unique(explicit)
    bare=re.fullmatch(r"\s*([A-Z])\s*",raw)
    if bare:
        return unique([bare.group(1)])
    labels=re.findall(r"(?:^|\n)\s*([A-Z])[.)]",raw)
    if labels and len(set(labels))==1:
        return unique(labels)
    if labels and re.search(r"\b(therefore|thus|consequently)\b",raw,re.I):
        last=raw.strip().splitlines()[-1].strip()
        candidate=re.match(r"([A-Z])[.)]",last)
        if candidate:
            return unique([candidate.group(1)])
    if choices:
        # A parenthesized option label is accepted only when adjacent public option text agrees.
        candidates=[]
        for m in re.finditer(r"\(([A-Z])\)",raw):
            label=m.group(1)
            if label in allowed:
                prefix=re.sub(r"[^a-z0-9]+"," ",raw[:m.start()].lower()).strip()
                option=re.sub(r"[^a-z0-9]+"," ",choices[ord(label)-65].lower()).strip()
                if option and prefix.endswith(option):
                    candidates.append(label)
        if candidates:
            return unique(candidates)
    return None

def probability(raw):
    text = raw.strip()
    if not re.fullmatch(r"(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+)", text):
        return None
    value = float(text)
    return value if math.isfinite(value) and 0 <= value <= 1 else None

def score(item, raw, gold):
    parsed = numeric_answer(raw) if item["dataset"] == "gsm8k" else arc_answer(raw, len(item["choices"]), item["choices"])
    if parsed is None:
        return None, 0, "answer_format"
    if item["dataset"] == "gsm8k":
        correct = Decimal(parsed) == Decimal(gold)
    else:
        correct = parsed == gold
    return parsed, int(correct), None
