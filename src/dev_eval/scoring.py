import math,re
from decimal import Decimal,InvalidOperation
from fractions import Fraction

SCORING_VERSION="exp001-scoring-v4"
NUMBER=r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/\d+)?"
REFUSAL=re.compile(r"\b(?:cannot (?:determine|answer|decide)|can[' ]?t (?:determine|answer|decide)|(?:do not|don't) know|unable to (?:answer|determine|decide)|insufficient information|not enough information|no (?:single|definite) answer)\b",re.I)
DENIAL=re.compile(r"\b(?:not|isn't|is not|cannot be)\s*\$?("+NUMBER+r")(?=\s|[.,;}]|$)",re.I)

def normalize_number(text):
    value=text.strip().replace(",","").replace("$","").replace("\u2212","-")
    try:
        if "/" in value:
            f=Fraction(value)
            return str((Decimal(f.numerator)/Decimal(f.denominator)).normalize())
        n=Decimal(value)
        return str(n.normalize()) if n.is_finite() else None
    except (ValueError,InvalidOperation,ZeroDivisionError):
        return None

def _result(candidates,negative,refused,allowed=None):
    values=set(candidates)
    if refused:
        return dict(value=None,status="refused",candidates=sorted(x for x in values if x is not None))
    if None in values or (allowed is not None and not values<=allowed):
        return dict(value=None,status="invalid",candidates=sorted(x for x in values if x is not None))
    if len(values)>1 or values.intersection(negative):
        return dict(value=None,status="ambiguous",candidates=sorted(values))
    if len(values)==1:
        return dict(value=next(iter(values)),status="ok",candidates=sorted(values))
    return dict(value=None,status="negated" if negative else "invalid",candidates=[])

def reference_numeric_answer(raw):
    lines=[s.strip() for s in raw.splitlines() if s.strip()]
    match=re.fullmatch(r"####\s*("+NUMBER+r")\s*",lines[-1]) if lines else None
    return normalize_number(match.group(1)) if match else None

def parse_numeric(raw):
    text=raw.replace("**","").replace("\u2212","-")
    candidates=[normalize_number(s) for s in re.findall(r"(?:^|\n)\s*####\s*\$?("+NUMBER+r")\s*\.?\s*(?=\n|$)",text)]
    candidates += [normalize_number(s) for s in re.findall(r"\\boxed\{\s*\$?("+NUMBER+r")\s*\}",text)]
    explicit=re.compile(r"(?i:\b(?:the\s+)?(?:(?:final|correct|numerical)\s+)?answer)\s*(?::|(?i:is)\b\s*:?)\s*(?P<neg>(?i:not)\s+)?\$?(?P<num>"+NUMBER+r")(?=\s|[.,;}]|$)")
    negative={normalize_number(s) for s in DENIAL.findall(text)}
    for match in explicit.finditer(text):
        value=normalize_number(match.group("num"))
        if match.group("neg"):
            negative.add(value)
        else:
            candidates.append(value)
    lines=[s.strip() for s in text.splitlines() if s.strip()]
    if lines:
        last=lines[-1]
        bare=re.fullmatch(r"\$?("+NUMBER+r")\s*",last)
        if bare:
            if len(lines)>1 and re.search(r"\bnot\b.*\banswer\b",lines[-2],re.I):
                negative.add(normalize_number(bare.group(1)))
            candidates.append(normalize_number(bare.group(1)))
        elif re.search(r"\b(answer|total|therefore|thus|so|actually|instead|correction)\b",last,re.I):
            nums=re.findall(NUMBER,last)
            uncertain=re.search(r"^\s*\d+[.)]\s|:$|[=<>]|\b(not|unsure|uncertain|unable|maybe|might|approximately|between)\b",last,re.I)
            if len(nums)==1 and not uncertain:
                candidates.append(normalize_number(nums[0]))
    return _result(candidates,negative,bool(REFUSAL.search(text)))

def numeric_answer(raw,require_marker=True):
    return parse_numeric(raw)["value"]

def parse_arc(raw,n_choices,choices=None):
    text=raw.replace("**","")
    allowed=set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n_choices])
    candidates=re.findall(r"(?:^|\n)\s*####\s*([A-Z])(?=[\s.)\:]|$)",text)
    candidates+=re.findall(r"\\boxed\{\s*([A-Z])\s*\}",text)
    negative=set(re.findall(r"(?i:\bnot\s+)\(?([A-Z])(?=[\s.)\:]|$)",text))
    pattern=re.compile(r"(?i:\b(?:the\s+)?(?:(?:correct|final|best)\s+)?answer)(?:\s+(?i:is)\s*:|\s+(?i:is)|\s*:)\s*(?P<neg>(?i:not)\s+)?\(?(?P<label>[A-Z])(?=[\s.)\:]|$)")
    for match in pattern.finditer(text):
        if match.group("neg"):
            negative.add(match.group("label"))
        else:
            candidates.append(match.group("label"))
    lines=[s.strip() for s in text.splitlines() if s.strip()]
    bare=re.fullmatch(r"\s*([A-Z])\s*",text)
    if bare:
        candidates.append(bare.group(1))
    labelled=[]
    for line in lines:
        match=re.match(r"([A-Z])[.)]\s*(.*)",line)
        if match:
            label,body=match.groups()
            if re.search(r"\b(incorrect|wrong|not correct|not the answer)\b",body,re.I):
                negative.add(label)
            else:
                labelled.append(label)
    if labelled and len(set(labelled))==1:
        candidates.append(labelled[0])
    elif labelled and len(lines)>1:
        terminal=re.match(r"([A-Z])[.)]",lines[-1])
        heading=lines[-2]
        if terminal and heading.endswith(":") and re.search(r"\b(answer|therefore|thus|correct|final|best)\b",heading,re.I):
            candidates.append(terminal.group(1))
    if choices:
        for match in re.finditer(r"\(([A-Z])\)",text):
            line_start=text.rfind("\n",0,match.start())+1
            line_end=text.find("\n",match.end())
            line=text[line_start:line_end if line_end>=0 else len(text)]
            if re.match(r"\s*(?:[-*]|\d+[.)])\s",line):continue
            if candidates and match.start()<text.rfind("\n\n"):continue
            label=match.group(1)
            if label in allowed:
                prefix=re.sub(r"[^a-z0-9]+"," ",text[:match.start()].lower()).strip()
                option=re.sub(r"[^a-z0-9]+"," ",choices[ord(label)-65].lower()).strip()
                if option and prefix.endswith(option):
                    candidates.append(label)
    return _result(candidates,negative,bool(REFUSAL.search(text)),allowed)

def arc_answer(raw,n_choices,choices=None):
    return parse_arc(raw,n_choices,choices)["value"]

def probability(raw):
    text=raw.strip()
    if not re.fullmatch(r"(?:0(?:\.\d+)?|1(?:\.0+)?|\.\d+)",text):
        return None
    value=float(text)
    return value if math.isfinite(value) and 0<=value<=1 else None

def score(item,raw,gold,return_details=False):
    detail=parse_numeric(raw) if item["dataset"]=="gsm8k" else parse_arc(raw,len(item["choices"]),item["choices"])
    parsed=detail["value"]
    if parsed is None:
        error={"invalid":"answer_format","ambiguous":"answer_ambiguous","negated":"answer_negated","refused":"answer_refusal"}[detail["status"]]
        answer=(None,0,error)
    else:
        correct=Decimal(parsed)==Decimal(gold) if item["dataset"]=="gsm8k" else parsed==gold
        answer=(parsed,int(correct),None)
    return (*answer,detail) if return_details else answer
