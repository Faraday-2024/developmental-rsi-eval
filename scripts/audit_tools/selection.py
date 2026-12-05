"""Conservative selection drafts, not correctness or independent judging."""
import re
from decimal import Decimal,InvalidOperation
from fractions import Fraction
VERSION="cpu-audit-selection-v1"
NUM=r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:/\d+)?"
REFUSAL=re.compile(r"\b(?:cannot (?:answer|determine|decide)|can't (?:answer|determine)|do not know|don't know|unable to (?:answer|determine)|insufficient information|not enough information)\b",re.I)
def normalize(value):
    try:
        value=value.strip().replace(",","").replace("$","").replace("\u2212","-")
        if "/" in value:
            f=Fraction(value);v=Decimal(f.numerator)/Decimal(f.denominator)
        else:v=Decimal(value)
        return str(v.normalize()) if v.is_finite() else None
    except (InvalidOperation,ValueError,ZeroDivisionError):return None
def boxes(text):
    for start in [m.end() for m in re.finditer(r"\\boxed\s*\{",text)]:
        depth=1;end=start
        while end<len(text) and depth:
            if text[end]=="{":depth+=1
            elif text[end]=="}":depth-=1
            end+=1
        if not depth:yield text[start:end-1]
def numeric_fragment(fragment):
    fragment=fragment.strip().replace("**","").replace(chr(96),"")
    frac=re.fullmatch(r"\\(?:d?frac)\s*\{\s*("+NUM+r")\s*\}\s*\{\s*("+NUM+r")\s*\}",fragment)
    if frac:
        try:return normalize(str(Decimal(normalize(frac[1]))/Decimal(normalize(frac[2])))),""
        except (InvalidOperation,ZeroDivisionError):return None,""
    match=re.match(r"^\s*\$?("+NUM+r")(?=$|[\s%.,;])",fragment)
    if not match:return None,""
    tail=fragment[match.end():].strip()
    if re.findall(NUM,tail) or re.search(r"[=<>:]|\b(?:not|incorrect|wrong|maybe|approximately|between|or)\b",tail,re.I):return None,tail
    return normalize(match[1]),tail.rstrip(" .")
def draft(case):
    text=case["answer_raw"].replace("\u2212","-").replace("**","")
    evidence=[];flags=[];numeric=case["dataset"]=="gsm8k"
    def add(fragment,source):
        fragment=fragment.strip()
        if numeric:value,unit=numeric_fragment(fragment)
        else:
            if re.search(r"\b(?:incorrect|wrong|not correct|not the answer)\b",fragment,re.I):
                flags.append("negated_option");return
            m=re.match(r"^(?:[Oo]ption\s*:?\s*)?\(?([A-Z])\)?(?=$|[\s.:)])",fragment)
            value=m[1] if m and m[1] in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(case["choices"])] else None
            unit=""
        if value is not None:evidence.append(dict(value=value,source=source,text=fragment,unit=unit))
        else:flags.append("unresolved_"+source)
    for m in re.finditer(r"####(?:\s*####)*\s*([^\n]*)",text):add(m[1],"marker")
    for value in boxes(text):add(value,"boxed")
    phrase=re.compile(r"\b(?:the\s+)?(?:(?:final|correct|numerical|best)\s+)?answer\s*(?:is\b\s*:?\s*|:\s*)([^\n]+)",re.I)
    for m in phrase.finditer(text):
        if re.match(r"not\b",m[1],re.I):flags.append("negated_explicit_answer")
        else:add(m[1],"answer_phrase")
    lines=[x.strip() for x in text.splitlines() if x.strip()]
    last=lines[-1] if lines else ""
    heading=bool(re.match(r"^\d+[.)]\s",last) or last.endswith(":"))
    if last and not heading:
        if numeric and not re.search(r"\b(?:not|unsure|uncertain|unable|maybe|might|approximately|between)\b|[=<>]",last,re.I):
            numbers=re.findall(NUM,last)
            if len(numbers)==1 and (not evidence or not last.startswith(("####","\\boxed"))):
                evidence.append(dict(value=normalize(numbers[0]),source="terminal_single_number",text=last,unit=""))
        elif not numeric:
            if re.fullmatch(r"[A-Z]",last):add(last,"terminal_option")
            elif re.match(r"^[A-Z][.)]\s",last) and not re.search(r"\b(?:incorrect|wrong|not correct)\b",last,re.I):add(last,"terminal_option")
    values=sorted({x["value"] for x in evidence})
    if REFUSAL.search(text):flags.append("refusal")
    if re.search(r"\bnot\s+(?:the\s+)?answer\b",text,re.I):flags.append("negated_explicit_answer")
    if len(values)>1:flags.append("conflicting_selections")
    if heading and not evidence:flags.append("unfinished_heading")
    if any(re.search(r"\b(?:am|pm)\b",x["unit"],re.I) for x in evidence):flags.append("clock_unit")
    value=values[0] if len(values)==1 and not ({"refusal","negated_explicit_answer","negated_option"}&set(flags)) else None
    if any(x.startswith("unresolved_") for x in flags) and not any(x["source"] in ["marker","boxed","answer_phrase"] for x in evidence):value=None
    return dict(case_id=case["case_id"],selection=value,status="rule_assisted_self_audit" if value is not None else "abstain",
        evidence=evidence,flags=sorted(set(flags)),reviewer="Codex rule-assisted self-audit",
        independence="NOT_INDEPENDENT",selection_version=VERSION,
        reason="consensus of explicit/terminal cues" if value is not None else "manual resolution required")
