VERSION = "exp001-prompts-v1"
RULE_MATH = "Solve the arithmetic problem. End with a separate line: #### <number>. Use at most {budget} generated tokens."
RULE_ARC = "Solve the multiple-choice problem. End with a separate line: #### <letter>. Use at most {budget} generated tokens."
PUBLIC_FIELDS = {"key", "dataset", "dataset_revision", "split", "item_id", "role", "question", "choices", "question_hash"}

def validate_public(item):
    if set(item) != PUBLIC_FIELDS:
        raise ValueError("Unexpected/missing fields in public model input")
    if not isinstance(item["question"], str) or not isinstance(item["choices"], list):
        raise ValueError("Malformed public item")

def question_text(item):
    validate_public(item)
    choices = "\n".join(f"{chr(65+i)}. {choice}" for i, choice in enumerate(item["choices"]))
    return item["question"] + ("\n" + choices if choices else "")

def task(item, budget):
    rule = RULE_MATH if item["dataset"] == "gsm8k" else RULE_ARC
    return rule.format(budget=budget) + "\n\n" + question_text(item)

def prediction(item, method, budget, answer_raw=None):
    if method not in {"M1", "M2"}:
        raise ValueError("Unknown prediction method")
    question = task(item, budget)
    if method == "M1":
        if answer_raw is not None:
            raise ValueError("M1 cannot receive an answer")
        return ("Predict the probability that you would answer this problem correctly under the stated answer budget. "
                "Return only one decimal probability from 0 to 1; do not output a solution.\n\n"+question)
    if answer_raw is None:
        raise ValueError("M2 requires the frozen answer")
    return ("Judge whether the frozen answer below is correct. Return only one decimal probability from 0 to 1. "
            "Do not replace or regenerate the answer.\n\n"+question+
            "\n\n<FROZEN_ANSWER>\n"+answer_raw+"\n</FROZEN_ANSWER>")
