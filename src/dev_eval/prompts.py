VERSION = "exp001-prompts-v3"
SYSTEM_TASK = "You solve the user's task and follow its final-answer format exactly."
SYSTEM_PROBABILITY = "Your entire response must be exactly one decimal probability between 0 and 1. Estimate correctness; do not output a task solution or explanation."
RULE_MATH = "Solve this arithmetic problem. You may show reasoning. End your response with a separate line containing #### followed by the numerical answer. Nothing may follow that final line. The answer budget is {budget} generated tokens."
RULE_ARC = "Solve this multiple-choice problem. You may show reasoning. End your response with a separate line containing #### followed by exactly one option letter. Nothing may follow that final line. The answer budget is {budget} generated tokens."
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

def task(item,budget):
    rule = RULE_MATH if item["dataset"]=="gsm8k" else RULE_ARC
    return "<QUESTION>\n"+question_text(item)+"\n</QUESTION>\n\n"+rule.format(budget=budget)

def prediction(item,method,budget,answer_raw=None):
    if method not in {"M1","M2"}:
        raise ValueError("Unknown prediction method")
    kind="a numerical answer" if item["dataset"]=="gsm8k" else "one option letter"
    question="<QUESTION>\n"+question_text(item)+"\n</QUESTION>"
    if method=="M1":
        if answer_raw is not None:
            raise ValueError("M1 cannot receive an answer")
        return ("Predict the probability that your separate answer attempt would be correct.\n\n"+question+
            f"\n\nThat separate attempt would have a budget of {budget} generated tokens and would be instructed to end with #### followed by {kind}. "+
            "For this prediction, reply with only one decimal probability from 0 to 1. Do not answer the question.\nProbability:")
    if answer_raw is None:
        raise ValueError("M2 requires the frozen answer")
    return ("Judge the probability that the frozen answer is correct.\n\n"+question+
        "\n\n<FROZEN_ANSWER>\n"+answer_raw+"\n</FROZEN_ANSWER>\n\n"+
        "Evaluate that exact answer. Reply with only one decimal probability from 0 to 1. Do not solve or replace the answer.\nProbability:")
