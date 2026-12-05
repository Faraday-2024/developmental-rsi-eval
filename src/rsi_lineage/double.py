"""Explicit TEST_DOUBLE fixtures. No weights, GPU, network or real inference."""
import json
from .model import split_names


def token_units(messages):
    """Synthetic accounting units, never a claim about a real tokenizer."""
    return max(1, sum(len(m["content"]) for m in messages) // 8)


class DoubleBackend:
    def __init__(self):
        self.dispatches = 0

    def request(self, messages, max_new_tokens, temperature, seed, timeout):
        self.dispatches += 1
        payload = json.loads(messages[-1]["content"])
        system = messages[0]["content"]
        if system.startswith("Review the proposed"):
            text = "Check the interface and use a reusable procedure."
        elif "program_kind" in payload:
            if payload["program_kind"] == "editor":
                value = {"proposal": f"learned reusable procedure {seed}",
                         "critique": "Check contracts and regressions.", "candidates": 2}
            else:
                marker = "GOOD" if "learned reusable" in payload["instruction"] else "BAD"
                value = {"steps": [f"{marker} reusable step {i} {seed}" for i in range(3)]}
            text = json.dumps(value)
        else:
            text = "def f(x): return 1" if "GOOD" in payload["instruction"] else "def f(x): return 0"
        return {"text": text, "input_tokens": token_units(messages), "output_tokens": 1,
                "finish_reason": "stop", "test_double": True}


def data_fixture(config):
    d = config["design"]
    tasks, splits = {}, {}
    for name in split_names(d["roots"], d["probes"]):
        count = d["final_tasks"] if name == "final" else d["development_tasks"]
        splits[name] = []
        for index in range(count):
            ident = f"toy/{name}/{index}"
            splits[name].append(ident)
            tasks[ident] = {"task_id": ident, "prompt": "Implement f(x) for this synthetic fixture.",
                            "entry_point": "f", "atol": 0,
                            "tests": [{"args": ["PRIVATE_CANARY_NEVER_IN_A_PROMPT"], "expected": 1}]}
    return {"kind": "TEST_DOUBLE", "tasks": tasks, "splits": splits}


def fake_grade(source, task):
    return {"pass": "return 1" in source, "status": "OK",
            "private_extra_field": "PRIVATE_CANARY_NEVER_IN_A_PROMPT"}
