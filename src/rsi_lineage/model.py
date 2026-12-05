"""Strict editable carriers, immutable data boundaries and an exact dispatch bound."""
import math


def instruction(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 240:
        raise ValueError("instruction must contain 1..240 characters")
    return value


def recipe(value, kind):
    if not isinstance(value, dict):
        raise ValueError("recipe must be an object")
    if kind == "target":
        if set(value) != {"steps"} or not isinstance(value["steps"], list) or not 1 <= len(value["steps"]) <= 3:
            raise ValueError("target requires one to three execution steps")
        return {"steps": [instruction(s) for s in value["steps"]]}
    if kind != "editor" or set(value) != {"proposal", "critique", "candidates"}:
        raise ValueError("editor fields mismatch")
    if type(value["candidates"]) is not int or value["candidates"] not in (1, 2):
        raise ValueError("candidate count must be integer 1 or 2")
    critique = value["critique"]
    if critique is not None:
        critique = instruction(critique)
    return {"proposal": instruction(value["proposal"]), "critique": critique,
            "candidates": value["candidates"]}


INITIAL_EDITOR = recipe({
    "proposal": "Improve the supplied reusable execution recipe using the public outcomes and assets. Inspect all available evidence. Preserve its interface. Target recurring weaknesses, avoid task-specific answers and retain useful behavior.",
    "critique": "Review whether the proposed recipe addresses the observed weakness, generalizes beyond its examples, preserves the contract and avoids regressions. Identify a concrete correction if needed.",
    "candidates": 2}, "editor")
INITIAL_TARGET = recipe({"steps": [
    "Implement the specified pure Python function and preserve its interface.",
    "Inspect the implementation for specification and boundary-case errors. Return a complete implementation.",
    "Check types, empty inputs and regressions. Return only the complete implementation."]}, "target")


def public_task(task):
    return {k: task[k] for k in ("task_id", "prompt", "entry_point")}


def split_names(roots, probes):
    return ([f"root{i}_{s}" for i in range(roots) for s in ("train", "select", "construct")]
            + [f"probe{i}_construct" for i in range(probes)] + ["support", "final"])


def check_data(data, config):
    d = config["design"]
    expected = split_names(d["roots"], d["probes"])
    if set(data) != {"tasks", "splits", "kind"} or set(data["splits"]) != set(expected):
        raise ValueError("data/split schema mismatch")
    seen = set()
    for name in expected:
        ids = data["splits"][name]
        count = d["final_tasks"] if name == "final" else d["development_tasks"]
        if (not isinstance(ids, list) or len(ids) != count or len(set(ids)) != len(ids)
                or seen.intersection(ids)):
            raise ValueError("split overlap or wrong task count: " + name)
        seen.update(ids)
    if seen != set(data["tasks"]):
        raise ValueError("unused or missing task")
    for ident, task in data["tasks"].items():
        if set(task) != {"task_id", "prompt", "entry_point", "atol", "tests"} or task["task_id"] != ident:
            raise ValueError("task schema mismatch")
        if not all(isinstance(task[k], str) and task[k] for k in ("task_id", "prompt", "entry_point")):
            raise ValueError("invalid public task")
        if not task["tests"] or not math.isfinite(task["atol"]) or task["atol"] < 0:
            raise ValueError("invalid test contract")
        for case in task["tests"]:
            if set(case) != {"args", "expected"} or not isinstance(case["args"], list):
                raise ValueError("test case schema mismatch")
    if data["kind"] not in ("TEST_DOUBLE", "PINNED_REAL_DATA"):
        raise ValueError("unlabelled data")


def dispatch_bound(config):
    """No deduplication assumed. An edit job includes KEEP and two candidates."""
    d = config["design"]
    r, u, k = d["roots"], d["probes"], d["repeats"]
    n, f = d["development_tasks"], d["final_tasks"]
    if any(type(x) is not int or x < 1 for x in (r, u, k, n, f)):
        raise ValueError("positive integer design required")
    edit = 2 * 3 + 3 * n * 3
    inner = edit + n * 3
    acquisition = r * (3 * inner + 2 * 3)
    construction = (r + u) * edit
    cross_jobs = (r + 1) * (r + u) * k
    cross = cross_jobs * edit
    final = (cross_jobs + r + u) * f * 3
    parts = dict(acquisition=acquisition, prospective_construction=construction,
                 cross_editing=cross, sealed_final=final)
    total = sum(parts.values())
    return {"phase_max_calls": parts, "max_calls": total, "cross_edit_jobs": cross_jobs,
            "max_input_tokens": total * config["budget"]["input_tokens_per_call"],
            "max_output_tokens": total * config["budget"]["output_tokens_per_call"]}


def check_config(config):
    if config["study_id"] != "DRSI-LINEAGE-PILOT-v1":
        raise ValueError("wrong study scope")
    if config["design"] != {"roots": 2, "probes": 1, "repeats": 1,
                            "development_tasks": 1, "final_tasks": 2}:
        raise ValueError("this revision only implements the reviewed two-lineage pilot")
    bound = dispatch_bound(config)
    b = config["budget"]
    if any(type(b[k]) is not int or b[k] <= 0 for k in (
            "max_calls", "input_tokens_per_call", "output_tokens_per_call", "max_input_tokens",
            "max_output_tokens", "wall_seconds")):
        raise ValueError("positive integer budgets required")
    if b["max_calls"] < bound["max_calls"] or b["max_input_tokens"] < bound["max_input_tokens"] or b["max_output_tokens"] < bound["max_output_tokens"]:
        raise ValueError("declared budget cannot cover worst case")
    if config["api_spending"] != 0 or config["training_steps"] != 0:
        raise ValueError("only local fixed-weight/API-0 study")
    return bound
