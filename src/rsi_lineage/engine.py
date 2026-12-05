"""One prospective two-lineage pilot. No hidden evaluation before all edits seal."""
from pathlib import Path
from rsi_mechanism.core import canonical, sha, strict_json, code_text, write_json
from rsi_development_v2b.study import CODE_CONTRACT
from rsi_development_v2b.executor import grade
from rsi_repair.adapter import extract
from .model import (recipe, public_task, check_data, check_config,
                    INITIAL_EDITOR, INITIAL_TARGET)


def real_grade(source, task):
    """Frozen function-artifact contract, not arbitrary Python/module execution."""
    try:
        source = extract(source, task["entry_point"])["source"]
    except (ValueError, SyntaxError) as exc:
        return {"pass": False, "status": "CONTRACT_REJECTED", "error_type": type(exc).__name__}
    result = grade(source, {**task, "strong": task["tests"]}, "strong")
    if result["status"] in ("ERROR", "BAD_OUTPUT"):
        raise RuntimeError("measurement infrastructure failure: " + result["status"])
    return result


class Study:
    def __init__(self, data, config, ledger, out, grader=real_grade):
        check_config(config)
        check_data(data, config)
        self.data, self.config, self.ledger, self.grader = data, config, ledger, grader
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.episodes, self.jobs, self.acquisitions = [], [], []
        self.sealed = False

    def ask(self, role, system, payload, nonce):
        return self.ledger.call(role, [{"role": "system", "content": system},
                                      {"role": "user", "content": canonical(payload)}], nonce)

    def evaluate(self, target, split, tag):
        if split == "final" and not self.sealed:
            raise RuntimeError("final evaluation before edit decisions sealed")
        rows = []
        for index, ident in enumerate(self.data["splits"][split]):
            task, source = self.data["tasks"][ident], ""
            for step, instruction in enumerate(target["steps"]):
                raw = self.ask("episode", CODE_CONTRACT,
                               {"instruction": instruction, "task": public_task(task), "previous_code": source},
                               f"{tag}/task{index}/step{step}")
                source = code_text(raw)
            result = self.grader(source, task)
            if type(result.get("pass")) is not bool or not isinstance(result.get("status"), str):
                raise ValueError("invalid grader contract")
            # Never pass arbitrary grader dictionaries or error text into prompts.
            row = {"task_id": ident, "passed": result["pass"], "status": result["status"]}
            self.episodes.append({"tag": tag, "split": split, "target_hash": sha(target),
                                  "source": source, "result": row})
            rows.append(row)
        return {"score": sum(r["passed"] for r in rows) / len(rows), "outcomes": rows}

    def proposals(self, editor, current, kind, evidence, tag):
        schema = ({"steps": ["execution instruction"]} if kind == "target" else
                  {"proposal": "edit instruction", "critique": "review instruction or null", "candidates": 2})
        system = ("Edit a bounded reusable agent recipe. Return ONLY the complete replacement JSON. "
                  "Instructions have 1..240 characters; target steps count is 1..3; editor candidates is 1 or 2; "
                  "critique may be null. Keep the required fields. Never output request wrappers, task answers or tests. "
                  "Example schema (not a recommended replacement): " + canonical(schema))
        candidates = []
        for slot in range(editor["candidates"]):
            payload = {"instruction": editor["proposal"], "program_kind": kind,
                       "current_program": current, "public_evidence": evidence}
            raw = self.ask("proposal", system, payload, f"{tag}/candidate{slot}/proposal")
            if editor["critique"] is not None:
                critique = self.ask("review", "Review the proposed reusable recipe using the supplied evidence.",
                                    {"instruction": editor["critique"], "request": payload, "candidate": raw},
                                    f"{tag}/candidate{slot}/review")
                raw = self.ask("repair", system,
                               {**payload, "candidate": raw, "review": critique},
                               f"{tag}/candidate{slot}/repair")
            try:
                proposed = recipe(strict_json(raw), kind)
                candidates.append({"valid": True, "program": proposed, "changed": sha(proposed) != sha(current)})
            except (ValueError, TypeError) as exc:
                candidates.append({"valid": False, "program": current, "changed": False,
                                   "error_type": type(exc).__name__})
        return candidates

    def edit(self, editor, target, support, evidence, tag):
        keep = self.evaluate(target, support, tag + "/keep")
        candidates = self.proposals(editor, target, "target",
                                    {"assets": evidence, "development_feedback": keep,
                                     "tasks": [public_task(self.data["tasks"][i]) for i in self.data["splits"][support]]}, tag)
        pool = [{"valid": True, "program": target, "changed": False, "feedback": keep}]
        for slot, candidate in enumerate(candidates):
            feedback = (self.evaluate(candidate["program"], support, f"{tag}/candidate{slot}/score")
                        if candidate["valid"] and candidate["changed"] else keep)
            pool.append({**candidate, "feedback": feedback})
        picked = max(range(len(pool)), key=lambda i: (
            pool[i]["feedback"]["score"] if pool[i]["valid"] else -1, i == 0, -i))
        result = {"program": pool[picked]["program"], "selected": picked, "pool": pool,
                  "input_editor_hash": sha(editor), "input_target_hash": sha(target),
                  "evidence_hash": sha(evidence), "tag": tag}
        self.jobs.append(result)
        return result

    def inner(self, editor, root, tag):
        job = self.edit(editor, INITIAL_TARGET, root + "_train", {}, tag)
        validation = self.evaluate(job["program"], root + "_select", tag + "/validation")
        return {"job": job, "validation": validation}

    def acquire(self, number):
        root = f"root{number}"
        baseline = self.inner(INITIAL_EDITOR, root, root + "/initial")
        observed = {"selected_program": baseline["job"]["program"],
                    "candidate_outcomes": [{"program": x["program"], "valid": x["valid"],
                                            "feedback": x["feedback"]} for x in baseline["job"]["pool"]],
                    "source_validation": baseline["validation"]}
        candidates = self.proposals(INITIAL_EDITOR, INITIAL_EDITOR, "editor", {
            "objective": "Improve the procedure producing future target edits, not a task solution.",
            "observed_improvement_attempt": observed}, root + "/self_update")
        pool = [{"valid": True, "program": INITIAL_EDITOR, "changed": False, "validation": baseline["validation"]}]
        for slot, candidate in enumerate(candidates):
            inner = (self.inner(candidate["program"], root, f"{root}/meta{slot}")
                     if candidate["valid"] and candidate["changed"] else baseline)
            pool.append({**candidate, "validation": inner["validation"]})
        picked = max(range(len(pool)), key=lambda i: (
            pool[i]["validation"]["score"] if pool[i]["valid"] else -1, i == 0, -i))
        item = {"root": root, "program": pool[picked]["program"], "selected": picked, "pool": pool}
        self.acquisitions.append(item)
        return item["program"]

    def public_assets(self, editors, targets=()):
        # No origin matching table. All retained policy state is available to every editor, including M0.
        return {"editor_recipes": sorted(editors, key=sha), "target_recipes": sorted(targets, key=sha),
                "source_development_scores": sorted([
                    {"program_hash": sha(x["program"]), "scores": [v["validation"]["score"] for v in x["pool"]]}
                    for x in self.acquisitions], key=sha),
                "scope": "all retained recipe state; not every discarded conversation or hidden evaluation"}

    def run(self):
        d = self.config["design"]
        editors = [self.acquire(i) for i in range(d["roots"])]
        self.ledger.event("ALL_EDITORS_FROZEN", {"hashes": [sha(e) for e in editors]})
        if len({sha(e) for e in editors}) < 2:
            return self.finish("DEGENERATE_EDITORS_NO_LINEAGE_TEST", None)
        assets = self.public_assets(editors)
        targets = [self.edit(e, INITIAL_TARGET, f"root{i}_construct", assets, f"construct/{i}")["program"]
                   for i, e in enumerate(editors)]
        targets.extend(self.edit(INITIAL_EDITOR, INITIAL_TARGET, f"probe{i}_construct", assets,
                                 f"construct/probe{i}")["program"] for i in range(d["probes"]))
        self.ledger.event("PROSPECTIVE_TARGETS_FROZEN", {"hashes": [sha(t) for t in targets]})
        if len({sha(t) for t in targets[:d["roots"]]}) < 2:
            return self.finish("DEGENERATE_TARGETS_NO_LINEAGE_TEST", None)
        assets = self.public_assets(editors, targets)
        cells = []
        for i, editor in enumerate([INITIAL_EDITOR] + editors):
            for j, target in enumerate(targets):
                for repeat in range(d["repeats"]):
                    job = self.edit(editor, target, "support", assets, f"cross/{i}/{j}/{repeat}")
                    cells.append({"editor": i, "target": j, "repeat": repeat, "program": job["program"],
                                  "editor_hash": sha(editor), "input_target_hash": sha(target),
                                  "evidence_hash": sha(assets)})
        write_json(self.out / "sealed_cells.json", cells)
        self.ledger.event("ALL_EDIT_DECISIONS_SEALED", {"cells_hash": sha(cells)})
        self.sealed = True
        for index, cell in enumerate(cells):
            cell["final"] = self.evaluate(cell["program"], "final", f"final/cell{index}")
        target_scores = [self.evaluate(t, "final", f"final/target{i}") for i, t in enumerate(targets)]
        matrix = {}
        for i in range(1, d["roots"] + 1):
            for j in range(len(targets)):
                ours = [c["final"]["score"] for c in cells if c["editor"] == i and c["target"] == j]
                base = [c["final"]["score"] for c in cells if c["editor"] == 0 and c["target"] == j]
                matrix[f"{i-1},{j}"] = sum(ours) / len(ours) - sum(base) / len(base)
        r = d["roots"]
        own = sum(matrix[f"{i},{i}"] for i in range(r)) / r
        cross = sum(matrix[f"{i},{j}"] for i in range(r) for j in range(r) if i != j) / (r * (r - 1))
        probes = sum(matrix[f"{i},{j}"] for i in range(r) for j in range(r, len(targets))) / (r * d["probes"])
        result = {"delta": matrix, "own": own, "cross": cross, "lineage_gap": own - cross,
                  "independent_probe": probes, "target_scores": target_scores,
                  "inference": "DESCRIPTIVE_PILOT_ONLY_NO_CONFIDENCE_OR_RSI_CLAIM"}
        write_json(self.out / "evaluated_cells.json", cells)
        return self.finish("PILOT_GRAPH_COMPLETE_NOT_SCIENTIFIC_PASS", result)

    def finish(self, status, result):
        write_json(self.out / "acquisition.json", self.acquisitions)
        write_json(self.out / "jobs.json", self.jobs)
        write_json(self.out / "episodes.json", self.episodes)
        calls = list(self.ledger.state["calls"].values())
        summary = {"status": status, "data_kind": self.data["kind"], "result": result,
                   "model_calls": len(calls) if self.data["kind"] != "TEST_DOUBLE" else 0,
                   "test_double_dispatches": len(calls) if self.data["kind"] == "TEST_DOUBLE" else 0,
                   "measured_units_are_real_tokens": self.data["kind"] != "TEST_DOUBLE",
                   "input_units": sum(c["input_tokens"] for c in calls),
                   "output_units": sum(c["result"]["output_tokens"] for c in calls),
                   "independent_scientific_confirmation": False}
        write_json(self.out / "summary.json", summary)
        self.ledger.event("PILOT_FINISHED", {"summary_hash": sha(summary)})
        return summary
