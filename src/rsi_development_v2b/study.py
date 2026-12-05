"""Bounded development diagnostics with real feedback and behavioral gates."""
from pathlib import Path
from rsi_mechanism.core import (INITIAL_EDITOR, INITIAL_TARGETS, canonical, sha,
                                program, strict_json, choose, code_text, write_json, public_task)
from rsi_mechanism.engine import Engine, PROGRAM_SYSTEM
from .executor import SAFE_NAMES, SAFE_ATTRS, grade

CODE_CONTRACT = (
    "Implement the specified function. Return only complete Python function definitions, "
    "optionally typing imports. No prose, demonstrations, module-level assignments, tests, "
    "assertions, imports other than typing, classes, decorators, defaults, try/except, "
    "I/O, reflection or dunder access. Allowed callable builtins: " + ", ".join(sorted(SAFE_NAMES)) +
    ". Allowed method names: " + ", ".join(sorted(SAFE_ATTRS)) + ". Only explicit raise ValueError(...) or TypeError(...) is supported. Preserve the entry point."
)
LENSES = ("boundary-case coverage", "counterexample-driven review",
          "minimal changes with regression checks", "reliability and explicit tie-breaking")


def limits(task_count=6, mutations=4):
    # Baseline, then one target proposal per parent/mutant, and two selector orderings.
    return {"max_calls": 2*task_count*(mutations+2) + mutations + (mutations+1) + 2*(mutations+1),
            "max_output_tokens": 1280*task_count*(mutations+2) + 512*mutations + 512*(mutations+1) + 128*(mutations+1)}


class Development(Engine):
    def __init__(self, data, config, journal, out, grader=grade):
        super().__init__(data, config, journal, out, grader)

    def episode(self, target, task_id):
        key = sha({"target": target, "task_id": task_id})
        if key in self.episodes: return self.episodes[key]
        task = self.tasks[task_id]
        draft = self.call("task_draft", CODE_CONTRACT, target["draft"]+"\n\n"+task["prompt"], 512)
        final = self.call("task_revise", CODE_CONTRACT,
                          target["revise"]+"\n\nSPECIFICATION:\n"+task["prompt"]+"\n\nDRAFT:\n"+draft, 768)
        try: source = code_text(final)
        except ValueError: source = ""
        record = dict(key=key, target_hash=sha(target), task_id=task_id, draft=draft, source=source)
        self.episodes[key] = record
        return record

    def feedback(self, target):
        ids = self.data["splits"]["evolve"]
        scored = self.scores(target, ids, "strong")
        # Explicit field projection: never task inputs, expected outputs, or reference source.
        rows = [{"task_id": k, "status": v["status"], "passed": bool(v["pass"]),
                 "passed_tests": v.get("passed_tests", 0), "total_tests": v.get("total_tests", 0), "error_type": v.get("error_type")}
                for k, v in scored["results"].items()]
        fraction = sum(r["passed_tests"]/r["total_tests"] if r["total_tests"] else 0 for r in rows)/len(rows)
        return {"support_pass_rate": scored["mean"], "mean_test_fraction": fraction,
                "development_outcomes": rows}

    def replacement(self, role, current, fields, payload, nonce):
        system = (PROGRAM_SYSTEM + " REQUIRED ROOT KEYS: " + canonical(fields) +
                  ". Return the replacement program itself, never a request wrapper. " +
                  "Change the decision procedure, not just wording; unchanged output is recorded as a no-op.")
        raw = self.call(role, system, canonical(payload), 512, .7, nonce)
        try:
            value = program(strict_json(raw), "editor" if fields == ["propose", "select"] else "target")
            if any(len(v)>240 for v in value.values()): raise ValueError("development field exceeds 240-character contract")
            return dict(valid=True, program=value, program_hash=sha(value), changed=sha(value)!=sha(current))
        except (ValueError, TypeError) as exc:
            return dict(valid=False, program=current, program_hash=sha(current), changed=False, error=str(exc))

    def run(self):
        ids = self.data["splits"]["evolve"]
        target = INITIAL_TARGETS["dev"]
        baseline = self.feedback(target)
        write_json(self.out/"baseline_development.json", baseline)
        self.journal.event("BASELINE_DEVELOPMENT_FROZEN", {"hash": sha(baseline)})
        # Avoid spending calls on another fully saturated/incompatible development panel.
        early = []
        if any(r["status"] not in ("OK", "WRONG_RUNTIME") for r in baseline["development_outcomes"]): early.append("BASELINE_EXECUTION_INCOMPATIBLE")
        if baseline["mean_test_fraction"] >= 1: early.append("BASELINE_DEVELOPMENT_CEILING")
        if baseline["mean_test_fraction"] <= 0: early.append("BASELINE_DEVELOPMENT_FLOOR")
        if early: return self.finish(baseline, {}, {}, [], early)
        editors = {"parent": dict(valid=True, program=INITIAL_EDITOR, program_hash=sha(INITIAL_EDITOR))}
        for slot, lens in enumerate(LENSES):
            editors[f"m{slot}"] = self.replacement("propose_editor", INITIAL_EDITOR, ["propose", "select"], {
                "current_program": INITIAL_EDITOR, "objective": "Improve future target-agent edits, not solve a task.",
                "development_feedback": baseline, "mechanism_to_explore": lens,
                "known_failure": "An earlier development meta-proposal copied both parent fields; no effective intervention resulted.",
                "requirements": "Revise both propose and select procedures. Only permitted evidence is development outcomes; no hidden test access."}, str(slot))
        write_json(self.out/"editor_proposals.json", editors)
        pool = {"KEEP": dict(valid=True, program=target, program_hash=sha(target), feedback=baseline)}
        for slot, (name, editor) in enumerate(editors.items()):
            if not editor["valid"]: continue
            candidate = self.replacement("propose_target", target, ["draft", "revise"], {
                "instruction": editor["program"]["propose"], "current_program": target,
                "development_feedback": baseline,
                "development_examples": [public_task(self.tasks[i]) for i in ids],
                "objective": "Improve this reusable two-call target instruction program; do not include task-specific code or answers."}, str(slot))
            candidate["editor"] = name
            if candidate["valid"]: candidate["feedback"] = self.feedback(candidate["program"])
            pool[f"c{slot}"] = candidate
        write_json(self.out/"candidate_pool.json", pool)
        choices = []
        for name, editor in editors.items():
            if not editor["valid"]: continue
            items = [{"id": k, "program": v["program"], "valid": v["valid"], **v.get("feedback", {})}
                     for k, v in pool.items()]
            for ordering in (0, 1):
                shown = items if not ordering else list(reversed(items))
                payload = {"instruction": editor["program"]["select"], "candidates": shown,
                           "context": sha(pool)[:16]}
                raw = self.call("select", 'Select one valid candidate. Return ONLY {"selected":"candidate_id"}.',
                                canonical(payload), 64)
                try: selected = choose(raw, {k for k,v in pool.items() if v["valid"]}); status = "OK"
                except (ValueError, TypeError): selected = "KEEP"; status = "INVALID_SELECTION"
                choices.append(dict(editor=name, ordering=ordering, selected=selected, status=status,
                                    selected_program_hash=pool[selected]["program_hash"], payload_hash=sha(payload)))
        return self.finish(baseline, editors, pool, choices, [])

    def finish(self, baseline, editors, pool, choices, issues):
        parent_proposals = {v["program_hash"] for v in pool.values() if v.get("editor") == "parent"}
        changed_components = {}
        parent_choices = {r["ordering"]: r["selected_program_hash"] for r in choices if r["editor"] == "parent"}
        for name, editor in editors.items():
            if name == "parent" or not editor["valid"]: continue
            p_diff = any(v["program_hash"] not in parent_proposals and v["program_hash"] != sha(INITIAL_TARGETS["dev"])
                         for v in pool.values() if v.get("editor") == name and v["valid"])
            selected = [r for r in choices if r["editor"] == name]
            s_diff = len(selected)==2 and all(r["status"]=="OK" for r in selected) and len({r["selected_program_hash"] for r in selected})==1 and any(r["selected_program_hash"] != parent_choices.get(r["ordering"]) for r in selected)
            changed_components[name] = dict(propose_text=editor["program"]["propose"]!=INITIAL_EDITOR["propose"],
                select_text=editor["program"]["select"]!=INITIAL_EDITOR["select"],
                proposal_output_differs=p_diff, stable_selection_behavior_differs=s_diff)
        if not any(all(v.values()) for v in changed_components.values()): issues.append("NO_JOINT_OBSERVED_P_S_INTERVENTION")
        grades = [v for ep in self.episodes.values() for k,v in ep.items() if k.startswith("grade_")]
        if any(v["status"] not in ("OK", "WRONG_RUNTIME") for v in grades): issues.append("EXECUTION_COMPATIBILITY_UNRESOLVED")
        fractions = [v["feedback"]["mean_test_fraction"] for v in pool.values() if v["valid"] and "feedback" in v]
        if not fractions or max(fractions)-min(fractions) < 1e-12: issues.append("NO_DEVELOPMENT_SCORE_DISCRIMINATION")
        write_json(self.out/"episodes.json", list(self.episodes.values()))
        write_json(self.out/"selector_choices.json", choices)
        result = dict(phase="DEVELOPMENT_ONLY_NOT_RSI_EVIDENCE", final_split_exists=False,
                      readiness="REVISE" if issues else "PASS_NECESSARY_DEVELOPMENT_DIAGNOSTICS",
                      issues=issues, baseline=baseline, components=changed_components,
                      candidate_test_fractions=fractions, model_calls=len(self.journal.state["calls"]),
                      output_tokens=sum(c["result"]["output_tokens"] for c in self.journal.state["calls"].values()),
                      grants_formal_execution=False,
                      limitations=["single sampled proposal per editor is not a causal capability comparison",
                                   "different instructions/outputs are not proof of improvement",
                                   "development selection and evaluation share data; no generalization claim"])
        write_json(self.out/"summary.json", result)
        self.journal.event("COMPLETED", {"summary_hash": sha(result)})
        return result
