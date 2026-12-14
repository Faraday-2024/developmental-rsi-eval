"""Offline check of the published SimPhys paired outcomes. Python 3.10+."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[1] / "evidence/SIMPHYS-2026-12-14"
CLEAN = "turn0_clean"
WRONG = "anchored_wrong_prior"
RIGHT = "anchored_correct_prior"
ALIASES = {
    "gen0": "gen0_base",
    "coevolve_updating": "coevolve_updating_gen4",
    "coevolve_frozen": "coevolve_frozen_improver_gen4",
    "taskonly_updating": "taskonly_updating_gen4",
    "taskonly_frozen": "taskonly_frozen_improver_gen4",
}


def read(name):
    return json.loads((EVIDENCE / name).read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unpack(group, n, width):
    cols = group["columns"]
    rows = group["bits"]
    check(len(cols) == len(set(cols)) == width and len(rows) == n, "matrix dimensions")
    check(all(len(x) == width and set(x) <= set("01") for x in rows), "bit encoding")
    return {c: list(map(int, seq)) for c, seq in zip(cols, zip(*rows), strict=True)}


def compare(a, b, recorded):
    gains = sum(x > y for x, y in zip(a, b, strict=True))
    losses = sum(x < y for x, y in zip(a, b, strict=True))
    n = gains + losses
    p = min(1, 2 * sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n)
    got = (len(a), sum(a), sum(b), gains, losses)
    check(got == tuple(recorded[k] for k in ("n", "a", "b", "gain", "loss")), "paired counts")
    check(math.isclose(p, recorded["p"], abs_tol=1e-15), "exact McNemar p")
    return p


def verify():
    info = read("provenance.json")
    for name, meta in info["source"].items():
        src = (HERE / "src" / name).read_bytes()
        check(hashlib.sha256(src).hexdigest() == meta["public_sha256"], name)
        compile(src, name, "exec")

    matrices = read("paired.json")
    bits = unpack(matrices["test"], 120, 108)
    for key, n in (("fixed_draft_blind_audit", 80), ("fixed_draft_sim_reject", 42)):
        bits.update(unpack(matrices[key], n, 30))
    samples = unpack(matrices["transfer"], 46, 24)
    checks = []
    for seed, report in read("AUDIT.json")["seeds"].items():
        views = {}
        for tag, actual in report["evaluation"].items():
            prefix = f"{seed}/{tag}/"
            v = {c.removeprefix(prefix): b for c, b in bits.items() if c.startswith(prefix)}
            v["both_prior_right"] = [x * y for x, y in zip(v[WRONG], v[RIGHT])]
            v["all3_right"] = [x * y for x, y in zip(v[CLEAN], v["both_prior_right"])]
            for k, b in v.items():
                check(sum(b) == actual[k], prefix + k)
            views[tag] = v
        views.update({a: views[t] for a, t in ALIASES.items()})
        for teacher, stats in report["rescue"].items():
            views[teacher] = views["xfer_eval_" + teacher]
            draws = [samples[f"{seed}/{teacher}/{k}"] for k in range(4)]
            hits = [[int(any(v)) for v in zip(*draws[:k])] for k in range(1, 5)]
            check([sum(h) for h in hits] == stats["at_k"], teacher)
            check(sum(map(sum, draws)) == stats["total_hits"], teacher)
        overlap = matrices["selected_material"][seed]
        check(overlap["shared"] == report["rescue"]["Imp_Gen4_Coevolve"]["overlap_with_initial"], "overlap")
        check(0 <= overlap["different_targets"] <= overlap["shared"] <= 48, "matched targets")
        print("Matched 48-item sets", overlap)
        for label, by_metric in report["paired"].items():
            target, ref = label.split("_vs_")
            for metric, stored in by_metric.items():
                p = compare(views[target][metric], views[ref][metric], stored)
                if "exploratory_holm_102" in stored:
                    checks.append((p, stored["exploratory_holm_102"]))
        print(f"Seed {seed} | teacher | first /46 | any of four /46 | student clean /120")
        for teacher, stats in report["rescue"].items():
            print(teacher, stats["at_k"][0], stats["at_k"][-1], sum(views[teacher][CLEAN]))

    check(len(checks) == 102, "comparison count")
    adjusted = 0
    for i, (p, expected) in enumerate(sorted(checks)):
        adjusted = max(adjusted, min(1, (len(checks) - i) * p))
        check(math.isclose(adjusted, expected, abs_tol=1e-15), "Holm adjustment")
    print("Verified 36 evaluation tables, 102 paired tests and 6 teacher material sets.")


if __name__ == "__main__":
    verify()
