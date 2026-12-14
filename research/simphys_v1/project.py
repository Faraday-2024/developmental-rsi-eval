"""Optional numeric projection from the original private capture. Writes JSON to stdout."""
import json
import sys
from collections import defaultdict
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def project(root):
    records = defaultdict(lambda: defaultdict(dict))
    material = {}
    for seed in (42, 43):
        run = root / f"sync/results/simphys_rsi_v1_s{seed}"
        for p in (run / "evals").glob("*/eval_records.jsonl"):
            for row in rows(p):
                cond = row["condition"]
                group = cond if cond.startswith("fixed_draft_") else "test"
                col = f"{seed}/{row['tag']}/{cond}"
                item = records[group][row["uid"]]
                if col in item:
                    raise ValueError("duplicate evaluation")
                item[col] = int(row["correct"])
        for p in (run / "curations").glob("xfer_curate_*/all_candidates.jsonl"):
            name = p.parent.name.removeprefix("xfer_curate_")
            for row in rows(p):
                if not row["raw_correct"]:
                    guesses = row["candidates"]
                    if len(guesses) != 4:
                        raise ValueError("expected four samples")
                    for k, guess in enumerate(guesses):
                        col = f"{seed}/{name}/{k}"
                        records["transfer"][row["uid"]][col] = int(guess["sim_verified"])
        teachers = {}
        for name in ("Gen0_Frozen", "Gen4_Coevolve"):
            path = run / "curations" / f"xfer_curate_Imp_{name}" / "curated_selected.jsonl"
            teachers[name] = {r["uid"]: r for r in rows(path)}
        a, b = teachers.values()
        shared = a.keys() & b.keys()
        if any(a[i]["sim_answer"] != b[i]["sim_answer"] for i in shared):
            raise ValueError("changed simulator label")
        material[str(seed)] = {
            "shared": len(shared),
            "different_targets": sum(
                a[i]["learner_target_text"] != b[i]["learner_target_text"] for i in shared
            ),
        }

    # Keep paired outcomes, remove every source ID and the original sequence.
    result = {"selected_material": material}
    for group, items in sorted(records.items()):
        columns = sorted(next(iter(items.values())))
        if any(sorted(item) != columns for item in items.values()):
            raise ValueError("incomplete paired rows")
        result[group] = {
            "columns": columns,
            "bits": sorted("".join(str(x[c]) for c in columns) for x in items.values()),
        }
    return result


if __name__ == "__main__":
    capture = Path(sys.argv[1]) / "snapshot"
    print(json.dumps(project(capture), indent=2))
