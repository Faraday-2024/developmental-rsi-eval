"""Predeclared fresh development tasks, canonical and negative-control checks."""
import gzip
import hashlib
import json
from pathlib import Path

from rsi_mechanism.core import sha, write_json
from rsi_mechanism.prepare import ASSET_SHA256, URL
from rsi_mechanism.sandbox import execute, grade

IDS = [33, 77, 106, 109, 114, 132]


def prepare(root):
    root = Path(root)
    archive = root / "cache/rsi-mechanism/HumanEvalPlus-Mini-v0.1.10.jsonl.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ASSET_SHA256:
        raise ValueError("pinned asset mismatch")
    rows = {r["task_id"]: r for r in map(json.loads, gzip.decompress(archive.read_bytes()).decode().splitlines())}
    tasks = {}
    for number in IDS:
        ident = f"HumanEval/{number}"
        row = rows[ident]
        entry = row.get("entry_point") or row["prompt"].split("def ")[1].split("(")[0].strip()
        source = row["prompt"] + row["canonical_solution"]
        inputs = list({sha(a): a for a in row["base_input"] + row["plus_input"]}.values())
        result = execute(source, entry, inputs)
        if result["status"] != "OK" or len(result["values"]) != len(inputs):
            raise ValueError("canonical compatibility failed: " + ident)
        tests = [{"args": a, "expected": v} for a, v in zip(inputs, result["values"])]
        lookup = {sha(t["args"]): t for t in tests}
        task = dict(task_id=ident, prompt=row["prompt"], entry_point=entry,
                    atol=max(float(row["atol"]), 1e-9), strong=tests,
                    weak=[lookup[sha(a)] for a in row["base_input"]])
        null = f"def {entry}(*args):\n    return None"
        if not grade(source, task, "strong")["pass"] or grade(null, task, "strong")["pass"]:
            raise ValueError("canonical/null control failed: " + ident)
        tasks[ident] = task
    ids = list(tasks)
    old_ids = set()
    for rev in ("v1", "v1b"):
        old = json.loads((root / f"manifests/rsi-mechanism-{rev}.json").read_text())
        old_ids.update(x for values in old["splits"].values() for x in values)
    if old_ids.intersection(ids):
        raise ValueError("development tasks overlap prior runs")
    private = {"tasks": tasks, "splits": {"evolve": ids}}
    manifest = dict(study_id="RSI-MECH-FEAS-v1", revision="development-v2",
                    dataset_url=URL, compressed_sha256=ASSET_SHA256,
                    private_sha256=sha(private), splits=private["splits"],
                    final_split_exists=False, canonical_passes=6, null_control_failures=6,
                    task_counts={k: {s: len(t[s]) for s in ("weak", "strong")} for k, t in tasks.items()},
                    scope="development-only engineering; fixed task IDs selected before model calls")
    write_json(root / "cache/rsi-mechanism/private_development-v2.json", private)
    write_json(root / "manifests/rsi-development-v2.json", manifest)
    return manifest


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--root", default=".")
    print(json.dumps(prepare(p.parse_args().root), indent=2))
