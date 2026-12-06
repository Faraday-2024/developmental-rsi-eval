"""Load HumanEvalPlus-Mini, compute verified ground-truth outputs, and build Stage 1/2 splits."""
import gzip
import hashlib
import json
import random
from pathlib import Path

from .sandbox import execute_code

DEFAULT_ARCHIVE = Path("/root/rivermind-data/developmental-rsi-eval/cache/rsi-mechanism/HumanEvalPlus-Mini-v0.1.10.jsonl.gz")
DEFAULT_CACHE = Path("/root/rivermind-data/drsi_playbook_exp/cache/humaneval_plus_prepared.json")


def _canon_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare_tasks(
    archive_path: Path = DEFAULT_ARCHIVE,
    cache_path: Path = DEFAULT_CACHE,
    stage1_size: int = 40,
    stage2_size: int = 60,
    seed: int = 20261206,
    max_plus_cases: int = 15,
) -> dict:
    """Prepare disjoint Stage 1 (acquisition) and Stage 2 (held-out eval) tasks."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("seed") == seed and len(cached["splits"]["stage1"]) == stage1_size and len(cached["splits"]["stage2"]) == stage2_size:
            return cached

    rows = [json.loads(line) for line in gzip.open(archive_path, "rt", encoding="utf-8")]
    prepared = {}
    skipped = []
    for r in rows:
        tid = r["task_id"]
        entry = r["entry_point"]
        source = r["prompt"] + r["canonical_solution"]
        base = list(r.get("base_input", []))
        plus = list(r.get("plus_input", []))[:max_plus_cases]
        if not base or not plus:
            skipped.append((tid, "missing base/plus"))
            continue

        dedup_inputs = []
        seen = set()
        for args in base + plus:
            h = _canon_hash(args)
            if h not in seen:
                seen.add(h)
                dedup_inputs.append(args)

        res = execute_code(source, entry, dedup_inputs, timeout=8)
        if res["status"] != "OK" or not all(v["ok"] for v in res["values"]):
            skipped.append((tid, f"canonical execution failed: {res.get('status')}"))
            continue

        by_hash = {_canon_hash(a): {"args": a, "expected": v["value"]} for a, v in zip(dedup_inputs, res["values"])}
        weak = [by_hash[_canon_hash(a)] for a in base]
        strong = [by_hash[_canon_hash(a)] for a in dedup_inputs]
        prepared[tid] = {
            "task_id": tid,
            "entry_point": entry,
            "prompt": r["prompt"],
            "atol": max(float(r.get("atol", 0.0)), 1e-9),
            "weak": weak,
            "strong": strong,
        }

    all_ids = sorted(prepared.keys())
    rng = random.Random(seed)
    rng.shuffle(all_ids)
    if stage1_size + stage2_size > len(all_ids):
        raise ValueError(f"Requested {stage1_size + stage2_size} tasks, only {len(all_ids)} prepared")

    splits = {
        "stage1": all_ids[:stage1_size],
        "stage2": all_ids[stage1_size:stage1_size + stage2_size],
    }
    data = {
        "seed": seed,
        "total_prepared": len(prepared),
        "skipped": skipped,
        "splits": splits,
        "tasks": prepared,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data