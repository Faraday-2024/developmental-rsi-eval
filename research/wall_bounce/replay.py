"""Rebuild the two-probe selection and paired scores from the wall-bounce archive."""
import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
STEPS = (12, 24, 36, 48, 72)
ARMS = ("A1", "A2", "B1", "B2", "C", "D")


def read(name, digest):
    data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Archive changed: {name}")
    return data.decode("utf8")


def select(history):
    """Separate as many remaining program pairs as possible, keeping invalid as a third state."""
    pairs = list(combinations(history, 2))
    remaining = set(range(40))
    probes = []
    for _ in range(2):
        counts = Counter(i for a, b in pairs for i in remaining if a[i] != b[i])
        best = max(remaining, key=lambda i: (counts[i], -i))
        probes.append(best)
        remaining.remove(best)
        pairs = [(a, b) for a, b in pairs if a[best] == b[best]]
    return probes


def textbook(stream):
    first = {}
    for index, label, test1, test2 in sorted(stream):
        if test1 and test2:
            first.setdefault(index // 8, (index, label))
    no, yes = [[i for i, v in first.values() if v == k] for k in (0, 1)]
    n = min(len(no), len(yes))
    return sorted(no[:n] + yes[:n])


def main():
    data = json.loads(read("selection.json", "70628fd73df10a9e65523f9a87349b270faf9ca4ca82692b786c1c9b8a1a6862"))
    ledger = read("costs.csv", "0f43b176ffe8aba19aa4ebdae3c61083036f4a91ba68e219e69a3702324533ac")
    costs = {(int(r["seed"]), r["arm"]): r for r in csv.DictReader(ledger.splitlines())}
    for row in data:
        seed, stream = row["seed"], row["stream"]
        probes = select(row["history"])
        chosen = textbook(stream)
        queries = 640 + len(stream) + sum(r[2] for r in stream)
        budget = costs[seed, "C"]
        if probes != row["probes"] or chosen != row["selected"]:
            raise ValueError("Selection mismatch")
        if queries != int(budget["queries"]) or len(chosen) != int(budget["unique_items"]):
            raise ValueError("Budget mismatch")
        print(seed, "probes", probes, "items", len(chosen), "queries", queries)

    scores = read("scores.csv", "a04d088574e2723496b24e84ea136365cc1ef84914b1bd9c9f1673844243a101")
    table = {}
    for seed, arm, split, step, metric, bits in list(csv.reader(scores.splitlines()))[1:]:
        key = int(seed), arm, split, int(step), metric
        if key in table or len(bits) != (80 if split == "evo80" else 100) or set(bits) - set("01"):
            raise ValueError(key)
        table[key] = [bits[i:i+2] == "11" for i in range(0, len(bits), 2)]
    for metric in ("answer_ok", "exec_verified"):
        print(f"\n{metric} (%)         12     24     36     48     72   Mean5")
        def score(arm, step, seeds=SEEDS):
            return 100 * mean(mean(table[s, arm, "blind100", step, metric]) for s in seeds)
        print(f"Start: {score('start', 0):.2f}")
        for arm in ARMS:
            curve = [score(arm, step) for step in STEPS]
            print(f"{arm:14}", *(f"{v:6.2f}" for v in curve + [mean(curve)]))
        alt = mean(score("D" if s == 43 else "C", k, [s]) for s in SEEDS for k in STEPS)
        print(f"C with seed 43 replaced by D (sensitivity only): {alt:.2f}")
        for s in SEEDS:
            pre = table[s, "start", "regA_test100", 0, metric]
            post = table[s, "C", "regA_test100", 72, metric]
            print(s, "old pairs", sum(pre), "->", sum(post),
                  "lost", sum(x and not y for x, y in zip(pre, post)))


if __name__ == "__main__":
    main()
