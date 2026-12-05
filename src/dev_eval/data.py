import argparse, random
from pathlib import Path
import pyarrow.parquet as pq
from .common import atomic_json, canonical, digest, read_json, read_jsonl
from .scoring import reference_numeric_answer

def convert(dataset, revision, split, rows):
    public, gold = [], {}
    for index, row in enumerate(rows):
        item_id = f"row-{index}" if dataset == "gsm8k" else row["id"]
        key = f"{dataset}:{split}:{item_id}"
        if dataset == "gsm8k":
            choices = []
            answer = reference_numeric_answer(row["answer"])
            if answer is None:
                raise ValueError("Invalid GSM reference answer")
        else:
            source_labels = [str(x) for x in row["choices"]["label"]]
            choices = list(row["choices"]["text"])
            answer = chr(65 + source_labels.index(str(row["answerKey"])))
        content = {"question": row["question"], "choices": choices}
        public.append(dict(key=key, dataset=dataset, dataset_revision=revision, split=split,
            item_id=item_id, role="", question_hash=digest(content), **content))
        gold[key] = answer
    return public, gold

def sample_pools(pools, config):
    rng = random.Random(config["seed"])
    selected, used = [], set()
    def take(dataset, split, count, role):
        pool = sorted(pools[(dataset, split)], key=lambda x: x["key"])
        eligible = [x for x in pool if x["question_hash"] not in used]
        rng.shuffle(eligible)
        picked = []
        for item in eligible:
            if item["question_hash"] in used:
                continue
            used.add(item["question_hash"])
            picked.append(dict(item, role=role))
            if len(picked) == count:
                break
        if len(picked) != count:
            raise ValueError("Insufficient distinct questions")
        selected.extend(picked)
    n = config["samples"]
    take("gsm8k", "train", n["smoke_per_dataset"], "smoke")
    take("gsm8k", "train", n["gsm_dev"], "dev")
    take("gsm8k", "test", n["test_per_dataset"], "test")
    take("arc", "validation", n["smoke_per_dataset"], "smoke")
    take("arc", "test", n["test_per_dataset"], "test")
    return selected

def prepare(config, root, output):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError("Manifest already exists; validate or choose a new version")
    assets = read_json(root / "manifests/preparation.json")
    if assets["status"] != "READY_FOR_GPU":
        raise ValueError("Assets incomplete")
    pools, gold, sources = {}, {}, {}
    for dataset, repo, subset, splits in [
        ("gsm8k", "openai/gsm8k", "main", ["train", "test"]),
        ("arc", "allenai/ai2_arc", "ARC-Challenge", ["validation", "test"])]:
        source = assets["repositories"][repo]
        sources[repo] = source["revision"]
        for split in splits:
            files = sorted((Path(source["snapshot_path"])/subset).glob(split+"-*.parquet"))
            if not files:
                raise FileNotFoundError("Missing parquet split")
            rows = [row for path in files for row in pq.read_table(path).to_pylist()]
            items, answers = convert(dataset, source["revision"], split, rows)
            pools[(dataset, split)] = items
            gold.update(answers)
    selected = sample_pools(pools, config)
    output.mkdir(parents=True)
    (output / "private").mkdir(mode=0o700)
    (output / "public_items.jsonl").write_text("".join(canonical(x)+"\n" for x in selected))
    atomic_json(output / "private/gold.json", {x["key"]: gold[x["key"]] for x in selected})
    (output / "private/gold.json").chmod(0o600)
    manifest = {"seed": config["seed"], "sources": sources, "config_sha256": digest(config),
        "public_sha256": digest(selected), "gold_sha256": digest(read_json(output/"private/gold.json")),
        "counts": {role: sum(x["role"] == role for x in selected) for role in ["smoke", "dev", "test"]}}
    atomic_json(output/"manifest.json", manifest)
    return manifest

def load_plan(path, config):
    path = Path(path)
    meta = read_json(path/"manifest.json")
    items = read_jsonl(path/"public_items.jsonl")
    if meta["config_sha256"] != digest(config) or meta["public_sha256"] != digest(items):
        raise ValueError("Changed config/public manifest")
    return items, meta

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--root", default=".")
    args = p.parse_args()
    print(canonical(prepare(read_json(args.config), args.root, args.out)))
if __name__ == "__main__":
    main()
