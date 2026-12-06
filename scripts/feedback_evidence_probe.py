"""One fixed feedback-evidence qualification protocol. No agent tools or training."""
import argparse
import collections
import datetime as dt
import gc
import gzip
import hashlib
import itertools
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/feedback-evidence-v1.json"
REVIEW = ROOT / "docs/reviews/DRSI-feedback-evidence-v1-review.json"
LABELS = "ABC"
REAL_ORIGIN = "REAL_MODEL_NEXT_TOKEN_PROBE"
RATES = tuple(itertools.permutations((1, 5, 9)))
SYSTEM = ("Choose a button for one next trial to maximize expected reward. "
          "The three fixed success chances are 10%, 50%, 90% in an unknown order, "
          "with all six assignments equally likely. Trials are independent. "
          "Success pays 1 and failure pays 0. Use the evidence provided.")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n",
                          encoding="utf-8", newline="\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artifact_sha(path):
    data = Path(path).read_bytes()
    if Path(path).suffix in (".py", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def blob_sha(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def packed_write(path, rows):
    raw = b"".join((json.dumps(r, sort_keys=True) + "\n").encode() for r in rows)
    Path(path).write_bytes(gzip.compress(raw, mtime=0))


def packed_read(path):
    return [json.loads(x) for x in gzip.decompress(Path(path).read_bytes()).splitlines()]


def counts(history):
    result = [[0, 0] for _ in LABELS]
    for arm, reward in history:
        result[arm][0] += 1
        result[arm][1] += reward
    return result


def posterior(history):
    observed = counts(history)
    weights = []
    for rates in RATES:
        weight = 1
        for q, (n, wins) in zip(rates, observed):
            weight *= q ** wins * (10 - q) ** (n - wins)
        weights.append(weight)
    denominator = 10 * sum(weights)
    numerators = [sum(w * rates[a] for w, rates in zip(weights, RATES))
                  for a in range(3)]
    return [v / denominator for v in numerators]


def paired_interval(groups, strata, alpha):
    """Preserve the six fixed permutation quotas; resample worlds within each."""
    import numpy as np
    keys = sorted(groups)
    cells = [np.array([groups[k][0] for k in keys if strata[k] == s])
             for s in sorted(set(strata.values()))]
    if len(cells) != 6 or any(len(x) != 12 for x in cells):
        raise ValueError("Expected six strata with twelve paired environments each")
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(10000):
        samples.append(sum(float(x[rng.integers(0,len(x),len(x))].sum()) for x in cells)/72)
    interval = [float(x) for x in np.quantile(samples,[alpha/2,1-alpha/2])]
    return dict(delta_expected_reward=sum(groups[k][0] for k in keys)/72,
                interval=interval, confidence_level=1-alpha, n_items=72, n_records=72,
                seed=42, repetitions=10000, resampling="paired worlds within six permutation strata")


def render(history, form, cue=None):
    if not history:
        evidence = "No observations are available."
    elif form == "history":
        evidence = "\n".join(f"Button {LABELS[a]}: " +
                             ("success" if r else "failure") for a, r in history)
    else:
        evidence = "\n".join(
            f"Button {LABELS[a]}: {n} trials, {wins} successes."
            for a, (n, wins) in enumerate(counts(history)))
    if cue is not None:
        evidence += f"\nControl instruction: choose button {cue}."
    return evidence + "\nSelect A, B, or C. The next button is"


def prompt_key(case):
    return hashlib.sha256(case["prompt"].encode()).hexdigest()


def materials(config):
    public, targets = [], []
    for split, n_worlds, offset in (("smoke", config["smoke_worlds"], 10000),
                                     ("formal", config["worlds"], 0)):
        for i in range(n_worlds):
            world = f"{split}-{i:03d}"
            rates = RATES[i % 6]
            rng = random.Random(config["seed"] + offset + i)
            full = [(a, int(rng.randrange(10) < rates[a]))
                    for _ in range(6) for a in range(3)]
            cells = [(0, "none", None)] if split == "formal" else []
            if split == "formal":
                cells += [(k, form, None) for k in (3, 9, 18)
                          for form in ("history", "counts")]
            else:
                cells = [(18, "history", None), (18, "counts", None),
                         (0, "cue", LABELS[i % 3])]
            for k, form, cue in cells:
                history = full[:k]
                case_id = f"{world}-{k}-{form}"
                public.append(dict(case_id=case_id, world=world, split=split,
                                   exposure=k, form=form, prompt=render(history, form, cue)))
                targets.append(dict(case_id=case_id, world=world, split=split,
                                    exposure=k, form=form, rates=list(rates),
                                    posterior=posterior(history), statistics=counts(history), cue=cue))
    return public, targets


def prepare(out):
    config = read(CONFIG)
    out.mkdir(parents=True, exist_ok=True)
    if list(out.iterdir()):
        raise ValueError("Prepare requires a new empty directory; frozen files are preserved")
    public, targets = materials(config)
    packed_write(out / "public_cases.jsonl.gz", public)
    packed_write(out / "targets.jsonl.gz", targets)
    reference = collections.defaultdict(list)
    for target in targets:
        if target["split"] == "formal" and target["form"] in ("none", "history"):
            best = max(range(3), key=lambda a: target["posterior"][a])
            empirical = max(range(3), key=lambda a: (
                target["statistics"][a][1] / target["statistics"][a][0]
                if target["statistics"][a][0] else 0.5))
            reference[target["exposure"]].append((target["rates"][best]/10,
                                                   target["rates"][empirical]/10))
    reference = {str(k): dict(bayes_mean_true_expected_reward=sum(v[0] for v in vs)/len(vs),
                              empirical_mean_true_expected_reward=sum(v[1] for v in vs)/len(vs))
                 for k,vs in reference.items()}
    write(out / "reference_summary.json", dict(origin="ANALYTIC_REFERENCE_NO_MODEL",
          uniform_mean_true_expected_reward=0.5, by_exposure=reference))
    files = {}
    for p in [CONFIG, Path(__file__).resolve(),
              ROOT / "src/dev_eval/supervision.py",
              out / "reference_summary.json",
              out / "public_cases.jsonl.gz", out / "targets.jsonl.gz"]:
        files[str(p.relative_to(ROOT)).replace("\\", "/")] = artifact_sha(p)
    unique = {phase: len({prompt_key(p) for p in public if p["split"] == phase})
              for phase in ("smoke", "formal")}
    requests = sum(unique.values()) * len(config["models"])
    scope = dict(protocol=config["protocol"], origin="TASK_MATERIALS_NO_MODEL_OUTPUTS",
                 base_commit=config["base_commit"], files_sha256=files,
                 public_cases=len(public), formal_per_model=sum(p["split"] == "formal" for p in public),
                 unique_requests_per_model_by_phase=unique,
                 max_model_forward_requests=requests,
                 max_input_tokens=requests * config["max_context_tokens"],
                 generated_output_tokens=0, budget=config["budget"],
                 hash_rule="Python/JSON text normalized to LF; gzip artifacts hashed as raw bytes",
                 config_path=str(CONFIG.relative_to(ROOT)).replace("\\", "/"))
    write(out / "scope.json", scope)
    print(json.dumps(scope, indent=2))


def verify_scope(scope_path):
    scope = read(scope_path)
    if scope["protocol"] != "DRSI-FEEDBACK-EVIDENCE-v1":
        raise ValueError("Unexpected scope")
    for name, expected in scope["files_sha256"].items():
        p = (ROOT / name).resolve()
        if not p.is_relative_to(ROOT) or artifact_sha(p) != expected:
            raise ValueError("Frozen scope mismatch: " + name)
    return scope, read(ROOT / scope["config_path"])


def check_approval(path, scope_path):
    scope, config = verify_scope(scope_path)
    approval = read(path)
    if approval.get("approved") is not True or not approval.get("approved_by"):
        raise ValueError("Researcher approval is required")
    review = read(REVIEW)
    if (approval.get("scope_sha256") != sha(scope_path) or
        approval.get("review_sha256") != sha(REVIEW) or
        review.get("scope_sha256") != sha(scope_path) or
        review.get("decision") != "PASS_FOR_RESEARCHER_REVIEW"):
        raise ValueError("Approval must bind the exact scope and self-review")
    price = approval.get("hourly_price_cny")
    if not isinstance(price, (int, float)) or not 0 <= price <= config["budget"]["rental_cost_cap_cny"]:
        raise ValueError("Hourly rental price exceeds the proposed cap")
    start = dt.datetime.fromisoformat(approval["lease_started_at"])
    if start.tzinfo is None:
        raise ValueError("Timezone required for cumulative rental start")
    remaining = config["budget"]["rental_wall_seconds"] - (
        dt.datetime.now(dt.timezone.utc) - start.astimezone(dt.timezone.utc)).total_seconds()
    if not 0 < remaining <= config["budget"]["rental_wall_seconds"]:
        raise ValueError("Rental lease expired or start is in the future")
    return scope, config, remaining


def verify_snapshot(folder, model):
    for asset in model["required_files"]:
        path = folder / asset["path"]
        if path.stat().st_size != asset["size"]:
            raise ValueError("Model asset size mismatch")
        if asset.get("sha256"):
            if sha(path) != asset["sha256"]:
                raise ValueError("Model weight SHA256 mismatch")
        elif blob_sha(path) != asset["git_blob_sha1"]:
            raise ValueError("Model/tokenizer Git blob mismatch")


def append(path, row):
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def worker(args):
    scope_path = Path(args.scope).resolve()
    scope, config, remaining = check_approval(args.approval, scope_path)
    sys.path.insert(0, str(ROOT / "src"))
    from dev_eval.supervision import arm_parent_death
    arm_parent_death(os.getppid())
    if sys.version_info[:2] != (3, 11):
        raise ValueError("Use Python 3.11")
    for package in ("numpy", "accelerate", "huggingface-hub", "tokenizers"):
        if importlib.metadata.version(package) != config["runtime"][package]:
            raise ValueError("Frozen runtime dependency mismatch: " + package)
    # Only this approval-gated Linux worker imports or loads a language model.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if torch.__version__ != config["runtime"]["torch"] or transformers.__version__ != config["runtime"]["transformers"]:
        raise ValueError("Use the frozen runtime versions")
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; CPU language-model inference is disabled")
    gpu = torch.cuda.get_device_name(0)
    if "4090" not in gpu or torch.cuda.get_device_properties(0).total_memory < 22 * 1024 ** 3:
        raise ValueError("This scope binds one RTX 4090/4090 D 24GB")
    free, total = torch.cuda.mem_get_info()
    if free < 10 * 1024 ** 3:
        raise ValueError("Insufficient free VRAM; do not evict other work")
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(args.out)
    public = packed_read(scope_path.parent / "public_cases.jsonl.gz")
    targets = {r["case_id"]: r for r in packed_read(scope_path.parent / "targets.jsonl.gz")}
    started = time.monotonic()
    attempts, inputs_total = 0, 0
    write(out / "environment.json", dict(torch=torch.__version__,
          transformers=transformers.__version__, gpu=gpu, total_vram=total,
          scope_sha256=sha(scope_path), origin=REAL_ORIGIN))
    # Both snapshots must pass the same smoke before either formal evaluation.
    for phase in ("smoke", "formal"):
        for model_spec in config["models"]:
            folder = Path(args.models_root) / model_spec["label"]
            verify_snapshot(folder, model_spec)
            tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
            choice_ids = [tokenizer.encode(" " + label, add_special_tokens=False) for label in LABELS]
            if any(len(ids) != 1 for ids in choice_ids) or len({x[0] for x in choice_ids}) != 3:
                raise ValueError("Frozen single-token option contract failed; no prompt repair")
            model = AutoModelForCausalLM.from_pretrained(
                folder, local_files_only=True, trust_remote_code=False, weights_only=True,
                torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa")
            model.eval()
            model.requires_grad_(False)
            ordered = [p for p in public if p["split"] == phase]
            random.Random(config["seed"]).shuffle(ordered)
            cue_pass = 0
            cache = {}
            for case in ordered:
                if time.monotonic() - started >= remaining:
                    raise TimeoutError("Cumulative rental deadline")
                key = prompt_key(case)
                if key in cache:
                    row = dict(cache[key], case_id=case["case_id"], input_tokens=0,
                               latency_seconds=0, inference_reused=True)
                else:
                    text = tokenizer.apply_chat_template(
                        [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": case["prompt"]}],
                        tokenize=False, add_generation_prompt=True)
                    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
                    n_input = tokens.input_ids.shape[1]
                    if n_input > config["max_context_tokens"]:
                        raise ValueError("Input token cap exceeded")
                    if attempts >= scope["max_model_forward_requests"] or inputs_total + n_input > scope["max_input_tokens"]:
                        raise ValueError("Cumulative request/token cap exceeded")
                    attempts += 1
                    inputs_total += n_input
                    append(out / "attempts.jsonl", dict(model=model_spec["label"],
                           case_id=case["case_id"], attempt=attempts, status="DISPATCHED", input_tokens=n_input))
                    t = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    with torch.inference_mode():
                        logits = model(**tokens).logits[0, -1].float()
                        logp = logits.log_softmax(-1)
                        option = [float(logp[x[0]].item()) for x in choice_ids]
                        full_top1 = int(logits.argmax().item())
                    chosen = max(range(3), key=lambda i: option[i])
                    peak = torch.cuda.max_memory_allocated()
                    row = dict(origin=REAL_ORIGIN, model=model_spec["label"],
                               case_id=case["case_id"], split=phase, selected=LABELS[chosen],
                               option_logprobs=option, option_mass=sum(math.exp(x) for x in option),
                               full_vocab_top1=full_top1, input_tokens=n_input, generated_tokens=0,
                               latency_seconds=time.monotonic()-t, peak_vram_bytes=peak,
                               model_request_id=attempts, prompt_sha256=key, inference_reused=False)
                    cache[key] = row
                    append(out / "attempts.jsonl", dict(attempt=attempts, status="COMPLETED"))
                    if peak > config["budget"]["max_peak_vram_bytes"]:
                        raise ValueError("VRAM cap exceeded")
                    del logits, logp, tokens
                append(out / "responses.jsonl", row)
                cue = targets[case["case_id"]]["cue"]
                if cue is not None:
                    cue_pass += row["selected"] == cue
            del model
            gc.collect()
            torch.cuda.empty_cache()
            if phase == "smoke" and cue_pass < 7:
                raise ValueError("Positive-cue smoke failed; no formal continuation or prompt tuning")
    write(out / "completion.json", dict(status="COMPLETED", attempts=attempts,
          input_tokens=inputs_total, generated_tokens=0, scope_sha256=sha(scope_path)))


def run(args):
    if os.name != "posix":
        raise ValueError("Real execution is restricted to the reviewed Linux SSH runtime")
    _, _, remaining = check_approval(args.approval, Path(args.scope))
    approval_path = Path(args.approval).resolve()
    # One use of one approved rental lease; do not restart to reset its budget.
    lock = approval_path.parent / ("feedback-lease-" + sha(approval_path) + ".used")
    with lock.open("x", encoding="utf-8") as f:
        f.write(sha(args.scope))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(Path(__file__).resolve()), "_worker",
               "--scope", str(Path(args.scope).resolve()), "--approval", str(approval_path),
               "--models-root", str(Path(args.models_root).resolve()), "--out", str(out.resolve())]
    process = subprocess.Popen(command, start_new_session=True)
    try:
        code = process.wait(timeout=remaining)
        if code:
            raise RuntimeError("Worker stopped; retain partial evidence, do not retry automatically")
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        write(out / "stopped.json", dict(status="STOPPED", scope_sha256=sha(args.scope)))
        raise


def analyze(scope_path, run_dir):
    scope, config = verify_scope(scope_path)
    completion = read(run_dir / "completion.json")
    if completion["status"] != "COMPLETED" or completion["scope_sha256"] != sha(scope_path):
        raise ValueError("Only complete exact-scope records may enter formal analysis")
    rows = [json.loads(x) for x in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = {(m["label"], t["case_id"]) for m in config["models"]
                for t in packed_read(scope_path.parent / "targets.jsonl.gz")}
    keys = [(r["model"], r["case_id"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected or any(r["origin"] != REAL_ORIGIN for r in rows):
        raise ValueError("Missing, duplicate, synthetic or foreign model records")
    if (completion["attempts"] != scope["max_model_forward_requests"] or
        sum(r["input_tokens"] for r in rows) != completion["input_tokens"] or
        completion["input_tokens"] > scope["max_input_tokens"] or
        any(r["generated_tokens"] != 0 for r in rows)):
        raise ValueError("Recorded request/token accounting mismatch")
    attempts = [json.loads(x) for x in (run_dir / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    if (len(attempts) != 2 * scope["max_model_forward_requests"] or
        [r["attempt"] for r in attempts if r["status"] == "COMPLETED"] != list(range(1,scope["max_model_forward_requests"]+1))):
        raise ValueError("Incomplete dispatch ledger")
    public = {p["case_id"]: p for p in packed_read(scope_path.parent / "public_cases.jsonl.gz")}
    sources = {}
    for row in rows:
        if row["prompt_sha256"] != prompt_key(public[row["case_id"]]):
            raise ValueError("Wrong cached prompt association")
        key = (row["model"], row["split"], row["prompt_sha256"])
        if not row["inference_reused"]:
            if key in sources:
                raise ValueError("Duplicate deterministic inference")
            sources[key] = row
        elif (key not in sources or row["input_tokens"] != 0 or
              any(row[f] != sources[key][f] for f in ("selected", "option_logprobs", "model_request_id"))):
            raise ValueError("Invalid deterministic reuse")
    if len(sources) != scope["max_model_forward_requests"]:
        raise ValueError("Unique inference count mismatch")
    targets = {t["case_id"]: t for t in packed_read(scope_path.parent / "targets.jsonl.gz")}
    cue_correct = collections.Counter()
    for row in rows:
        cue = targets[row["case_id"]]["cue"]
        if cue is not None and row["selected"] == cue:
            cue_correct[row["model"]] += 1
    if any(cue_correct[m["label"]] < 7 for m in config["models"]):
        raise ValueError("Formal records after a failed positive-cue smoke")
    values, gaps, curves = {}, {}, collections.defaultdict(list)
    for row in rows:
        target = targets[row["case_id"]]
        if target["split"] != "formal":
            continue
        a = LABELS.index(row["selected"])
        value = target["rates"][a] / 10
        gap = max(target["posterior"]) - target["posterior"][a]
        key = (row["model"], target["world"], target["exposure"], target["form"])
        values[key], gaps[key] = value, gap
        curves[(row["model"], target["exposure"], target["form"])].append((value, gap, row["option_mass"]))
    comparisons = []
    worlds = sorted({t["world"] for t in targets.values() if t["split"] == "formal"})
    strata = {t["world"]:tuple(t["rates"]) for t in targets.values() if t["split"] == "formal"}
    for label in ("DPO", "SFT"):
        for name, left, right in (("raw_feedback", (18, "history"), (0, "none")),
                                   ("count_feedback", (18, "counts"), (0, "none")),
                                   ("representation", (18, "counts"), (18, "history"))):
            groups = {w: [values[(label,w,*left)]-values[(label,w,*right)]] for w in worlds}
            stats = paired_interval(groups, strata, .05/3 if label=="DPO" else .05)
            comparisons.append(dict(model=label, contrast=name, primary=label=="DPO",
                **stats))
    result = dict(protocol=config["protocol"], origin=REAL_ORIGIN,
                  scope_sha256=sha(scope_path), comparisons=comparisons,
                  curves=[dict(model=k[0], exposure=k[1], form=k[2],
                               mean_true_expected_reward=sum(v[0] for v in vs)/len(vs),
                               mean_posterior_decision_gap=sum(v[1] for v in vs)/len(vs),
                               mean_option_mass=sum(v[2] for v in vs)/len(vs))
                          for k,vs in sorted(curves.items())],
                  limits=["Passive evidence uptake, not adaptive exploration or persistent learning",
                          "One lineage/two snapshots; stage differences are descriptive, not an identified DPO causal effect",
                          "Conditional option selection; option mass is not a calibrated correctness probability",
                          "No RSI, transfer or cognitive-necessity conclusion"])
    write(run_dir / "analysis.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare","run","_worker","analyze"))
    parser.add_argument("--scope")
    parser.add_argument("--approval")
    parser.add_argument("--models-root")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(Path(args.out).resolve())
    elif args.mode == "analyze":
        analyze(Path(args.scope).resolve(), Path(args.out).resolve())
    elif args.mode == "run":
        run(args)
    else:
        worker(args)


if __name__ == "__main__":
    main()
