"""One fixed feedback-mechanism evaluation. Prepare/analyze are inference-free.

Only the approval-gated, supervised Linux worker may download/load model weights.
CPU doubles must declare TEST_DOUBLE. No generation, training, retry or resume.
"""
import argparse
import collections
import datetime as dt
from decimal import Decimal, ROUND_FLOOR
import gc
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
from pathlib import Path
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import check_feedback_mechanism_design as design
from dev_eval.common import atomic_json
from dev_eval.supervision import WallBudget, supervised

PROTOCOL = "DRSI-FEEDBACK-MECHANISM-v1"
CONFIG = ROOT / "configs/feedback-mechanism-v1.json"
EVIDENCE = ROOT / "evidence" / PROTOCOL
SCOPE = EVIDENCE / "runtime_scope.json"
CASES = EVIDENCE / "runtime_cases.jsonl.gz"
REVIEW = ROOT / "docs/reviews/DRSI-feedback-mechanism-v1-review.json"
RUN = ROOT / "results" / PROTOCOL
REAL = "REAL_MODEL_NEXT_TOKEN_EVALUATION"
DOUBLE = "TEST_DOUBLE"
BOUND_FILES = (
    "RESEARCH_CONSTITUTION.md", "AGENTS.md",
    "scripts/feedback_mechanism_run.py", "scripts/check_feedback_mechanism_design.py",
    "src/dev_eval/supervision.py", "src/dev_eval/common.py", "src/dev_eval/store.py",
    "configs/feedback-mechanism-v1.json", "tests/test_feedback_mechanism_run.py",
    "docs/proposals/DRSI-feedback-mechanism-v1.md",
    "docs/proposals/DRSI-feedback-mechanism-v1-operations.md",
    "evidence/DRSI-FEEDBACK-MECHANISM-v1/design_check.json",
    "evidence/DRSI-FEEDBACK-MECHANISM-v1/design_evidence.json",
    "evidence/DRSI-FEEDBACK-MECHANISM-v1/runtime_sources.json",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    data = Path(path).read_bytes()
    if Path(path).suffix in (".py", ".json", ".md"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def append(path, value):
    with Path(path).open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def generated_cases():
    result = []
    for label in design.LABELS:
        result.append(dict(case_id="q-cue-" + label, phase="qualification", kind="cue",
                           target=label, prompt=design.cue_prompt(label)))
    for i, world in enumerate(design.qualification_worlds()):
        for c in range(4):
            result.append(dict(case_id=f"q-map-{i:02d}-{c}", phase="qualification",
                               kind="MAP", target=world["mapping"][c],
                               prompt=design.render(world, "MAP", c, qualification=True)))
    for i, world in enumerate(design.worlds()):
        for view in design.VIEWS:
            for c in range(4):
                result.append(dict(case_id=f"f-{i:03d}-{view}-{c}", phase="formal",
                                   kind=view, episode=i, block=world["block"], category=c,
                                   target=world["mapping"][c],
                                   prompt=design.render(world, view, c)))
    return result


def packed_cases(cases):
    text = "".join(json.dumps(c, sort_keys=True) + "\n" for c in cases).encode("utf-8")
    stream = io.BytesIO()
    # gzip.compress(mtime=0) can delegate its OS header byte to platform zlib.
    with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as archive:
        archive.write(text)
    return stream.getvalue()


def prepare():
    if RUN.exists():
        raise ValueError("One-shot study already claimed; cannot regenerate its scope")
    cases = generated_cases()
    payload = packed_cases(cases)
    CASES.write_bytes(payload)
    config = read(CONFIG)
    scope = dict(protocol=PROTOCOL, origin="PREPARED_TASKS_NOT_MODEL_RESULTS",
                 base_design_commit="77698ee47a900365667dba96d0bef8d06ca87497",
                 files_sha256={p: file_hash(ROOT / p) for p in BOUND_FILES},
                 cases_sha256=file_hash(CASES), cases_file=CASES.name,
                 unique_prompts_per_checkpoint=len({c["prompt"] for c in cases}),
                 records_per_checkpoint=dict(collections.Counter(c["phase"] for c in cases)),
                 max_sample_forwards=9288, max_padded_input_tokens=4755456,
                 generated_tokens=0, training_steps=0,
                 execution_order=[["qualification", "step16000"],
                                  ["qualification", "step143000"],
                                  ["formal", "step143000"], ["formal", "step16000"]],
                 runtime=config["runtime"], budget=config["budget"],
                 hash_rule="Repository text: SHA256 with CRLF normalized to LF; gzip: raw bytes")
    atomic_json(SCOPE, scope)
    verify_scope()
    return scope


def verify_scope():
    scope, config = read(SCOPE), read(CONFIG)
    if scope["protocol"] != PROTOCOL or config["protocol"] != PROTOCOL:
        raise ValueError("Protocol mismatch")
    if set(scope["files_sha256"]) != set(BOUND_FILES):
        raise ValueError("Missing or extra scope bindings")
    for path, expected in scope["files_sha256"].items():
        if file_hash(ROOT / path) != expected:
            raise ValueError("Frozen source binding mismatch: " + path)
    if scope["cases_file"] != CASES.name or file_hash(CASES) != scope["cases_sha256"]:
        raise ValueError("Frozen cases mismatch")
    cases = [json.loads(line) for line in gzip.decompress(CASES.read_bytes()).splitlines()]
    if cases != generated_cases():
        raise ValueError("Cases differ from the fixed, reviewed design")
    if (len(cases) != 4644 or len({c["case_id"] for c in cases}) != 4644
            or len({c["prompt"] for c in cases}) != 4644
            or scope["max_sample_forwards"] != 9288
            or scope["max_padded_input_tokens"] != 9288 * 512
            or scope["runtime"] != config["runtime"] or scope["budget"] != config["budget"]):
        raise ValueError("Scope dimensions/runtime/budget mismatch")
    if (list(config["models"]) != list(design.CHECKPOINTS)
            or any(config["models"][k]["revision"] != v for k, v in design.CHECKPOINTS.items())):
        raise ValueError("Wrong training checkpoints")
    if (config["batch_size"] != 8 or config["max_context_tokens"] != 512
            or config["padding_side"] != "right" or config["pad_token_id"] != 0
            or config["add_special_tokens"] is not False
            or config["model_dtype"] != "bfloat16"
            or config["attention_implementation"] != "eager"
            or scope["execution_order"] != [["qualification", "step16000"],
                 ["qualification", "step143000"], ["formal", "step143000"],
                 ["formal", "step16000"]]):
        raise ValueError("Frozen execution contract changed")
    return scope, config, cases


def aware(value):
    stamp = dt.datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("Timezone required")
    return stamp.astimezone(dt.timezone.utc)


def rental_window(approval, budget, now=None):
    """A provider-confirmed shutdown is required: stopping Python does not stop billing."""
    now = now or dt.datetime.now(dt.timezone.utc)
    site = approval["site"]
    start, stop = aware(site["lease_started_at"]), aware(site["provider_auto_stop_at"])
    price, fees = Decimal(str(site["hourly_price_cny"])), Decimal(str(site["fixed_charge_cny"]))
    quantum = site["billing_quantum_seconds"]
    if (not price.is_finite() or not fees.is_finite() or price < 0 or fees < 0
            or isinstance(quantum, bool) or not isinstance(quantum, int) or quantum < 1
            or not site.get("auto_stop_confirmed_by")):
        raise ValueError("Invalid price, billing quantum or unconfirmed provider shutdown")
    cap = Decimal(str(budget["rental_cost_cap_cny"]))
    if fees > cap or start > now:
        raise ValueError("Fees exceed cap or rental start is in future")
    seconds = budget["rental_wall_seconds"]
    if price:
        blocks = ((cap - fees) * 3600 / (price * quantum)).to_integral_value(rounding=ROUND_FLOOR)
        seconds = min(seconds, int(blocks) * quantum)
    limit = start + dt.timedelta(seconds=seconds)
    if stop > limit or stop <= now:
        raise ValueError("Provider shutdown must be before both caps and after now")
    remaining = (stop - now).total_seconds()
    if remaining <= 0:
        raise ValueError("Rental budget exhausted")
    return remaining


def validate_approval(approval, scope_hash, review_hash, review, config, now=None):
    if approval.get("approved") is not True or not approval.get("approved_by"):
        raise ValueError("Researcher approval required")
    if (approval.get("protocol") != PROTOCOL or approval.get("scope_sha256") != scope_hash
            or approval.get("review_sha256") != review_hash
            or review.get("scope_sha256") != scope_hash
            or review.get("decision") != "PASS_FOR_RESEARCHER_REVIEW"):
        raise ValueError("Exact scope/review approval mismatch")
    if approval.get("accept_allocator_only_vram_limit") is not True:
        raise ValueError("Researcher must explicitly accept the allocator measurement boundary")
    for field in ("hostname", "gpu_uuid", "gpu_name"):
        if not isinstance(approval.get("site", {}).get(field), str) or not approval["site"][field]:
            raise ValueError("Exact site binding required: " + field)
    return rental_window(approval, config["budget"], now)


def authorize(path):
    # Refuse explicit nonapproval even before source/model/network preflight.
    approval = read(path)
    if approval.get("approved") is not True or not approval.get("approved_by"):
        raise ValueError("Researcher approval required")
    scope, config, cases = verify_scope()
    review = read(REVIEW)
    if file_hash(ROOT / review["checks_file"]) != review["checks_sha256"]:
        raise ValueError("Self-review evidence changed")
    remaining = validate_approval(approval, file_hash(SCOPE), file_hash(REVIEW),
                                  review, config)
    return approval, scope, config, cases, remaining


def padded_inputs(token_rows, cap=512, pad=0):
    if not token_rows or any(not row or len(row) > cap for row in token_rows):
        raise ValueError("Empty input or context cap exceeded; truncation forbidden")
    lengths = [len(row) for row in token_rows]
    return ([[*row, *([pad] * (cap - len(row)))] for row in token_rows],
            [[1] * n + [0] * (cap - n) for n in lengths],
            [list(range(cap)) for _ in lengths], lengths)


def last_token_rows(logits, lengths):
    # Works with NumPy test tensors and the same PyTorch advanced-index semantics.
    return logits[list(range(len(lengths))), [n - 1 for n in lengths], :]


def option_metrics(logits, log_partition):
    if len(logits) != 4 or not all(math.isfinite(x) for x in [*logits, log_partition]):
        raise ValueError("Non-finite or invalid option logits")
    if log_partition + 1e-5 < max(logits):
        raise ValueError("Invalid full-vocabulary partition")
    mass = sum(math.exp(x - log_partition) for x in logits)
    if not 0 <= mass <= 1.00001:
        raise ValueError("Option probability mass outside [0,1]")
    chosen = max(range(4), key=lambda i: logits[i])
    ordered = sorted(logits, reverse=True)
    return dict(selected=design.LABELS[chosen], option_mass=mass,
                top_two_margin=ordered[0] - ordered[1])


def check_loading_info(info):
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError("Incomplete or incompatible checkpoint load")
    pattern = r"gpt_neox\.layers\.\d+\.attention\.(bias|masked_bias)"
    if any(not re.fullmatch(pattern, key) for key in info.get("unexpected_keys", [])):
        raise ValueError("Unreviewed unexpected checkpoint keys")


def qualification(rows_by_case, cases):
    picked = {r["case_id"]: r["selected"] for r in rows_by_case}
    counts = {kind: sum(picked.get(c["case_id"]) == c["target"]
                        for c in cases if c["kind"] == kind) for kind in ("cue", "MAP")}
    return dict(cue_correct_of_4=counts["cue"], MAP_correct_of_32=counts["MAP"],
                passed=(counts["cue"] == 4 and counts["MAP"] >= 28))


class Journal:
    def __init__(self, out, origin, budget, scope_hash, deadline, clock=time.monotonic):
        if origin not in (REAL, DOUBLE):
            raise ValueError("Explicit real or TEST_DOUBLE origin required")
        self.out, self.origin, self.budget = Path(out), origin, budget
        self.scope_hash, self.deadline, self.clock = scope_hash, deadline, clock
        self.samples, self.tokens, self.batch_id = 0, 0, 0
        self.download_reserved = 0

    def time_check(self):
        if self.clock() >= self.deadline:
            raise TimeoutError("Whole-run deadline")

    def reserve(self, step, phase, cases):
        self.time_check()
        count = len(cases)
        if (self.samples + count > 9288 or self.tokens + count * 512 > 4755456):
            raise ValueError("Cumulative sample/token cap")
        self.batch_id += 1
        self.samples += count
        self.tokens += count * 512
        append(self.out / "attempts.jsonl", dict(status="DISPATCHED", batch_id=self.batch_id,
               step=step, phase=phase, case_ids=[c["case_id"] for c in cases],
               reserved_samples=count, padded_input_tokens=count * 512))
        return self.batch_id

    def event(self, name, **fields):
        append(self.out / "events.jsonl", dict(event=name, origin=self.origin, **fields))


def execute(cases, config, scope, backend, journal):
    """TEST_DOUBLE injection is confined to this inference-agnostic engine."""
    if backend.origin != journal.origin:
        raise ValueError("Backend/journal origin mismatch")
    qualified, current = {}, None
    for phase, step in scope["execution_order"]:
        journal.time_check()
        if phase == "formal" and set(qualified) != set(config["models"]):
            raise ValueError("Both checkpoints must qualify before ANY formal evaluation")
        if current != step:
            backend.close()
            backend.load(step, journal)
            current = step
        selected = [c for c in cases if c["phase"] == phase]
        if phase == "formal":
            random.Random(config["seed"]).shuffle(selected)
        phase_rows = []
        for start in range(0, len(selected), config["batch_size"]):
            batch = selected[start:start + config["batch_size"]]
            batch_id = journal.reserve(step, phase, batch)
            begun = time.monotonic()
            scores = None
            try:
                # Gold labels and case metadata NEVER enter the backend.
                scores = backend.score([c["prompt"] for c in batch])
                journal.time_check()
                if len(scores) != len(batch):
                    raise ValueError("Incomplete backend batch")
                for case, score in zip(batch, scores):
                    metrics = option_metrics(score["option_logits"], score["log_partition"])
                    if not 0 < score["visible_tokens"] <= 512:
                        raise ValueError("Invalid visible input length")
                    row = dict(origin=journal.origin, step=step, phase=phase,
                               case_id=case["case_id"], prompt_sha256=prompt_hash(case["prompt"]),
                               batch_id=batch_id, padded_input_tokens=512, generated_tokens=0,
                               **score, **metrics)
                    append(journal.out / "responses.jsonl", row)
                    phase_rows.append(row)
                append(journal.out / "attempts.jsonl", dict(status="COMPLETED", batch_id=batch_id,
                       latency_seconds=time.monotonic() - begun))
            except BaseException as exc:
                journal.event("BATCH_FAILED", step=step, phase=phase, batch_id=batch_id,
                              error_type=type(exc).__name__, error=str(exc),
                              returned_scores_repr=repr(scores)[:8192])
                raise
        if phase == "qualification":
            verdict = qualification(phase_rows, selected)
            journal.event("QUALIFICATION", step=step, **verdict)
            if not verdict["passed"]:
                raise ValueError("Qualification failed; no repair, retry or formal continuation")
            qualified[step] = verdict
    backend.close()
    journal.time_check()
    completion = dict(status="COMPLETED", origin=journal.origin,
                      scope_sha256=journal.scope_hash, sample_forwards=journal.samples,
                      padded_input_tokens=journal.tokens, batches=journal.batch_id,
                      download_reserved_bytes=journal.download_reserved,
                      qualified=qualified, generated_tokens=0,
                      responses_sha256=file_hash(journal.out / "responses.jsonl"),
                      attempts_sha256=file_hash(journal.out / "attempts.jsonl"),
                      events_sha256=file_hash(journal.out / "events.jsonl"))
    atomic_json(journal.out / "completion.json", completion)
    return completion


def verify_asset(path, asset):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != asset["size"]:
        raise ValueError("Missing/wrong-sized model asset: " + asset["path"])
    data_hash = hashlib.sha256()
    blob_hash = hashlib.sha1(("blob " + str(asset["size"]) + "\0").encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            data_hash.update(block)
            blob_hash.update(block)
    if asset.get("sha256"):
        valid = data_hash.hexdigest() == asset["sha256"]
    else:
        valid = blob_hash.hexdigest() == asset["git_blob_sha1"]
    if not valid:
        raise ValueError("Model asset hash mismatch: " + asset["path"])


def snapshot(model, config, journal):
    directory = ROOT / "cache/feedback-mechanism-v1" / model["revision"]
    directory.mkdir(parents=True, exist_ok=True)
    for asset in model["files"]:
        journal.time_check()
        path = directory / asset["path"]
        if path.exists():
            verify_asset(path, asset)
            journal.event("ASSET_CACHE_HIT", revision=model["revision"], file=asset["path"])
            continue
        # Reserve the full file before network dispatch; never retry a partial file.
        planned = journal.download_reserved + asset["size"]
        if planned > config["budget"]["max_asset_download_bytes"]:
            raise ValueError("Cumulative asset download cap")
        journal.download_reserved = planned
        journal.event("DOWNLOAD_RESERVED", revision=model["revision"], file=asset["path"],
                      reserved_bytes=asset["size"], cumulative_bytes=planned)
        part = path.with_suffix(path.suffix + ".part")
        url = "https://huggingface.co/EleutherAI/pythia-1b/resolve/" + model["revision"] + "/" + asset["path"]
        with part.open("xb") as output, urllib.request.urlopen(url, timeout=30) as response:
            received = 0
            while True:
                journal.time_check()
                block = response.read(min(1024 * 1024, asset["size"] - received + 1))
                if not block:
                    break
                received += len(block)
                if received > asset["size"]:
                    raise ValueError("Asset response exceeds pinned size")
                output.write(block)
            output.flush()
            os.fsync(output.fileno())
        verify_asset(part, asset)
        part.replace(path)
        journal.event("DOWNLOAD_COMPLETE", revision=model["revision"], file=asset["path"],
                      actual_bytes=received)
    return directory


class RealBackend:
    origin = REAL

    def __init__(self, config, approval, out):
        self.config, self.approval, self.out = config, approval, out
        self.model = None
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        for name, expected in config["runtime"]["packages"].items():
            if importlib.metadata.version(name) != expected:
                raise ValueError("Frozen runtime version mismatch: " + name)
        if sys.version_info[:2] != (3, 11):
            raise ValueError("Real runtime requires Python 3.11")
        if platform.machine().lower() not in ("x86_64", "amd64"):
            raise ValueError("Reviewed Linux runtime requires x86_64")
        import torch
        self.torch = torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Exactly one CUDA GPU is required; CPU model inference disabled")
        properties = torch.cuda.get_device_properties(0)
        observed = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
            text=True, timeout=5).strip()
        lines = observed.splitlines()
        if len(lines) != 1:
            raise ValueError("One physical GPU is required")
        uuid, name, driver = [x.strip() for x in lines[0].split(",", 2)]
        site = approval["site"]
        if (socket.gethostname() != site["hostname"] or uuid != site["gpu_uuid"]
                or name != site["gpu_name"] or "4090" not in name
                or not 22 * 1024 ** 3 <= properties.total_memory <= 26 * 1024 ** 3):
            raise ValueError("Reviewed host/GPU mismatch")
        if shutil.disk_usage(ROOT).free < config["budget"]["minimum_free_disk_bytes"]:
            raise ValueError("Insufficient disk")
        torch.cuda.set_per_process_memory_fraction(
            config["budget"]["max_allocator_reserved_bytes"] / properties.total_memory, 0)
        torch.manual_seed(config["seed"])
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
        atomic_json(out / "environment.json", dict(
            origin=REAL, python=sys.version, packages=config["runtime"]["packages"],
            hostname=socket.gethostname(), gpu_uuid=uuid, gpu_name=name,
            driver_version=driver, kernel=platform.release(),
            GPU_total_bytes=properties.total_memory, torch_CUDA=torch.version.cuda,
            memory_limit_scope="PyTorch caching allocator; not whole-process instantaneous VRAM"))

    def load(self, step, journal):
        self.close()
        folder = snapshot(self.config["models"][step], self.config, journal)
        from tokenizers import Tokenizer
        from transformers import AutoModelForCausalLM
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.choice_ids = [self.tokenizer.encode(" " + x, add_special_tokens=False).ids
                           for x in design.LABELS]
        if self.choice_ids != [[329], [378], [330], [399]]:
            raise ValueError("Pinned single-token choices changed")
        self.choice_ids = [x[0] for x in self.choice_ids]
        self.model, info = AutoModelForCausalLM.from_pretrained(
            str(folder), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, weights_only=True, dtype=self.torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="eager", output_loading_info=True)
        # Do not silently evaluate random/missing weights.
        check_loading_info(info)
        self.model.eval()
        self.model.requires_grad_(False)
        if any(p.dtype != self.torch.bfloat16 or p.device.type != "cuda"
               for p in self.model.parameters()):
            raise ValueError("Unexpected dtype or CPU/offloaded model parameters")
        journal.event("CHECKPOINT_LOADED", step=step,
                      revision=self.config["models"][step]["revision"],
                      parameters=sum(p.numel() for p in self.model.parameters()),
                      dtype="bfloat16", loading_info=info)
        self.check_memory()

    def check_memory(self):
        peak = self.torch.cuda.max_memory_reserved()
        if peak > self.config["budget"]["max_allocator_reserved_bytes"]:
            raise MemoryError("CUDA allocator reserved-memory cap exceeded")
        return peak

    def score(self, prompts):
        encoded = [self.tokenizer.encode(p, add_special_tokens=False).ids for p in prompts]
        for p, ids in zip(prompts, encoded):
            for label, token_id in zip(design.LABELS, self.choice_ids):
                if self.tokenizer.encode(p + " " + label, add_special_tokens=False).ids != ids + [token_id]:
                    raise ValueError("Option continuation boundary mismatch")
        ids, masks, positions, lengths = padded_inputs(encoded)
        t = self.torch
        tensors = {key: t.tensor(value, dtype=t.long, device="cuda:0")
                   for key, value in (("input_ids", ids), ("attention_mask", masks),
                                      ("position_ids", positions))}
        with t.inference_mode():
            output = self.model(**tensors, use_cache=False, return_dict=True,
                                output_hidden_states=False, output_attentions=False)
            final = last_token_rows(output.logits, lengths).float()
            log_z = final.logsumexp(-1).cpu().tolist()
            option = final[:, self.choice_ids].cpu().tolist()
            top = final.argmax(-1).cpu().tolist()
        t.cuda.synchronize()
        peak = self.check_memory()
        del output, final, tensors
        return [dict(option_logits=o, log_partition=z, full_top1_token_id=k,
                     visible_tokens=n, allocator_peak_reserved_bytes=peak)
                for o, z, k, n in zip(option, log_z, top, lengths)]

    def close(self):
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            self.torch.cuda.empty_cache()


def _worker(payload, deadline):
    approval, scope, config, cases, remaining = authorize(payload["approval"])
    if os.name != "posix" or not sys.platform.startswith("linux"):
        raise ValueError("Real worker is Linux-only")
    out = Path(payload["out"])
    deadline = min(deadline, time.monotonic() + remaining)
    journal = Journal(out, REAL, config["budget"], file_hash(SCOPE), deadline)
    backend = RealBackend(config, approval, out)
    try:
        execute(cases, config, scope, backend, journal)
    finally:
        backend.close()


def run(approval_path):
    approval, scope, config, _, remaining = authorize(approval_path)
    if os.name != "posix" or not sys.platform.startswith("linux"):
        raise ValueError("Real execution requires Linux")
    # Fixed one-shot study directory prevents a new run_id/approval from resetting it.
    RUN.mkdir(parents=True, exist_ok=False)
    for name, source in (("scope.json", SCOPE), ("review.json", REVIEW),
                         ("approval.json", Path(approval_path))):
        shutil.copyfile(source, RUN / name)
    atomic_json(RUN / "identity.json", dict(origin=REAL, protocol=PROTOCOL,
                scope_sha256=file_hash(SCOPE), review_sha256=file_hash(REVIEW),
                approval_sha256=file_hash(approval_path)))
    remaining = rental_window(approval, config["budget"])
    lease = WallBudget(RUN / "wall_budget.json", remaining, PROTOCOL)
    try:
        supervised(_worker, dict(approval=str(Path(approval_path).resolve()),
                                 out=str(RUN)), lease)
        atomic_json(RUN / "finished.json", dict(status="COMPLETED", origin=REAL))
    except BaseException as exc:
        atomic_json(RUN / "finished.json", dict(status="STOPPED", origin=REAL,
                    error_type=type(exc).__name__, error=str(exc)))
        raise


def summarize(answers, cases, origin):
    lookup = {c["case_id"]: c for c in cases}
    grouped = collections.defaultdict(list)
    for row in answers:
        case = lookup[row["case_id"]]
        if case["phase"] != "formal":
            continue
        key = (row["step"], case["kind"])
        value = int(row["selected"] == case["target"])
        grouped[key].append(value)
    scores = {k: sum(v) / len(v) for k, v in grouped.items()}
    if len(scores) != 6:
        raise ValueError("All six formal cells required")
    # Fractions preserve declared thresholds exactly on the finite census.
    from fractions import Fraction
    exact = {k: Fraction(sum(v), len(v)) for k, v in grouped.items()}
    summary = design.score_summary(exact)
    decision = design.classify(exact)
    breakdown = {}
    for field in ("block", "category"):
        values = {}
        for x in sorted({c[field] for c in cases if c["phase"] == "formal"}):
            cells = collections.defaultdict(list)
            for r in answers:
                c = lookup[r["case_id"]]
                if c["phase"] == "formal" and c[field] == x:
                    cells[(r["step"], c["kind"])].append(int(r["selected"] == c["target"]))
            precise = {k: Fraction(sum(v), len(v)) for k, v in cells.items()}
            values[str(x)] = design.score_summary(precise)
        breakdown[field] = values
    if decision in ("ENCODING_COMPENSATION_PATTERN", "BINDING_COMPENSATION_PATTERN"):
        sign = summary["stage_gaps"]["NEG"]
        if any(v["stage_gaps"]["NEG"] * sign <= 0 for v in breakdown["block"].values()):
            decision = "LEXICAL_BLOCK_INCONSISTENCY_LIMITS_PURE_PATTERN"
    compensation = {step: dict(
        bE=scores[(step, "LABEL")] - scores[(step, "NEG")],
        bG=scores[(step, "MAP")] - scores[(step, "LABEL")]) for step in design.CHECKPOINTS}
    return dict(origin=origin, protocol=PROTOCOL, **summary, decision=decision,
                within_stage_compensation=compensation, breakdown=breakdown,
                inferential_scope="Complete fixed census; no population CI or universal developmental claim")


def validate_records(run_dir, scope, cases, expected_origin=REAL):
    if expected_origin not in (REAL, DOUBLE):
        raise ValueError("Explicit audit origin required")
    completion = read(run_dir / "completion.json")
    finished = read(run_dir / "finished.json")
    if (finished.get("status") != "COMPLETED" or finished.get("origin") != expected_origin
            or completion.get("status") != "COMPLETED" or completion.get("origin") != expected_origin
            or completion.get("scope_sha256") != file_hash(SCOPE)):
        raise ValueError("Only complete exact-scope REAL_MODEL records enter formal analysis")
    identity = read(run_dir / "identity.json")
    if (identity.get("origin") != expected_origin
            or identity.get("scope_sha256") != file_hash(SCOPE)
            or identity.get("scope_sha256") != file_hash(run_dir / "scope.json")):
        raise ValueError("Run identity binding mismatch")
    if expected_origin == REAL:
        approval, review = read(run_dir / "approval.json"), read(run_dir / "review.json")
        if (identity.get("review_sha256") != file_hash(run_dir / "review.json")
            or identity.get("approval_sha256") != file_hash(run_dir / "approval.json")
            or approval.get("approved") is not True or not approval.get("approved_by")
            or approval.get("scope_sha256") != identity["scope_sha256"]
            or approval.get("review_sha256") != identity["review_sha256"]
            or review.get("scope_sha256") != identity["scope_sha256"]
            or review.get("decision") != "PASS_FOR_RESEARCHER_REVIEW"):
            raise ValueError("Archived approval/review mismatch")
        environment = read(run_dir / "environment.json")
        if (environment.get("origin") != REAL
            or environment.get("packages") != scope["runtime"]["packages"]
            or any(environment.get(k) != approval["site"][k]
                   for k in ("hostname", "gpu_uuid", "gpu_name"))):
            raise ValueError("Runtime/site provenance mismatch")
    for name in ("responses", "attempts", "events"):
        if file_hash(run_dir / (name + ".jsonl")) != completion[name + "_sha256"]:
            raise ValueError("Raw archive hash mismatch")
    answers, attempts = rows(run_dir / "responses.jsonl"), rows(run_dir / "attempts.jsonl")
    expected = {(step, c["case_id"]) for step in design.CHECKPOINTS for c in cases}
    keys = [(r["step"], r["case_id"]) for r in answers]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Missing or duplicate model records")
    by_case = {c["case_id"]: c for c in cases}
    dispatch, complete = {}, set()
    for entry in attempts:
        bid = entry["batch_id"]
        if entry["status"] == "DISPATCHED" and bid not in dispatch:
            n = entry["reserved_samples"]
            if (bid != len(dispatch) + 1 or set(dispatch) != complete
                    or not 1 <= n <= 8 or len(entry["case_ids"]) != n
                    or len(set(entry["case_ids"])) != n
                    or entry["padded_input_tokens"] != n * 512):
                raise ValueError("Invalid batch reservation/order")
            dispatch[bid] = entry
        elif entry["status"] == "COMPLETED" and bid in dispatch and bid not in complete:
            complete.add(bid)
        else:
            raise ValueError("Invalid or incomplete dispatch ledger")
    if (set(dispatch) != complete or len(dispatch) != completion["batches"]
            or completion["sample_forwards"] != 9288
            or completion["padded_input_tokens"] != 4755456
            or sum(x["reserved_samples"] for x in dispatch.values()) != 9288
            or sum(x["padded_input_tokens"] for x in dispatch.values()) != 4755456):
        raise ValueError("Budget/dispatch accounting mismatch")
    memberships = collections.Counter()
    for r in answers:
        case = by_case[r["case_id"]]
        batch = dispatch[r["batch_id"]]
        memberships[(r["batch_id"], r["case_id"])] += 1
        metrics = option_metrics(r["option_logits"], r["log_partition"])
        if (r.get("origin") != expected_origin or r["phase"] != case["phase"]
                or r["prompt_sha256"] != prompt_hash(case["prompt"])
                or r["generated_tokens"] != 0 or r["padded_input_tokens"] != 512
                or not 0 < r["visible_tokens"] <= 512
                or r["step"] != batch["step"] or r["phase"] != batch["phase"]
                or r["case_id"] not in batch["case_ids"]
                or any(not math.isfinite(r[k]) or abs(r[k] - metrics[k]) > 1e-8
                       for k in ("option_mass", "top_two_margin"))
                or not 0 <= r["allocator_peak_reserved_bytes"] <= scope["budget"]["max_allocator_reserved_bytes"]
                or not isinstance(r["full_top1_token_id"], int)
                or not 0 <= r["full_top1_token_id"] < 50304
                or r["selected"] != metrics["selected"]):
            raise ValueError("Synthetic, foreign, misassociated or incorrectly scored row")
    if set(memberships) != {(bid, cid) for bid, b in dispatch.items() for cid in b["case_ids"]}:
        raise ValueError("Dispatch membership mismatch")
    for step in design.CHECKPOINTS:
        q = [r for r in answers if r["step"] == step and r["phase"] == "qualification"]
        if not qualification(q, [c for c in cases if c["phase"] == "qualification"])["passed"]:
            raise ValueError("Formal data follows failed qualification")
    q_last = max(r["batch_id"] for r in answers if r["phase"] == "qualification")
    f_first = min(r["batch_id"] for r in answers if r["phase"] == "formal")
    if q_last >= f_first:
        raise ValueError("Formal evaluation before both qualification gates")
    return answers


def analyze(run_dir):
    scope, _, cases = verify_scope()
    answers = validate_records(Path(run_dir), scope, cases)
    result = summarize(answers, cases, REAL)
    result["scope_sha256"] = file_hash(SCOPE)
    atomic_json(Path(run_dir) / "analysis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "validate", "run", "analyze"))
    parser.add_argument("--approval")
    parser.add_argument("--run-dir", default=str(RUN))
    args = parser.parse_args()
    if args.mode == "prepare":
        value = prepare()
    elif args.mode == "validate":
        scope, _, _ = verify_scope()
        value = dict(status="FROZEN_SCOPE_VALID_NO_MODEL_CALLS", sha256=file_hash(SCOPE),
                     max_sample_forwards=scope["max_sample_forwards"])
    elif args.mode == "run":
        if not args.approval:
            parser.error("--approval required")
        run(args.approval)
        value = dict(status="COMPLETED", run_dir=str(RUN))
    else:
        value = analyze(Path(args.run_dir))
    print(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
