# FORMAL EXECUTION ON HOLD: v3 preflight review requires fixes

Read docs/reviews/EXP-001-v3-preflight-review.md and docs/experiment_review_policy.md.
The prior smoke-ready status is superseded for formal execution; research approval has not been granted.

# Developmental RSI / EXP-001

The evaluation implementation, downloaded assets and CPU checks are ready.
Real GPU smoke has passed on both models; the formal experiment has not run. This is fixed-model inference evaluation.

Project: /root/rivermind-data/developmental-rsi-eval

## Activate / install

```bash
cd /root/rivermind-data/developmental-rsi-eval
source env.sh
python -m pip install -e . --no-deps
python -m pip check
python -m pytest -q
python scripts/check_preparation.py
```

Current venv inherits server PyTorch 2.8.0+cu128. Added dependencies are already installed.
The exact eval environment is in manifests/requirements-eval.lock.txt.
Do not replace the server driver or torch before checking the allocated GPU/driver.
Inference uses only local snapshots with trust_remote_code=False and no external APIs.

## Frozen dataset plan

The existing manifests/exp001-v3 contains 40 smoke / 200 development / 600 test questions.
To generate a first plan on a new installation (the command refuses to overwrite existing plans):

```bash
python -m dev_eval.data --config configs/exp001-v3.json --out manifests/exp001-v3
```

public_items.jsonl has no labels. Scorer-only reference labels are in private/gold.json.
Do not edit or resample the frozen plan after seeing test outputs.

## GPU smoke (run after GPU allocation)

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -m dev_eval.run --config configs/exp001-v3.json --plan manifests/exp001-v3 --mode smoke --model Qwen/Qwen2.5-1.5B-Instruct --run-id smoke-1p5b-v3
python -m dev_eval.report --run-dir results/EXP-001/smoke-1p5b-v3
```

Then smoke 7B with a different run_id:

```bash
python -m dev_eval.run --config configs/exp001-v3.json --plan manifests/exp001-v3 --mode smoke --model Qwen/Qwen2.5-7B-Instruct --run-id smoke-7b-v3
python -m dev_eval.report --run-dir results/EXP-001/smoke-7b-v3
```

A single 4090 24GB is sufficient for the registered sequential BF16 setup, subject to real smoke.
The CLI fails before loading any model when no CUDA GPU is available. Current failure is recorded
in logs/smoke_preflight.log, not as a model experiment.

## Formal experiment

Review docs/protocol_exp001_v3.md after smoke, including measured runtime, probability-format coverage,
memory and config hash. configs/approval-v3-formal3h.example.json is deliberately unapproved.
Only the researcher should approve the concrete protocol/budget and save configs/approval-v3-formal3h.json.

```bash
python -m dev_eval.run --config configs/exp001-v3-formal3h.json --plan manifests/exp001-v3-formal3h --mode full --approval-file configs/approval-v3-formal3h.json --run-id full-v3
python -m dev_eval.report --run-dir results/EXP-001/full-v3
```

Full mode evaluates both models sequentially on 800 items each, at most 4800 generation calls.
B0/B1 use only GSM development labels and remain frozen on ARC.
Backend budget: 3 cumulative hours, 120 seconds per call, 300 seconds model startup.
Billing GPU hours are unavailable; the report distinguishes supervised backend time from billing.

## Resume and offline report

Repeat the exact run command/config/plan/run_id to resume. Cached answers are immutable and
completed calls are deduplicated; the cumulative budget does not reset.
If a hard-killed process left a stale lock, --recover-lock only removes it when its PID is not alive.
Keep infrastructure-failed runs; fix the cause and start a new run_id, never overwrite test runs.
Changing code/config/manifest requires a new run; recorded hashes prevent accidental mixed resumes.

```bash
python -m dev_eval.report --run-dir results/EXP-001/full-v3
python -m dev_eval.report --run-dir results/EXP-001/full-v3 --no-plots
```

Outputs: raw.jsonl, run.json, budget.json, baselines.json, summary.json/CSV, reliability PNGs,
failure_cases.jsonl and an eight-part report.md. Missing probabilities and infrastructure
errors are explicit. Matplotlib uses a headless backend.

## Preparation / evidence

Both pinned Qwen BF16 models, GSM8K main and ARC-Challenge are cached and file-hash verified.
scripts/prepare_assets.py resumes missing snapshots. manifests/preparation.json records paths/hashes.
The slow final two 7B shards were recovered from a hash-identical pinned ModelScope mirror;
see manifests/download_recovery.json.
Read-only reference repository: references/self-modeling-eval, commit in docs/source_audit.md.
It is not installed or executed; this adapter is not a strict paper replication.
Source brief: docs/engineering_brief.md. Current honest experiment status: reports/EXP-001.md.
CPU integration examples live only under results/TEST-DOUBLE and are visibly labelled.
No training, VLM, simulator, self-modification, autonomous agents or remote deployment is implemented.
Preserve the instance data volume when allocating the GPU.

Real smoke: 80 v3 item-model pairs / 240 calls; parse coverage 100%; 60 tests passed. See reports/EXP-001.md and manifests/code_release_v3.json.
