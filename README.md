# Developmental RSI / EXP-001 v4

CPU remediation and pre-experiment self-review are complete. Researcher approval is pending.
Do not launch real-model work without a PASS review and an exact researcher grant.

Root: /root/rivermind-data/developmental-rsi-eval
Current protocol: docs/protocol_exp001_v4.md
Current review: docs/reviews/EXP-001-v4-remediation-review.md

## Preparation and CPU verification

```bash
cd /root/rivermind-data/developmental-rsi-eval
source env.sh
python -m pytest -q
python scripts/replay_existing_smoke_v4.py
```

116 tests pass. The replay uses existing outputs only: 79/80 selected answers are unambiguous;
one truncated step heading is a format failure. Originals are immutable.
No new model calls were made during remediation.

Both pinned BF16 Qwen models and GSM8K/ARC data are already cached.
The v4 manifest contains the same 840 public items and reference hash as v3:
40 smoke, 200 development, 600 test. Formal mode excludes smoke.

## Formal review and approval

The review JSON binds code/config/data/label hashes, dependency versions, workspace root,
models, mode, study ID, budget, report and evidence hashes.
configs/approval-v4.example.json is deliberately unapproved. Only create the actual
configs/approval-v4.json after explicit researcher authorization. It is scoped to full-v4.
A changed code/config/data/dependency/root/mode/run ID cannot reuse the grant.

The following commands are for AFTER approval. Check-only performs no CUDA preflight or model work:

```bash
python -m dev_eval.run --config configs/exp001-v4.json --plan manifests/exp001-v4 --mode full --run-id full-v4 --review-file docs/reviews/EXP-001-v4-review.json --approval-file configs/approval-v4.json --check-only
python -m dev_eval.run --config configs/exp001-v4.json --plan manifests/exp001-v4 --mode full --run-id full-v4 --review-file docs/reviews/EXP-001-v4-review.json --approval-file configs/approval-v4.json
python -m dev_eval.report --run-dir results/EXP-001/full-v4
```

All real-model smoke runs now also require their own exact reviewed/approved scope.
The old v3 direct launch commands no longer authorize a new experiment.

## Stage order and analysis

Both models finish GSM development first. A 95% development probability-coverage gate applies.
B0/B1 and GSM-only B2 calibration freeze before any held-out test call.
Primary: pooled paired GSM-test M1-B0 and M2-B0; ordinary 95% plus familywise 97.5% intervals.
ARC, model breakdowns, B1 and M2-B2/B2_cal are exploratory.
No ARC refit. Missingness, format failures, truncation and infrastructure failures remain explicit.

Report outputs include raw JSONL, immutable baseline checkpoint, CSV/JSON, reliability plots,
a blinded stratified 10% label-quality sample plus all flagged cases, and report.md.
Manual quality review is separate from frozen primary scoring.

## Cumulative wall budget and resume

The independent Linux supervisor includes startup, inference and waiting while the run is active.
The shared study ledger is results/_study_budgets/EXP-001-v4-full/wall_budget.json.
Deadline exhaustion kills this experiment process group. Parent-death signals prevent orphaned workers.
Normal interruptions charge elapsed wall time and preserve cached fixed answers.
Per-attempt records are reserved before dispatch; interrupted/unknown attempts remain explicit.
The planned 4800 completed calls may have additional interrupted attempts; all remain inside the same cumulative cap.
Resume with the exact same command and grant; --recover-lock only clears a dead owner's stale lock.
A supervisor hard crash conservatively consumes the remaining lease; manual review is required.
Never zero the ledger or change run_id to create new budget.

The 3-hour execution cap is not a cap on the cloud provider's entire idle/rental bill.
Provider billing is unknown. No driver, model weight or external service is modified.

## History and artifacts

v1/v2/v3 raw smoke runs and the failed v3 review remain available.
Do not mix their correlated debugging attempts into formal statistics.
The v3 review probe must be reproduced with its historical source revision; v4 changes its APIs.
See EXPERIMENTS.md, reports/EXP-001.md, docs/source_audit.md and manifests/code_release_v4.json.
Code archives exclude weights/caches/private scoring data. Exact review evidence remains on this data volume.
Preserve the instance and data volume when allocating or changing GPU resources.
