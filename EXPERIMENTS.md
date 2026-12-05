# Experiment ledger

## EXP-001 (2026-12-05)
- Questions: RQ1-RQ4; fixed-model correctness prediction, not recursive self-improvement.
- Null: explicit self-prediction adds no reliable information beyond baselines/difficulty.
- Status: Implemented; CPU gates tested. Real GPU execution pending.
- Sources/revisions/licenses: docs/source_audit.md.
- Inputs/seed/config: configs/exp001.json, manifests/exp001-v1, seed 42.
- Proposed budget: smoke 1800 backend seconds; full 28800 backend seconds; API budget 0.
- Actual real model samples and GPU hours: 0; real performance metrics and CI: NA.
- Results: no real EXP-001 run exists. TEST_DOUBLE artifacts are isolated under results/TEST-DOUBLE.
- Validation: logs/pytest.log; report: reports/EXP-001.md; release: manifests/code_release.json.
- Next decision: allocate GPU, run smoke, review/freeze formal protocol and budget.

## Preparation deviations
Original 7B revision transcription error was rejected, corrected, and logged.
Slow final 7B shards were resumed from hash-identical pinned ModelScope files.
Real manifests were generated before any model output. No test-result-based sample selection.
