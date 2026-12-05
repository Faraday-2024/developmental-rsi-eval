# User-required experiment workflow

Read docs/experiment_review_policy.md before any experiment work.

The researcher requires a review before EVERY new real-model experiment:
first self-review the concrete design and implementation, resolve critical findings,
then submit the exact reviewed scope and cumulative budget for researcher approval.

- Save findings, evidence and PASS/REVISE/STOP status in docs/reviews/.
- Never run a real-model experiment with unresolved critical findings.
- Approval must bind code, config, data/label manifest hashes, review and budget.
- Material changes require a new review and researcher decision.
- Routine commands/resume inside an already approved exact scope/budget do not require repeated approval.
- Read-only review, CPU tests/test doubles and offline summaries are allowed for review/remediation;
  label synthetic records clearly and never call them real model results.
- Preserve previous runs and keep test outputs out of prompt/parser/calibration tuning.
- No model training, weight modification, autonomous resource expansion or external deployment is in EXP-001 scope.

Current disposition: researcher authorized unchanged v4 full-v4 in the current chat on 2026-12-05. Execution COMPLETED: 4800 calls, 5680.31 wall seconds. Engineering integrity PASS; label validity REVISE due to extraction misses. No further real-model experiment or revised scientific scoring is approved. See reports/EXP-001.md and docs/reviews/EXP-001-v4-postrun-review.md.
See docs/reviews/EXP-001-v4-review.json and docs/reviews/EXP-001-v4-remediation-review.md.
Legacy v3 is superseded. A PASS review alone never authorizes real-model execution.
This policy records the researcher's 2026-12-05 instruction; later explicit user instructions take precedence.

## Git identity required by the researcher (2026-12-05)

- Future commit author and committer: Faraday-2024 <243667644+Faraday-2024@users.noreply.github.com>.
- Configure this identity locally in this repository and its SSH checkout. Do not override it with Codex identity or add a Codex co-author trailer.
- The researcher explicitly chose to preserve historical commits. Do not rewrite history or force-push for the identity change.
- Commit attribution does not change factual reviewer/provenance records in the scientific evidence.
