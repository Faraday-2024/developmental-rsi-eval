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

Current disposition: v4 pre-experiment self-review PASS; researcher approval PENDING.
See docs/reviews/EXP-001-v4-review.json and docs/reviews/EXP-001-v4-remediation-review.md.
Legacy v3 is superseded. A PASS review alone never authorizes real-model execution.
This policy records the researcher's 2026-12-05 instruction; later explicit user instructions take precedence.
