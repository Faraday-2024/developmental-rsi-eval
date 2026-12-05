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

## Per-experiment literature review required by the researcher (2026-12-05)

The researcher explicitly requires a separate related-work search for EVERY experiment.
Before submitting each new or materially revised experiment for approval:

- Search current primary papers and official implementations for that experiment's exact question.
- Record queries/date, closest prior experiments, positive and negative evidence, and differences in training, feedback, memory, information access and compute.
- State the proposed additional question without claiming novelty from a targeted search alone.
- Record official assets, pinned revisions, access/read depth, license uncertainties and reuse limits; never label a README inspection as reproduction.
- Integrate relevant controls, independent scoring, leakage prevention and cumulative compute into the concrete design and self-review.
- Preserve frozen runs and protocols; new literature does not authorize new execution or retrospective tuning on held-out results.

Initial per-experiment review: docs/related_work/experiment_literature_review_2026-12-05.md.
This targeted search is not a complete systematic review. Candidate plans remain REVISE and independent EXP-001 validation remains PENDING.

## Git identity required by the researcher (2026-12-05)

Latest authorization/status: researcher approved the bounded CPU self-audit and explicitly deferred independent confirmation. EXP001-CPU-AUDIT-v1 completed with 567 rule-assisted self-audit cases and a conditional partial-label-change sensitivity analysis; independent/scientific validation remains PENDING. No new model experiment is authorized. Preserve original v4 and frozen audit sources; see reports/EXP001-CPU-AUDIT-v1.md.

- Future commit author and committer: Faraday-2024 <243667644+Faraday-2024@users.noreply.github.com>.
- Configure this identity locally in this repository and its SSH checkout. Do not override it with Codex identity or add a Codex co-author trailer.
- The researcher explicitly chose to preserve historical commits. Do not rewrite history or force-push for the identity change.
- Commit attribution does not change factual reviewer/provenance records in the scientific evidence.
