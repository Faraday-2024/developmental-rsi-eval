# EXP-001 v4 post-run review

Engineering: PASS / COMPLETED. Label validity: REVISE. Scientific validation: PENDING.

4800 unique records, 1600 fixed answers, 4800 completed dispatches, no infrastructure errors or interruptions. 5680.3076 seconds cumulative execution, within 10800 seconds. All-model development precedes first test (1200 calls); baseline integrity preserved. Summary exactly reproduces from raw records. No prompts, parser, calibration, samples or runtime changed during execution.

Frozen mechanical GSM primary differences (method minus B0, negative favors the method): M1 +0.079460, familywise 97.5% CI [0.044736, 0.110531]; M2 +0.012584, CI [-0.004933, 0.030112]. These are rubric-conditional, not yet semantic correctness findings.

Post-run review found explicit inline final answers rejected by the frozen grammar, e.g. 7B gsm8k:test:row-1002 ends with an explicit hash answer 8 but records answer_format. Percent and other formats also require adjudication. The 71 format errors (53 test) are not all confirmed scoring mistakes. No original labels or metrics were overwritten.

The preregistered blinded audit exports 120 random cases plus 47 extra flagged cases, total 167. Independent adjudication is pending; Codex source inspection is not independent human validation. Next work needs CPU only. Any revised scoring or scientific reanalysis must be separately reviewed and approved; this completed run cannot be reused as an untouched test for tuning.

Evidence: results/EXP-001/full-v4/{completion-integrity,phase-integrity-check,label-validity-review}.json. Actual grant and private scorer labels remain outside Git.
