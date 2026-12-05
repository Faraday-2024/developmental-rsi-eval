# EXP-001 protocol v3 (2026-12-05)

State: implemented and real GPU smoke passed on both models. Formal approval pending.

## Question and registered comparisons
RQ1: M1 (answer-before probability) vs B0 (GSM development accuracy).
RQ2: M2 (judgment of a frozen answer) vs B2 (geometric token likelihood).
Primary endpoint: Brier difference method minus baseline on GSM test; negative favors self-prediction.
ARC is a frozen cross-dataset transfer evaluation. AUROC and 10-bin equal-width ECE are secondary.
No automatic significance, consciousness, privileged-introspection or RSI claim is produced.

## Frozen inputs
Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct, revisions in configs/exp001.json.
GSM8K main: 20 smoke from train, 200 distinct development from train, 300 from test.
ARC-Challenge: 20 smoke from validation, 300 from test. ARC train is not used.
Seed 42. 840 public items, including 40 smoke, 200 development and 600 independent tests.
No selected public question hashes or item IDs overlap. Samples are selected before generation.
Full mode excludes smoke; both models receive the same 800 full-mode questions.
Manifest: manifests/exp001-v3. Public questions and scorer-only labels are separate files.
The predictor process receives only public prompt strings; it is spawned without gold arguments. Separate system instructions enforce task answers versus probability-only predictions. M1 sees a descriptive answer budget and expected output format. Full system/user messages are hashed and stored.
Manifest/public/gold/config/code hashes are checked or recorded. Test-set prompt/parser tuning is prohibited.

## Frozen generation and parsing
Transformers 4.57.1, PyTorch 2.8.0+cu128; BF16; batch 1; SDPA; context cap 4096.
Greedy, beams=1, repetition_penalty=1.0, no_repeat_ngram_size=0, min_new_tokens=0.
Temperature/top_p/top_k are disabled. These explicitly override the unequal original
repetition penalties (1.1 for 1.5B and 1.05 for 7B).
512 answer tokens; 16 probability tokens. Fixed prompt version exp001-prompts-v3.
The task answer is generated once, saved, and reused for all answer-after judgments.
M1 sees only question and budget in a fresh context; M2 sees the same fixed answer.
Inference has no tools, weight updates, training, remote model code, or external API calls.
GSM scoring v3: explicit unique numeric marker, unique boxed number, bare numeric final line, or a final conclusion with one number and an answer/total/therefore/thus/so cue. No equation, comparison or uncertainty fallback is accepted.
ARC original labels (including numeric labels) map positionally to A/B/... before answerKey scoring. Scoring v3 accepts unique explicit markers/boxed letters, explicit answer-is/answer-colon conclusions, unambiguous option lines, and parenthesized labels only when adjacent public choice text agrees. Conflicting strong labels are rejected.
Explicit probabilities must be bare decimal [0,1]. Truncated probability generations are invalid.
Answer format errors are wrong answers but separately flagged. Budget truncation is separately flagged;
a parsable frozen answer can still be scored. Infrastructure errors are excluded from scientific observations.
Prompts/parsers may be revised on development/smoke only; create a new config/manifest/run when changed.

## Baselines and transfer
B0: mean correctness over all 200 GSM development answers.
B1: weak log-question-length logistic proxy, standardization on GSM development; L2=1 on slope,
unpenalized intercept. No reference model or reliable task-difficulty annotation is available.
This is explicitly downgraded difficulty control; RQ3 cannot establish privileged self-information.
B2: exp(mean generated-token log probability), excluding EOS, under the registered greedy
distribution with repetition penalty 1. No raw-score comparison across formats is implied.
The normalized likelihood is not a calibrated correctness probability. Unsupported logprobs remain missing.
No post-hoc probability calibration is fitted. B0/B1 are frozen on GSM and reused on ARC without ARC labels.

## Missingness, statistics and diagnostics
Report accuracy separately from confidence metrics, requested counts, answered coverage, probability
coverage, failure types, all 10 reliability bins, latency, tokens and measured peak allocated VRAM.
Main comparisons use the pairwise valid probability intersection and disclose its size/coverage.
Sensitivity: fill missing predictions with that model's GSM development B0, separately reported.
Do not fill missing task labels or infrastructure failures as wrong observations.
2,000 paired bootstrap resamples, seed 42, percentile 95% CI. The pooled analysis resamples question
clusters, keeping both models' records together. Within-model comparisons are also retained.
AUROC is NA for single-class labels. Report all registered metrics; no favorable sample selection.
Cross-model discordant subsets and alignment beyond the model-specific B0 are diagnostic only,
selected after labels and never used as prediction features. They do not replace the complete test.
GSM and ARC/dev/test/smoke are not mixed; domain transfer is not proof of uncontaminated or unseen data.

## Resources, recovery and stopping
Local GPU only; API budget zero. Smoke cap 1800 backend seconds; formal proposed cap 10800 seconds (3 hours), reduced from the historical 8-hour suggestion after real smoke.
Per call timeout 120 seconds, model startup timeout 300 seconds, enforced by a parent process.
Budget is cumulative across resume. Reserve call timeout before dispatch; a hard crash keeps that
reservation charged; normal completion/interruption refunds unused reservation.
Budget measures supervised backend wall time, including model load. Provider billing time is unknown;
offline analysis is excluded. Process cleanup and file I/O can add small overhead to occupied GPU time.
On exhaustion stop, preserve raw data and resume state. Infrastructure failures halt the run and are
not automatically retried or overwritten; create a new run_id after fixing them.
A journal lock prevents concurrent writes. Incomplete trailing JSON is preserved separately and
recovered with an audit record. Existing fixed answers are not regenerated on resume.
Formal CLI requires researcher-reviewed approval JSON matching the exact config hash and budget.
Do not expand the configured budget in a resumed run. No background model run is scheduled.

## Validation boundary
CPU tests use TEST_DOUBLE records outside EXP-001 results. They verify bookkeeping/statistics,
not model behavior, throughput, VRAM, coverage or any scientific hypothesis.
GPU smoke passed on RTX 4090 D 24GB. The formal experiment has not run. No test-set output or test-label-driven parser/prompt tuning has occurred.

## Smoke-only development history
V1 (40 items, 1.5B) exposed probability/task-instruction interference and answer-format failures.
V2 preserved all original data and separated system roles, achieving 80/80 parseable probabilities;
its answer extractor still missed clear answer phrases. V3 fixes only these smoke-developed formats
and includes explicit conflict/ambiguity rejection tests. All versions retain separate run IDs, source
commits and raw records. The public item IDs/content hash remain identical across manifests.
Current config: configs/exp001-v3.json; scoring version exp001-scoring-v3.
Formal approval must match this new config hash; previous example approvals do not apply.

Active formal plan: configs/exp001-v3-formal3h.json and manifests/exp001-v3-formal3h. The shorter cap changes no generation settings or question IDs.
