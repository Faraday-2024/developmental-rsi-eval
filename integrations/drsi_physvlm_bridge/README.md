# Developmental RSI → PhysVLM bridge, repaired v1

This package contains the four-condition probe, the three training arms, and guarded calls to the unchanged PhysEvolve evaluators. It imports the pinned upstream loaders, media builders and answer parsers. Original experiment files are separate and remain untouched.

**Release scope:** CPU/media-interface and Linux process-control checks are recorded in `VALIDATION.json`. Production VLM inference, CUDA backward, memory usage, and export/reload require a small real-video smoke on the target environment. CPU validation does not certify a long GPU job or a scientific hypothesis.

## Prepare the existing VLM environment

Use Linux, Bash 4+, `setsid`, and a Python environment already supporting the chosen local VLM, PyTorch/CUDA, Transformers and PEFT. Qwen3-VL is the intended first target. Compatibility with other model families is not certified. Training runs on **one GPU**, while probes use one complete model replica per selected GPU; GPU memory is not pooled.

Keep PhysEvolve in its own clean checkout:

```bash
git clone https://github.com/yelonhu/PhysEvolve.git /work/PhysEvolve
git -C /work/PhysEvolve checkout --detach 2e176e20a2deaa5ac8deea8d679706f1649b53e4
```

The package requires the exact clean upstream revision and local weights. No model or dataset is downloaded by the launcher. `requirements-cpu.txt` lists the media/protocol-test dependencies; it does not install or replace PyTorch/CUDA/Transformers. Record the working versions in the smoke results before a full job.

From the directory containing `drsi_physvlm_bridge/`:

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PHYSEVOLVE_DIR=/work/PhysEvolve
python -m unittest discover -s drsi_physvlm_bridge/tests -v
```

Missing integration dependencies are shown as **SKIP**, not success. A handoff validation must have zero skipped integration checks.

## Inspect the commands, then check inputs without GPU

```bash
export MODEL_PATH=/models/Qwen3-VL-8B-Instruct
export CAUSALPHYS_DIR=/data/causalphys
export CONTPHY_DIR=/data/contphy
export PHYSBENCH_DIR=/data/physbench
export OUT_ROOT=/outputs/drsi_smoke_001
export GPUS=0
export MODE=smoke
export N_SAMPLES=2

DRY_RUN=1 bash drsi_physvlm_bridge/run_enterprise_suite.sh
PREFLIGHT_ONLY=1 bash drsi_physvlm_bridge/run_enterprise_suite.sh
```

Preflight checks all selected item paths/annotation identities and decodes an example through the actual upstream builders before any model is opened. The first preflight hashes local model files and caches the identity outside the model directory; this can take disk I/O time. Cache reuse checks path, size and nanosecond mtime. Media identity records paths/sizes/mtimes and annotation values, not a cryptographic digest of every video; keep the benchmark data immutable.

Remove `PREFLIGHT_ONLY=1` to run the bounded smoke. The default `MODE=smoke` limits evaluation to two items and training to two groups per arm. `N_SAMPLES` reaches both probes and post-training official evaluations. Use **a fresh `OUT_ROOT`** when changing sample count, configuration, code or model. Set `MODE=full` deliberately for a full selection; an explicit `N_SAMPLES` still limits all evaluations.

Dataset layout and official evaluation contracts: [pinned upstream guide](https://github.com/yelonhu/PhysEvolve/blob/2e176e20a2deaa5ac8deea8d679706f1649b53e4/docs/evaluation.md). Probe Turn1 uses the package's intervention prompts; its results are not the official zero-shot leaderboard protocol.

## Optional training

Set `TRAIN_JSONL` and `EVAL_EXCLUDE_IDS` **before** preflight. An ID manifest is required even for a tiny training smoke:

```json
{"benchmark":"causalphys","sample_id":"train_001","video_id":"train_scene_001","video_path":"clips/scene001.mp4","question":"Question and A-D options","gold_answer":"B","answer_type":"single_choice"}
```

`video_path` and entries in `media_files` are relative to the training JSONL directory, or absolute. PhysBench questions with inline `<video>/<image>` tags must provide ordered `media_files`, including option images. Image-only rows also use `media_files`. Set `video_id` or `scene_id` to the canonical scene/group identifier, including for images. The code never silently trains an image/video question without its visuals. `--text-only-smoke` is a separately labelled debugging mode, not video validation.

The exclusion manifest is a JSON array or JSONL of **all held-out** sample/scene identifiers, using the same namespace as training:

```json
{"benchmark":"causalphys","sample_id":"heldout_001","video_id":"heldout_scene_001"}
```

Include every benchmark represented in training, and the complete held-out selection, not a handful of example IDs. The guard checks the supplied namespaced sample and scene IDs; it cannot verify a falsely labelled/incomplete manifest or detect renamed copies by content. Build the manifest from the official annotations and preserve its source/version.

```bash
export TRAIN_JSONL=/data/train_physics.jsonl
export EVAL_EXCLUDE_IDS=/data/all_heldout_ids.jsonl
export GRPO_MAX_STEPS=2
export OUT_ROOT=/outputs/drsi_training_smoke_001
DRY_RUN=1 bash drsi_physvlm_bridge/run_enterprise_suite.sh
PREFLIGHT_ONLY=1 bash drsi_physvlm_bridge/run_enterprise_suite.sh
# After input checks, run the same command without these two mode overrides.
```

The three arms are `draft_only`, `anchored_repair`, `deanchored_dev`. They have different draft/repair mixtures and possibly different budgets; they are not automatically a single-factor scientific ablation. Rewards use exactly the benchmark-specific upstream parsers. Candidate logs retain raw text and completion token IDs. The code does not insert the gold_answer field into model-visible prompts.

## Interruptions and result protection

- Probe resume requires an identical fingerprint of code, upstream revision, weights, item annotations, media metadata and generation settings. Changed configurations and unbound old journals are rejected. Interrupted JSONL tails are preserved separately before recovery. Merges require every expected shard, completion marker and journal hash; foreign/duplicate shards are rejected.
- Training does **not** implement optimizer/RNG checkpoint resume. Any started/nonfresh training directory is rejected without deleting logs or weights. Preserve an interrupted run and use a new output root for an explicit restart. Do not rerun it assuming it will continue at the old step.
- A failing or interrupted launcher terminates only its own worker process groups and reaps them. It does not kill unrelated experiments.
- Official evaluation uses a weight/config/data identity manifest before upstream resume. Replacing a checkpoint at the same path cannot silently reuse old predictions.

Useful selectors: `RUN_PROBES=0`, `RUN_TRAINING=0`, `RUN_OFFICIAL_EVAL=0`. When training is enabled, all exclusion/limit arguments are forwarded. `GPUS=0,1,2,3` shards probes; training and each post-training evaluation use only the first GPU.

For the target-machine smoke, verify one actual video through generation/parsing and one training update, export, reload and official evaluation. Save peak memory, versions, model revision and output artifacts. Only then size a long job.
