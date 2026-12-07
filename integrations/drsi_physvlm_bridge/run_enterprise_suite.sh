#!/usr/bin/env bash
set -euo pipefail

# Linux entry point. Each GPU worker gets its own process group; cleanup only
# targets groups started here. Training uses one GPU and refuses a used directory.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$(dirname "${SCRIPT_DIR}"):${PYTHONPATH:-}"
PHYSEVOLVE_DIR="${PHYSEVOLVE_DIR:?Set PHYSEVOLVE_DIR}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to a local checkpoint}"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUT_ROOT="${OUT_ROOT:-$(dirname "${SCRIPT_DIR}")/outputs/track_b}"
GPUS="${GPUS:-0}"
SEED="${SEED:-42}"
MODE="${MODE:-smoke}"
RUN_PROBES="${RUN_PROBES:-1}"
RUN_TRAINING="${RUN_TRAINING:-$([[ -n "${TRAIN_JSONL:-}" ]] && echo 1 || echo 0)}"
RUN_OFFICIAL_EVAL="${RUN_OFFICIAL_EVAL:-1}"
DRY_RUN="${DRY_RUN:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
[[ "${MODE}" == smoke || "${MODE}" == full ]] || { echo 'MODE must be smoke or full' >&2; exit 2; }
if [[ "${MODE}" == smoke ]]; then
    N_SAMPLES="${N_SAMPLES:-2}"
    GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-2}"
else
    N_SAMPLES="${N_SAMPLES:-}"
    GRPO_MAX_STEPS="${GRPO_MAX_STEPS:-0}"
fi
[[ -z "${N_SAMPLES}" || "${N_SAMPLES}" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid N_SAMPLES' >&2; exit 2; }
[[ "${GRPO_MAX_STEPS}" =~ ^[0-9]+$ ]] || { echo 'Invalid GRPO_MAX_STEPS' >&2; exit 2; }
if [[ "${MODE}" == smoke && "${GRPO_MAX_STEPS}" == 0 ]]; then
    echo 'Smoke mode requires a finite positive GRPO_MAX_STEPS' >&2; exit 2
fi
IFS=',' read -r -a GPU_ARR <<< "${GPUS}"
[[ ${#GPU_ARR[@]} -gt 0 ]] || { echo 'No GPU IDs' >&2; exit 2; }
declare -A seen_gpu=()
for gpu in "${GPU_ARR[@]}"; do
    [[ "${gpu}" =~ ^[0-9]+$ && -z "${seen_gpu[$gpu]:-}" ]] || { echo "Invalid/duplicate GPU: ${gpu}" >&2; exit 2; }
    seen_gpu[$gpu]=1
done
NUM_SHARDS=${#GPU_ARR[@]}
command -v setsid >/dev/null || { echo 'Linux setsid is required' >&2; exit 2; }
if [[ "${RUN_TRAINING}" == 1 ]]; then
    [[ -f "${TRAIN_JSONL:-}" && -f "${EVAL_EXCLUDE_IDS:-}" ]] || {
        echo 'Training requires existing TRAIN_JSONL and EVAL_EXCLUDE_IDS files' >&2; exit 2;
    }
fi
mkdir -p "${OUT_ROOT}"
active=()
cleanup() {
    local status=$?
    trap - EXIT
    for pid in "${active[@]}"; do kill -TERM -- "-${pid}" 2>/dev/null || true; done
    # A terminated worker must not leave GPU children behind indefinitely.
    if [[ ${#active[@]} -gt 0 ]]; then sleep 0.3; fi
    for pid in "${active[@]}"; do kill -KILL -- "-${pid}" 2>/dev/null || true; wait "${pid}" 2>/dev/null || true; done
    exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
print_cmd() { printf '[COMMAND]'; printf ' %q' "$@"; printf '\n'; }
cpu() {
    print_cmd "$@"
    if [[ "${DRY_RUN}" != 1 ]]; then CUDA_VISIBLE_DEVICES='' "$@"; fi
}
spawn() {
    local gpu="$1" log="$2"; shift 2
    print_cmd env "CUDA_VISIBLE_DEVICES=${gpu}" "$@"
    if [[ "${DRY_RUN}" != 1 ]]; then
        setsid env CUDA_VISIBLE_DEVICES="${gpu}" "$@" >>"${log}" 2>&1 &
        active+=("$!")
    fi
}
wait_workers() {
    local remaining=() status=0
    while [[ ${#active[@]} -gt 0 ]]; do
        remaining=()
        for pid in "${active[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                remaining+=("${pid}")
            else
                if wait "${pid}"; then :; else status=$?; echo "Worker ${pid} failed: ${status}" >&2; return "${status}"; fi
            fi
        done
        active=("${remaining[@]}")
        if [[ ${#active[@]} -gt 0 ]]; then sleep 0.2; fi
    done
}
sample_args=()
if [[ -n "${N_SAMPLES}" ]]; then sample_args=(--n-samples "${N_SAMPLES}"); fi
benchmarks=() datasets=()
for bench in causalphys contphy physbench; do
    case "${bench}" in
        causalphys) ds="${CAUSALPHYS_DIR:-}";;
        contphy) ds="${CONTPHY_DIR:-}";;
        physbench) ds="${PHYSBENCH_DIR:-}";;
    esac
    if [[ -n "${ds}" ]]; then benchmarks+=("${bench}"); datasets+=("${ds}"); fi
done
[[ ${#benchmarks[@]} -gt 0 || "${RUN_TRAINING}" == 1 ]] || { echo 'No requested stages' >&2; exit 2; }
echo "[PLAN] mode=${MODE} probe_shards=${NUM_SHARDS} samples=${N_SAMPLES:-ALL} training_max_steps=${GRPO_MAX_STEPS}; training uses GPU ${GPU_ARR[0]} only"

# Validate ALL requested stages before the first GPU worker is launched.
if [[ "${RUN_PROBES}" == 1 ]]; then
    for i in "${!benchmarks[@]}"; do
        bench="${benchmarks[$i]}"; mkdir -p "${OUT_ROOT}/probe_${bench}"
        extra=()
        if [[ "${bench}" == physbench ]]; then extra=(--split "${PHYSBENCH_SPLIT:-test}" --answers-dir "${PHYSEVOLVE_DIR}/evaluation/physbench/third_party/physbench_answers"); fi
        cpu "${PYTHON_BIN}" -B -m drsi_physvlm_bridge.vlm_anchoring_probe --benchmark "${bench}" \
            --physevolve-checkout "${PHYSEVOLVE_DIR}" --dataset-dir "${datasets[$i]}" --model-path "${MODEL_PATH}" \
            --out-dir "${OUT_ROOT}/probe_${bench}" --seed "${SEED}" --num-shards "${NUM_SHARDS}" \
            "${sample_args[@]}" "${extra[@]}" --preflight-only
    done
fi
if [[ "${RUN_TRAINING}" == 1 ]]; then
    for arm in draft_only anchored_repair deanchored_dev; do
        mkdir -p "${OUT_ROOT}/grpo_${arm}"
        cpu "${PYTHON_BIN}" -B -m drsi_physvlm_bridge.vlm_deanchored_kl_grpo --physevolve-checkout "${PHYSEVOLVE_DIR}" \
            --model-path "${MODEL_PATH}" --train-jsonl "${TRAIN_JSONL}" --eval-exclude-ids "${EVAL_EXCLUDE_IDS}" \
            --arm "${arm}" --out-dir "${OUT_ROOT}/grpo_${arm}" --export-merged --gradient-checkpointing \
            --epochs "${GRPO_EPOCHS:-1}" --group-size "${GRPO_GROUP_SIZE:-4}" --max-steps "${GRPO_MAX_STEPS}" \
            --lr "${GRPO_LR:-2e-5}" --beta-kl "${GRPO_BETA_KL:-0.04}" --seed "${SEED}" --preflight-only
    done
fi
if [[ "${RUN_TRAINING}" == 1 && "${RUN_OFFICIAL_EVAL}" == 1 ]]; then
    for i in "${!benchmarks[@]}"; do
        bench="${benchmarks[$i]}"
        cpu "${PYTHON_BIN}" -B -m drsi_physvlm_bridge.official_eval --benchmark "${bench}" \
            --physevolve-checkout "${PHYSEVOLVE_DIR}" --dataset-dir "${datasets[$i]}" --model-path "${MODEL_PATH}" \
            --out-dir "${OUT_ROOT}/official_input_preflight_${bench}" --seed "${SEED}" \
            --split "${PHYSBENCH_SPLIT:-test}" "${sample_args[@]}" --preflight-only
    done
fi
if [[ "${PREFLIGHT_ONLY}" == 1 ]]; then echo '[DONE] CPU preflight only; GPU runtime remains unvalidated'; exit 0; fi
if [[ "${RUN_PROBES}" == 1 ]]; then
    for i in "${!benchmarks[@]}"; do
        bench="${benchmarks[$i]}"; out="${OUT_ROOT}/probe_${bench}"; extra=()
        if [[ "${bench}" == physbench ]]; then extra=(--split "${PHYSBENCH_SPLIT:-test}" --answers-dir "${PHYSEVOLVE_DIR}/evaluation/physbench/third_party/physbench_answers"); fi
        for idx in "${!GPU_ARR[@]}"; do
            spawn "${GPU_ARR[$idx]}" "${out}/shard_${idx}.log" "${PYTHON_BIN}" -u -m drsi_physvlm_bridge.vlm_anchoring_probe \
                --benchmark "${bench}" --physevolve-checkout "${PHYSEVOLVE_DIR}" --dataset-dir "${datasets[$i]}" \
                --model-path "${MODEL_PATH}" --out-dir "${out}" --seed "${SEED}" \
                --shard-index "${idx}" --num-shards "${NUM_SHARDS}" "${sample_args[@]}" "${extra[@]}"
        done
        wait_workers
        cpu "${PYTHON_BIN}" -B -m drsi_physvlm_bridge.vlm_anchoring_probe --benchmark "${bench}" \
            --physevolve-checkout "${PHYSEVOLVE_DIR}" --dataset-dir "${datasets[$i]}" --model-path "${MODEL_PATH}" \
            --out-dir "${out}" --merge-shards
    done
fi
if [[ "${RUN_TRAINING}" == 1 ]]; then
    for arm in draft_only anchored_repair deanchored_dev; do
        arm_dir="${OUT_ROOT}/grpo_${arm}"
        spawn "${GPU_ARR[0]}" "${arm_dir}/train.log" "${PYTHON_BIN}" -u -m drsi_physvlm_bridge.vlm_deanchored_kl_grpo \
            --physevolve-checkout "${PHYSEVOLVE_DIR}" --model-path "${MODEL_PATH}" --train-jsonl "${TRAIN_JSONL}" \
            --eval-exclude-ids "${EVAL_EXCLUDE_IDS}" --arm "${arm}" --out-dir "${arm_dir}" \
            --export-merged --gradient-checkpointing --epochs "${GRPO_EPOCHS:-1}" --group-size "${GRPO_GROUP_SIZE:-4}" \
            --max-steps "${GRPO_MAX_STEPS}" --lr "${GRPO_LR:-2e-5}" --beta-kl "${GRPO_BETA_KL:-0.04}" --seed "${SEED}"
        wait_workers
        if [[ "${RUN_OFFICIAL_EVAL}" == 1 ]]; then
            for i in "${!benchmarks[@]}"; do
                bench="${benchmarks[$i]}"
                spawn "${GPU_ARR[0]}" "${arm_dir}/eval_${bench}.log" "${PYTHON_BIN}" -B -m drsi_physvlm_bridge.official_eval \
                    --benchmark "${bench}" --physevolve-checkout "${PHYSEVOLVE_DIR}" --dataset-dir "${datasets[$i]}" \
                    --model-path "${arm_dir}/merged_hf_model" --out-dir "${arm_dir}/official_${bench}" \
                    --seed "${SEED}" --split "${PHYSBENCH_SPLIT:-test}" "${sample_args[@]}"
                wait_workers
            done
        fi
    done
fi
echo "[DONE] Requested stages completed under ${OUT_ROOT}"
