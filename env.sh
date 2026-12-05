#!/usr/bin/env bash
export DEV_EVAL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="$DEV_EVAL_ROOT/cache/huggingface"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export PIP_CACHE_DIR="$DEV_EVAL_ROOT/cache/pip"
source "$DEV_EVAL_ROOT/.venv/bin/activate"
