"""Fixed scoring and bound journals for the existing Cycle2 experiment."""
from __future__ import annotations

import math
from pathlib import Path

from .cycle2_io import (append_journal, atomic_json, claim_manifest, digest,
                        file_lock, model_identity, read_journal, sha256_file)

SCORER_VERSION = 'cycle2-strict-int-finite-float-v1'
RUN_FINGERPRINT = None


def strict_equal(actual, expected, atol: float) -> bool:
    """Exact integral answers; finite approximate floats; recursive JSON containers."""
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, int):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, float):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return False
        try:
            return math.isfinite(actual) and math.isfinite(expected) and math.isclose(
                actual, expected, rel_tol=1e-9, abs_tol=max(float(atol), 1e-9))
        except OverflowError:
            return False
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            strict_equal(a, b, atol) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            strict_equal(actual[k], value, atol) for k, value in expected.items())
    return type(actual) is type(expected) and actual == expected


def bind_run(out_dir: Path, config: dict) -> str:
    global RUN_FINGERPRINT
    manifest = out_dir / 'run_manifest.json'
    if not manifest.exists() and any(p.name != '.cycle2.lock' for p in out_dir.iterdir()):
        raise ValueError('Legacy/nonempty output directory: use a new --out-dir; old results are preserved.')
    RUN_FINGERPRINT = claim_manifest(manifest, config)
    return RUN_FINGERPRINT


def append_bound(path: Path, row: dict) -> None:
    if RUN_FINGERPRINT is None:
        raise RuntimeError('Run must be bound before writing any result')
    if row.get('run_fingerprint', RUN_FINGERPRINT) != RUN_FINGERPRINT:
        raise ValueError('Foreign result fingerprint')
    append_journal(path, {**row, 'run_fingerprint': RUN_FINGERPRINT})


def load_bound(path: Path, key_fn) -> dict:
    if RUN_FINGERPRINT is None:
        raise RuntimeError('Run must be bound before reading results')
    result = {}
    for row in read_journal(path, repair_tail=True):
        if row.get('run_fingerprint') != RUN_FINGERPRINT:
            raise ValueError(f'Unbound/changed result in {path}')
        key = key_fn(row)
        if key in result:
            raise ValueError(f'Duplicate result in {path}: {key}')
        result[key] = row
    return result


def generate_or_replay(path: Path, done: dict, key: tuple, model, tokenizer,
                       messages: list, generate, *, max_new_tokens: int, seed: int) -> dict:
    """Persist the raw generation before grading; reuse it after a grading interruption."""
    request = {'key': list(key), 'messages': messages,
               'max_new_tokens': max_new_tokens, 'seed': seed}
    request_hash = digest(request)
    if key in done:
        old = done[key]
        if old.get('request_hash') != request_hash:
            raise ValueError('Generation request changed; use a new output directory')
        return old['response']
    response = generate(model, tokenizer, messages, max_new_tokens=max_new_tokens, seed=seed)
    required = {'text', 'completion_token_ids', 'prompt_token_ids', 'input_tokens', 'output_tokens'}
    if not required <= response.keys():
        raise ValueError('Generation is missing raw text or token IDs')
    if len(response['completion_token_ids']) != response['output_tokens']:
        raise ValueError('Completion token count mismatch')
    if len(response['prompt_token_ids']) != response['input_tokens']:
        raise ValueError('Prompt token count mismatch')
    row = {**request, 'request_hash': request_hash, 'response': response}
    append_bound(path, row)
    done[key] = row
    return response


def reject_partial_training(arm_dir: Path, *, expected: dict | None = None) -> dict | None:
    """Completed training can be reused; optimizer/RNG resume is not implemented."""
    import json
    config = arm_dir / 'lora_adapter/adapter_config.json'
    stats_path = arm_dir / 'lora_adapter/train_stats.json'
    weights = arm_dir / 'lora_adapter/adapter_model.safetensors'
    if config.exists() and stats_path.exists() and weights.exists():
        stats = json.loads(stats_path.read_text(encoding='utf-8'))
        if stats.get('run_fingerprint') != RUN_FINGERPRINT:
            raise ValueError('Completed training belongs to a different run')
        if expected and any(stats.get(key) != value for key,value in expected.items()):
            raise ValueError('Completed training arm/seed/parameters do not match this request')
        if sha256_file(weights) != stats.get('adapter_safetensors_sha256'):
            raise ValueError('Completed training weights changed')
        return stats
    if arm_dir.exists() and any(arm_dir.iterdir()):
        raise ValueError('Partial training preserved; optimizer/RNG resume is unsupported. Use a new run.')
    return None
