"""Guarded invocation of the unchanged pinned official evaluators."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .runtime import (UPSTREAM_REV, add_upstream, claim_manifest, file_lock,
                      model_identity, package_identity, versions)
from .vlm_anchoring_probe import _item_descriptor, _load_benchmark_adapter


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', choices=('causalphys', 'contphy', 'physbench'), required=True)
    p.add_argument('--physevolve-checkout', type=Path, required=True)
    p.add_argument('--expected-upstream-rev', default=UPSTREAM_REV)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--model-family', default='auto')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--answers-dir', type=Path)
    p.add_argument('--split', choices=('val', 'test'), default='test')
    p.add_argument('--n-samples', type=int)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args(argv)
    if args.n_samples is not None and args.n_samples < 1:
        p.error('n-samples must be positive')
    root = add_upstream(args.physevolve_checkout, args.expected_upstream_rev)
    from evaluation.common.family_generate import resolve_eval_family
    family = resolve_eval_family(args.model_path, None if args.model_family == 'auto' else args.model_family)
    spec = {'causalphys': ('run_causalphys_vlm_eval.py', '--dataset-dir', 5, 512),
            'contphy': ('run_contphy_vlm_eval.py', '--dataset-dir', 10, 64),
            'physbench': ('run_physbench_official_eval.py', '--dataset-path', 8, 2048)}
    script, dataset_flag, frames, tokens = spec[args.benchmark]
    entry = root / 'scripts/eval' / script
    if not entry.is_file():
        raise FileNotFoundError(entry)
    answers = args.answers_dir
    if args.benchmark == 'physbench' and answers is None:
        answers = root / 'evaluation/physbench/third_party/physbench_answers'
    adapter = _load_benchmark_adapter(args.benchmark, args.dataset_dir, split=args.split,
        n_samples=args.n_samples, seed=args.seed, n_video_frames=frames, answers_dir=answers)
    if not adapter['items']:
        raise ValueError('No evaluation items')
    items = [_item_descriptor(adapter, it, args.benchmark, args.dataset_dir) for it in adapter['items']]
    adapter['make_turn0_content'](adapter['items'][0])
    cmd = [sys.executable, '-B', str(entry), dataset_flag, str(args.dataset_dir),
           '--model-path', str(args.model_path), '--model-family', family,
           '--out-dir', str(args.out_dir), '--n-video-frames', str(frames),
           '--max-new-tokens', str(tokens), '--temperature', '0', '--seed', str(args.seed)]
    if args.n_samples is not None:
        cmd += ['--n-samples', str(args.n_samples)]
    if args.benchmark == 'causalphys':
        cmd += ['--prompt-style', 'cot']
    if args.benchmark == 'physbench':
        cmd += ['--split', args.split, '--answers-dir', str(answers)]
    config = {'benchmark': args.benchmark, 'upstream_revision': args.expected_upstream_rev,
              'model': model_identity(args.model_path, args.out_dir.parent / '.model-identity'),
              'items': items, 'command': cmd, 'package': package_identity(), 'versions': versions()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(args.out_dir / 'bridge_eval.lock'):
        manifest = args.out_dir / 'bridge_eval_manifest.json'
        if not manifest.exists() and any(p.name != 'bridge_eval.lock' for p in args.out_dir.iterdir()):
            raise ValueError('Existing evaluation output has no identity manifest; use a fresh directory')
        claim_manifest(manifest, config)
        if args.preflight_only:
            print(json.dumps({'status': 'CPU_OFFICIAL_EVAL_PREFLIGHT_PASS_GPU_NOT_VALIDATED', 'command': cmd}, indent=2))
            return 0
        return subprocess.run(cmd, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
