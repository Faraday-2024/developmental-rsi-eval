"""Verify the public RF7B projection. No model, network, Torch, or raw rescoring."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def close(actual, expected, label, tolerance=1e-10):
    require(math.isfinite(actual) and abs(actual - expected) <= tolerance, label)


def verify(root):
    evidence = root / 'evidence/GEMINI-RF7B-2026-12-09'
    source = root / 'research/gemini_rf7b_snapshot'
    manifest = read(evidence / 'manifest.json')
    require(bool(manifest['published_files']), 'Empty publication file manifest')
    for name, expected in manifest['published_files'].items():
        path = (root / name).resolve()
        require(path.is_relative_to(root.resolve()), 'File path escapes repository')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'File SHA mismatch: ' + name)
    sources = read(source / 'SOURCE.json')
    for name, info in sources['files'].items():
        require(hashlib.sha256((source / name).read_bytes()).hexdigest() == info['published_sha256'], 'Source mismatch: ' + name)
        require(manifest['raw_capture_file_manifest'][name]['sha256'] == info['original_sha256'], 'Original source binding: ' + name)
    runs = read(evidence / 'run_manifests.json')
    for name, run in runs.items():
        config = run['config']
        require(digest(config) == run['fingerprint'], 'Run fingerprint mismatch: ' + name)
        script = 'eval_priority_dev7b.py' if 'priority' in name else 'drsi_7b_dev_curriculum.py'
        require(config['script_sha256'] == sources['files'][script]['original_sha256'], 'Run/source mismatch')
        if 'core_script_sha256' in config:
            require(config['core_script_sha256'] == sources['files']['drsi_7b_dev_curriculum.py']['original_sha256'], 'Core source mismatch')
        require(config['official_corpus_sha256'] == manifest['raw_capture_file_manifest']['bsm_official/mixed_grid_lifecycle.jsonl']['sha256'], 'Corpus binding mismatch')
    audit = read(evidence / 'raw_audit_receipt.json')
    review = read(evidence / 'review.json')
    rf = rows(evidence / 'rf_records.jsonl')
    gsm = rows(evidence / 'gsm8k_records.jsonl')
    training = rows(evidence / 'train_steps.jsonl')
    require(len(rf) == 1664 and len(gsm) == 300 and len(training) == 540, 'Captured row counts')
    require(len({(r['model'], r['suite'], r['condition'], r['step_idx']) for r in rf}) == len(rf), 'Duplicate RF row')
    require(len({(r['model'], r['task_id']) for r in gsm}) == len(gsm), 'Duplicate math row')
    for row in rf + gsm:
        require(row['run_fingerprint'] == runs[row['source_run']]['fingerprint'], 'Row fingerprint mismatch')
        require('raw' not in row and 'gold' not in row and 'pred' not in row, 'Unprojected test text/answer')
        require(len(row['raw_text_sha256']) == 64 and len(row['original_line_sha256']) == 64, 'Missing provenance hash')
    groups = defaultdict(list)
    for row in rf:
        require(row['suite'] in {'official_bsm90', 'ood_w9001', 'ood_w9002', 'ood_w9003'}, 'Unexpected world')
        require(0 <= row['iou'] <= 1, 'IoU range')
        require(row['at_cap'] == (row['output_tokens'] >= 1536), 'Token cap status')
        require(row['parsed_ok'] or row['iou'] == 0, 'Invalid output scored positive')
        domain = 'official_bsm90' if row['suite'] == 'official_bsm90' else 'synthetic_worlds_90'
        groups[(row['model'], domain, row['condition'])].append(row)
    models = ['base_7b', 'direct_icl_rl', 'stateless_only', 'dev_curriculum_7b']
    for model in models:
        for domain, conditions in [('official_bsm90', ['icl_raw', 'anchored_corrupted_prev_map', 'deanchored_evidence_map']),
                                   ('synthetic_worlds_90', ['icl_raw', 'anchored_corrupted_prev_map'])]:
            for condition in conditions:
                expected = 90
                if model == 'direct_icl_rl' and domain == 'synthetic_worlds_90':
                    expected = 44 if condition == 'icl_raw' else 0
                require(len(groups[(model, domain, condition)]) == expected, 'Unexpected evaluation coverage')
    for cell in audit['table']:
        rs = groups[(cell['model'], cell['domain'], cell['condition'])]
        valid = [r for r in rs if r['parsed_ok']]
        require(len(rs) == cell['n'] and len(valid) == cell['parsed'], 'Cell count/validity')
        require(sum(r['at_cap'] for r in rs) == cell['at_cap'], 'Cell cap count')
        require(cell['complete'] == (len(rs) == cell['expected']), 'Cell completion flag')
        close(statistics.mean(r['iou'] for r in rs), cell['mean_iou'], 'Cell mean')
        close(statistics.mean(r['iou'] for r in valid), cell['parsed_only_mean_iou'], 'Valid-only mean')
        for stage, expected in cell['stage_means'].items():
            close(statistics.mean(r['iou'] for r in rs if r['stage_idx'] == int(stage)), expected, 'Stage mean')
    for label, expected in audit['comparisons'].items():
        parts = label.split('/')
        control = {'dev_vs_base': 'base_7b', 'dev_vs_direct': 'direct_icl_rl', 'dev_vs_stateless': 'stateless_only'}[parts[0]]
        domain, condition = ('synthetic_worlds_90', 'icl_raw') if len(parts) == 2 else parts[1:]
        aa = {(r['suite'], r['step_idx']): r for r in groups[('dev_curriculum_7b', domain, condition)]}
        bb = {(r['suite'], r['step_idx']): r for r in groups[(control, domain, condition)]}
        keys = sorted(aa.keys() & bb.keys())
        valid = [k for k in keys if aa[k]['parsed_ok'] and bb[k]['parsed_ok']]
        require(len(keys) == expected['n_matched'] and len(valid) == expected['both_valid_n'], 'Matched count')
        close(statistics.mean(aa[k]['iou'] - bb[k]['iou'] for k in keys), expected['mean_diff'], 'Matched mean')
        close(statistics.mean(aa[k]['iou'] - bb[k]['iou'] for k in valid), expected['both_valid_mean_diff'], 'Common-valid mean')
        for world, diff in expected['per_world_or_suite_diff'].items():
            close(statistics.mean(aa[k]['iou'] - bb[k]['iou'] for k in keys if k[0] == world), diff, 'Per-world difference')
    for model in models:
        rs = [r for r in gsm if r['model'] == model]
        require(len(rs) == (0 if model == 'direct_icl_rl' else 100), 'Math coverage')
        if rs:
            require({'n': len(rs), 'correct': sum(r['correct'] for r in rs)} == audit['math'][model], 'Math count')
    stats = read(evidence / 'train_stats.json')
    candidate_count = 0
    for arm, saved in stats.items():
        rs = [r for r in training if r['arm'] == arm]
        require([r['step'] for r in rs] == list(range(1, 181)), 'Training steps missing or duplicated')
        require(all(r['run_fingerprint'] == saved['run_fingerprint'] == runs['drsi_7b_dev_curriculum_v1']['fingerprint'] for r in rs), 'Training binding')
        tokens = 0
        for row in rs:
            if 'candidates' in row:
                cs = row['candidates']
                require(len(cs) == 4, 'Training group size')
                require(sum(c['out_tokens'] for c in cs) == row['total_comp_tokens'], 'Training group token count')
                for c in cs:
                    require('raw' not in c and 'completion_token_ids' not in c, 'Unprojected training candidate')
                    expected_reward = max(0., c['iou'] - (0.05 if c['n_tx'] > 20 else 0.)) if c['parsed_ok'] else 0.
                    close(c['reward'], round(expected_reward, 4), 'Projected reward arithmetic')
                close(statistics.mean(c['reward'] for c in cs), row['mean_r'], 'Training mean reward', 0.000050001)
                candidate_count += len(cs)
                tokens += row['total_comp_tokens']
            else:
                tokens += row['completion_tokens']
        require(sum(r['updated'] for r in rs) == saved['effective_updates'] == audit['training'][arm]['effective_updates'], 'Effective updates')
        require(tokens == saved['total_completion_tokens'] == audit['training'][arm]['tokens'], 'Training token totals')
        require(dict(Counter(r['stage_tag'] for r in rs)) == audit['training'][arm]['stage_tags'], 'Stage mix')
        priority_adapters = runs['drsi_7b_dev_curriculum_v1_priority_eval']['config']['adapter_hashes']
        if arm in priority_adapters:
            require(saved['adapter_safetensors_sha256'] == priority_adapters[arm], 'Adapter binding')
    require(candidate_count == manifest['captured']['rl_candidates'] == 1680, 'Training candidate count')
    require(manifest['captured'] == {'rf': len(rf), 'math': len(gsm), 'train_steps': len(training), 'rl_candidates': candidate_count}, 'Manifest count mismatch')
    missing = 1800 + 400 - len(rf) - len(gsm)
    require(missing == 236 == review['original_plan_completeness']['missing_total'], 'Missing planned rows')
    return {'status': 'PASS_PUBLIC_PROJECTION', 'rf': len(rf), 'math': len(gsm), 'training_steps': len(training),
            'rl_candidates': candidate_count, 'missing_planned_evaluations': missing,
            'scope': 'File integrity and projected statistics only; NOT independent raw rescoring or a new model run.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.root), ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, statistics.StatisticsError) as exc:
        print(json.dumps({'status': 'FAIL', 'reason': str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)
