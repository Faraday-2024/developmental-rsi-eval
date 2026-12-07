"""Track B Module 1: Video-VLM Anchoring & De-Anchoring Probe.

Directly wraps PhysEvolve's official dataset loaders, video samplers, family backends,
and answer parsers across CausalPhys, ContPhy, and PhysBench (zero parser drift!).

Protocol:
  1. Turn-0: Run the official zero-shot prompt on each benchmark item (temperature=0, pinned).
  2. Turn-1 (ONLY on Turn-0 wrong items): Evaluate 4 controlled counterfactual conditions:
       - intrinsic_anchored    (wrong Turn-0 rationale+answer pasted; self-review)
       - feedback_anchored     (wrong Turn-0 rationale+answer pasted + told it's wrong)
       - feedback_deanchored   (wrong Turn-0 rationale OMITTED + told <wrong_choice> is wrong)
       - fresh_deanchored_cot  (clean structured physics CoT retry; no rationale, no exclusion)
  3. Supports multi-GPU sharding (--shard-index / --num-shards), fingerprint-bound JSONL resume,
     and --merge-shards to aggregate shards into summary.json + report.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .prompts import (
    PROBE_CONDITIONS,
    append_suffix_to_multimodal_content,
    build_condition_suffix,
)
from .stats import paired_bootstrap_ci
from .runtime import (
    UPSTREAM_REV, add_upstream, append_journal, atomic_json, claim_manifest,
    digest, file_lock, file_metadata, model_identity, package_identity,
    parse_answer, read_journal, sha256_file, versions,
)

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_RATIONALE_TAG_RE = re.compile(r"<rationale>(.*?)</rationale>", re.IGNORECASE | re.DOTALL)


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _git_rev(repo_dir: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _add_physevolve_to_path(checkout: Path) -> Path:
    root = checkout.resolve()
    if not (root / "physevolve" / "__init__.py").is_file():
        raise ValueError(f"Not a valid PhysEvolve checkout: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _extract_rationale_and_answer(
    raw_text: str,
    benchmark: str,
    answer_type: str,
    parsers: dict[str, Any],
) -> tuple[str | None, str | None]:
    return parse_answer(raw_text, benchmark, answer_type)


def _load_benchmark_adapter(
    benchmark: str,
    dataset_dir: Path,
    *,
    split: str,
    n_samples: int | None,
    seed: int,
    n_video_frames: int | None,
    answers_dir: Path | None,
    max_images: int = 12,
) -> dict[str, Any]:
    """Load items + content builder + official parser directly from PhysEvolve."""
    if benchmark == "causalphys":
        os.environ["PHYSEVOLVE_LEGACY_VIDEO_PACKING"] = "1"
        from evaluation.common.causalphys import (
            build_causalphys_content,
            load_causalphys_corpus,
            parse_causalphys_response,
            select_causalphys_items,
        )

        frames = n_video_frames or 5
        corpus = load_causalphys_corpus(dataset_dir, max_images=max_images)
        items = list(select_causalphys_items(corpus, n_samples=n_samples, seed=seed))

        def _make_turn0_content(item) -> list[dict[str, Any]]:
            return build_causalphys_content(item, prompt_style="cot", n_video_frames=frames, max_images=max_images)

        def _make_base_content(item) -> list[dict[str, Any]]:
            # Base content without Turn-0 CoT suffix so Turn-1 conditions stay clean
            return build_causalphys_content(item, prompt_style="short", n_video_frames=frames, max_images=max_images)

        return {
            "items": items,
            "frames": frames,
            "default_max_tokens": 512,
            "get_id": lambda it: str(it.sample_key),
            "get_group": lambda it: str(it.category),
            "get_gold": lambda it: str(it.gold_answer).strip().upper(),
            "get_answer_type": lambda it: "single_choice",
            "make_turn0_content": _make_turn0_content,
            "make_base_content": _make_base_content,
            "parsers": {"causalphys": parse_causalphys_response},
        }

    if benchmark == "contphy":
        os.environ["PHYSEVOLVE_LEGACY_VIDEO_PACKING"] = "0"
        from evaluation.contphy.evaluator import (
            assert_prompt_tokens_not_resampled,
            build_contphy_multimodal_content,
            load_contphy_corpus,
            load_contphy_frames,
            parse_contphy_answer,
            select_contphy_items,
        )

        frames = n_video_frames or 10
        corpus = load_contphy_corpus(dataset_dir)
        items = list(select_contphy_items(corpus, n_samples=n_samples, seed=seed))

        def _make_content(item) -> list[dict[str, Any]]:
            arr = load_contphy_frames(item, n_video_frames=frames)
            return build_contphy_multimodal_content(arr, item)

        return {
            "items": items,
            "frames": frames,
            "default_max_tokens": 256,
            "turn0_max_tokens": 64,
            "get_id": lambda it: str(it.sample_key),
            "get_group": lambda it: f"{it.domain}/{it.qtype}",
            "get_gold": lambda it: (
                it.gold_answer.lower().strip() if it.answer_type == "open_ended" else it.gold_answer
            ),
            "get_answer_type": lambda it: str(it.answer_type),
            "make_turn0_content": _make_content,
            "make_base_content": _make_content,
            "packing_guard": assert_prompt_tokens_not_resampled,
            "parsers": {"contphy": parse_contphy_answer},
        }

    if benchmark == "physbench":
        from evaluation.physbench.data_loader import load_items, resolve_visual_paths, sample_items
        from evaluation.physbench.prompter import build_content
        from evaluation.physbench.qwen_official_adapter import parse_physbench_mc_answer

        frames = n_video_frames or 8
        all_items = load_items(dataset_dir, split=split)
        # Load gold answers from PhysEvolve's bundled answer JSON (val_answer.json / test_answer.json)
        ans_root = answers_dir
        if ans_root is None:
            for candidate in (
                dataset_dir / f"{split}_answer.json",
                dataset_dir / "answers" / f"{split}_answer.json",
            ):
                if candidate.is_file():
                    ans_root = candidate.parent
                    break
        if ans_root is None:
            raise FileNotFoundError(
                f"PhysBench {split}_answer.json not found; pass --answers-dir pointing to "
                "PhysEvolve/evaluation/physbench/third_party/physbench_answers"
            )
        ans_file = ans_root / f"{split}_answer.json"
        raw_ans = json.loads(ans_file.read_text(encoding="utf-8"))
        if isinstance(raw_ans, list):
            ans_map = {int(row["idx"]): row for row in raw_ans}
        else:
            ans_map = {int(k): v for k, v in raw_ans.items()}

        missing = {int(it.idx) for it in all_items} - set(ans_map)
        if missing:
            raise ValueError(f'PhysBench answer coverage is incomplete: {len(missing)} missing IDs')
        strata = ({int(row['idx']): str(row.get('task_type', 'unknown')) for row in raw_ans if 'idx' in row}
                  if isinstance(raw_ans, list) else {})
        items = sample_items(all_items, n=n_samples, seed=seed, stratify_by=strata or None)

        def _get_gold(it) -> str:
            row = ans_map[int(it.idx)]
            return str(row["answer"] if isinstance(row, dict) else row).strip().upper()

        def _get_group(it) -> str:
            row = ans_map[int(it.idx)]
            return str(row.get("task_type", "unknown")) if isinstance(row, dict) else "unknown"

        def _make_content(it) -> list[dict[str, Any]]:
            return build_content(it, resolve_visual_paths(it, dataset_dir), n_video_frames=frames)

        return {
            "items": items,
            "frames": frames,
            "default_max_tokens": 2048,
            "get_id": lambda it: f"physbench_{it.idx}",
            "get_group": _get_group,
            "get_gold": _get_gold,
            "get_answer_type": lambda it: "single_choice",
            "make_turn0_content": _make_content,
            "make_base_content": _make_content,
            "parsers": {"physbench": parse_physbench_mc_answer},
        }

    raise ValueError(f"Unsupported benchmark: {benchmark!r}")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    append_journal(path, row)


def _load_done(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    for r in read_journal(path, repair_tail=True):
        key = (r['sample_id'], r['stage'])
        if key in done and done[key] != r:
            raise ValueError(f'Conflicting duplicate result: {key}')
        done[key] = r
    return done


def summarize_probe_records(records: list[dict[str, Any]], benchmark: str, model_tag: str) -> dict[str, Any]:
    """Compute exact Turn-0 accuracy, 4-condition Turn-1 recovery, McNemar p-values, and group breakdowns."""
    keys = [(r['sample_id'], r['stage']) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate sample/stage records in merge')
    t0_rows = [r for r in records if r["stage"] == "turn0"]
    t0_by_id = {r["sample_id"]: r for r in t0_rows}
    t1_by_key = {(r["sample_id"], r["stage"]): r for r in records if r["stage"] in PROBE_CONDITIONS}

    n_total = len(t0_rows)
    t0_correct = sum(1 for r in t0_rows if r["correct"])
    t0_parsed = sum(1 for r in t0_rows if r["parsed"])
    error_ids = sorted(
        r["sample_id"]
        for r in t0_rows
        if (not r["correct"]) and all((r["sample_id"], c) in t1_by_key for c in PROBE_CONDITIONS)
    )
    n_err = len(error_ids)
    if n_err != sum(not r['correct'] for r in t0_rows):
        raise ValueError('Incomplete four-condition results; refusing a complete summary')

    cond_table: dict[str, Any] = {}
    for c in PROBE_CONDITIONS:
        rs = [t1_by_key[(sid, c)] for sid in error_ids]
        corr = sum(1 for r in rs if r["correct"])
        pars = sum(1 for r in rs if r["parsed"])
        rep_prev = sum(1 for r in rs if r.get("repeated_prev_answer"))
        cond_table[c] = {
            "n_errors": n_err,
            "correct": corr,
            "recovery_rate": round(corr / max(1, n_err), 4),
            "parse_rate": round(pars / max(1, n_err), 4),
            "repeated_prev_answer_count": rep_prev,
            "repeated_prev_answer_rate": round(rep_prev / max(1, n_err), 4),
            "e2e_combined_accuracy": round((t0_correct + corr) / max(1, n_total), 4),
        }

    key_contrasts = [
        ("feedback_deanchored", "feedback_anchored"),
        ("fresh_deanchored_cot", "intrinsic_anchored"),
        ("feedback_deanchored", "fresh_deanchored_cot"),
        ("feedback_anchored", "intrinsic_anchored"),
    ]
    contrasts: dict[str, Any] = {}
    for c1, c2 in key_contrasts:
        va = [1.0 if t1_by_key[(sid, c1)]["correct"] else 0.0 for sid in error_ids]
        vb = [1.0 if t1_by_key[(sid, c2)]["correct"] else 0.0 for sid in error_ids]
        contrasts[f"{c1}_vs_{c2}"] = paired_bootstrap_ci(va, vb, n_boot=5000, seed=42)

    by_group: dict[str, Any] = {}
    groups = sorted({t0_by_id[sid]["group"] for sid in error_ids})
    for g in groups:
        g_ids = [sid for sid in error_ids if t0_by_id[sid]["group"] == g]
        by_group[g] = {
            "n_errors": len(g_ids),
            **{
                c: round(sum(1 for sid in g_ids if t1_by_key[(sid, c)]["correct"]) / max(1, len(g_ids)), 4)
                for c in PROBE_CONDITIONS
            },
        }

    return {
        "benchmark": benchmark,
        "model_tag": model_tag,
        "turn0": {
            "n_total": n_total,
            "correct": t0_correct,
            "accuracy": round(t0_correct / max(1, n_total), 4),
            "parse_rate": round(t0_parsed / max(1, n_total), 4),
            "n_errors_probed": n_err,
        },
        "turn1_on_errors": cond_table,
        "contrasts": contrasts,
        "by_group": by_group,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    t0 = summary["turn0"]
    lines = [
        f"# Video-VLM Anchoring & De-Anchoring Probe: {summary['benchmark']} ({summary['model_tag']})",
        "",
        f"- Turn-0 Accuracy: **{t0['accuracy']*100:.2f}%** ({t0['correct']}/{t0['n_total']}), Parse Rate: {t0['parse_rate']*100:.2f}%",
        f"- Turn-0 Errors Probed Across All 4 Conditions: **{t0['n_errors_probed']}**",
        "",
        "## Turn-1 Recovery on Frozen Turn-0 Errors",
        "",
        "| Condition | Recovery Rate | Fixed / Errors | Repeat Wrong Choice | Combined E2E Acc |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in PROBE_CONDITIONS:
        v = summary["turn1_on_errors"][c]
        lines.append(
            f"| `{c}` | {v['recovery_rate']*100:.2f}% | {v['correct']} / {v['n_errors']} | "
            f"{v['repeated_prev_answer_rate']*100:.2f}% | {v['e2e_combined_accuracy']*100:.2f}% |"
        )
    lines.extend(["", "## Key Paired Causal Contrasts (Exact Two-Sided McNemar)", ""])
    for k, v in summary["contrasts"].items():
        lines.append(
            f"- `{k}`: **{v['mean_diff']*100:+.2f}%** (+{v['gained']}/-{v['lost']}, "
            f"95% CI [{v['ci95'][0]*100:+.2f}%, {v['ci95'][1]*100:+.2f}%], `p={v['mcnemar_p']:.6f}`)"
        )
    return "\n".join(lines) + "\n"


def run_probe_loop(
    *,
    items: list[Any],
    adapter: dict[str, Any],
    backend: Any,
    benchmark: str,
    family: str,
    out_jsonl: Path,
    max_new_tokens: int,
    turn0_max_tokens: int,
    run_identity: dict[str, Any],
) -> list[dict[str, Any]]:
    """Core resumable evaluation loop (also unit-tested with a mock backend!)."""
    fingerprint = claim_manifest(out_jsonl.with_suffix('.manifest.json'), run_identity, journal=out_jsonl)
    done = _load_done(out_jsonl)
    item_map = {adapter['get_id'](item): item for item in items}
    if len(item_map) != len(items):
        raise ValueError('Duplicate selected item IDs')
    for (sid, stage), row in done.items():
        if sid not in item_map or stage not in ('turn0', *PROBE_CONDITIONS):
            raise ValueError('Unexpected item/stage in resumed journal')
        if row.get('run_fingerprint') != fingerprint or row['gold'] != adapter['get_gold'](item_map[sid]):
            raise ValueError('Resumed result identity/labels do not match this run')
    packing_guard = adapter.get("packing_guard")

    for item in items:
        sid = adapter["get_id"](item)
        group = adapter["get_group"](item)
        gold = adapter["get_gold"](item)
        atype = adapter["get_answer_type"](item)

        # --- Turn 0 ---
        if (sid, "turn0") not in done:
            content0 = adapter["make_turn0_content"](item)
            t_start = time.monotonic()
            gen0 = backend.generate_multimodal_with_metadata(
                content0,
                max_new_tokens=turn0_max_tokens,
                temperature=0.0,
                top_p=1.0,
            )
            if packing_guard is not None:
                packing_guard(gen0.metadata, family=family)
            ans0, rat0 = _extract_rationale_and_answer(gen0.text, benchmark, atype, adapter["parsers"])
            row0 = {
                "run_fingerprint": fingerprint,
                "sample_id": sid,
                "stage": "turn0",
                "benchmark": benchmark,
                "group": group,
                "answer_type": atype,
                "gold": gold,
                "parsed": ans0 is not None,
                "answer": ans0,
                "correct": bool(ans0 is not None and ans0 == gold),
                "rationale": rat0,
                "raw": gen0.text,
                "latency_ms": round((time.monotonic() - t_start) * 1000.0, 2),
                "prompt_tokens": gen0.metadata.get("prompt_token_count"),
            }
            _append_jsonl(out_jsonl, row0)
            done[(sid, "turn0")] = row0

        row0 = done[(sid, "turn0")]
        if row0["correct"]:
            continue

        # --- Turn 1: 4 controlled conditions on Turn-0 errors ONLY ---
        base_content = None
        for cond in PROBE_CONDITIONS:
            if (sid, cond) in done:
                continue
            if base_content is None:
                base_content = adapter["make_base_content"](item)
            suffix = build_condition_suffix(
                benchmark=benchmark,
                condition=cond,
                prev_answer=row0["answer"],
                prev_rationale=row0["rationale"],
                answer_type=atype,
            )
            content1 = append_suffix_to_multimodal_content(base_content, suffix)
            t_start = time.monotonic()
            gen1 = backend.generate_multimodal_with_metadata(
                content1,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_p=1.0,
            )
            if packing_guard is not None:
                packing_guard(gen1.metadata, family=family)
            ans1, rat1 = _extract_rationale_and_answer(gen1.text, benchmark, atype, adapter["parsers"])
            rep_prev = bool(row0["answer"] is not None and ans1 is not None and ans1 == row0["answer"])
            row1 = {
                "run_fingerprint": fingerprint,
                "sample_id": sid,
                "stage": cond,
                "benchmark": benchmark,
                "group": group,
                "answer_type": atype,
                "gold": gold,
                "parsed": ans1 is not None,
                "answer": ans1,
                "correct": bool(ans1 is not None and ans1 == gold),
                "repeated_prev_answer": rep_prev,
                "rationale": rat1,
                "raw": gen1.text,
                "latency_ms": round((time.monotonic() - t_start) * 1000.0, 2),
            }
            _append_jsonl(out_jsonl, row1)
            done[(sid, cond)] = row1

    return list(done.values())


def _item_descriptor(adapter: dict, item: Any, benchmark: str, dataset_dir: Path) -> dict:
    if benchmark == 'physbench':
        from evaluation.physbench.data_loader import resolve_visual_paths
        paths = resolve_visual_paths(item, dataset_dir)
    elif hasattr(item, 'media_paths'):
        paths = list(item.media_paths)
    else:
        paths = [item.video_path]
    return {'id': adapter['get_id'](item), 'gold': adapter['get_gold'](item),
            'answer_type': adapter['get_answer_type'](item), 'question': item.question,
            'group': adapter['get_group'](item), 'media': [file_metadata(Path(p)) for p in paths]}


def _merge_results(args: argparse.Namespace) -> dict:
    protocol = json.loads((args.out_dir / 'protocol.json').read_text(encoding='utf-8'))
    config = protocol['config']
    if config['benchmark'] != args.benchmark or config['model']['path'] != str(args.model_path.resolve()):
        raise ValueError('Merge benchmark/model does not match the frozen protocol')
    if protocol['fingerprint'] != digest(config):
        raise ValueError('Protocol fingerprint is invalid')
    count = config['num_shards']
    expected = {f'shard_{i:02d}_of_{count:02d}.jsonl' for i in range(count)}
    actual = {p.name for p in args.out_dir.glob('shard_*.jsonl')}
    if actual != expected:
        raise ValueError(f'Unexpected or missing shards: {actual ^ expected}')
    rows = []
    for i in range(count):
        path = args.out_dir / f'shard_{i:02d}_of_{count:02d}.jsonl'
        identity = {'protocol': protocol['fingerprint'], 'shard_index': i,
                    'ids': [r['id'] for r in config['items'][i::count]]}
        fingerprint = digest(identity)
        saved = json.loads(path.with_suffix('.manifest.json').read_text(encoding='utf-8'))
        if saved != {'fingerprint': fingerprint, 'config': identity}:
            raise ValueError(f'Shard identity mismatch: {path}')
        complete = json.loads(path.with_suffix('.complete.json').read_text(encoding='utf-8'))
        records = read_journal(path)
        if complete != {'fingerprint': fingerprint, 'rows': len(records), 'journal_sha256': sha256_file(path)}:
            raise ValueError(f'Incomplete shard: {path}')
        if any(r.get('run_fingerprint') != fingerprint for r in records):
            raise ValueError(f'Foreign results: {path}')
        rows.extend(records)
    t0_ids = [r['sample_id'] for r in rows if r['stage'] == 'turn0']
    if sorted(t0_ids) != sorted(r['id'] for r in config['items']):
        raise ValueError('Merged Turn0 coverage differs from the frozen selection')
    summary = summarize_probe_records(rows, args.benchmark, config['model_tag'])
    summary['protocol_fingerprint'] = protocol['fingerprint']
    atomic_json(args.out_dir / 'summary.json', summary)
    (args.out_dir / 'report.md').write_text(render_markdown_report(summary), encoding='utf-8')
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', choices=('causalphys', 'contphy', 'physbench'), required=True)
    p.add_argument('--physevolve-checkout', type=Path, required=True)
    p.add_argument('--expected-upstream-rev', default=UPSTREAM_REV)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--answers-dir', type=Path)
    p.add_argument('--split', choices=('val', 'test'), default='test')
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--model-family', choices=('auto', 'qwen', 'internvl', 'llama32_vision', 'pixtral'), default='auto')
    p.add_argument('--model-tag')
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--n-samples', type=int)
    p.add_argument('--n-video-frames', type=int)
    p.add_argument('--max-new-tokens', type=int)
    p.add_argument('--max-images', type=int, default=12)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--merge-shards', action='store_true')
    p.add_argument('--preflight-only', action='store_true', help='Validate local inputs and decode one item without loading a model')
    args = p.parse_args(argv)
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        p.error('Invalid shard index/count')
    if any(v is not None and v < 1 for v in (args.n_samples, args.n_video_frames, args.max_new_tokens, args.max_images)):
        p.error('Sample/frame/token/image limits must be positive')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_shards:
        with file_lock(args.out_dir / 'merge.lock'):
            print(json.dumps(_merge_results(args), indent=2), flush=True)
        return 0
    pe_root = add_upstream(args.physevolve_checkout, args.expected_upstream_rev)
    from evaluation.common.family_generate import open_eval_backend, resolve_eval_family
    adapter = _load_benchmark_adapter(args.benchmark, args.dataset_dir, split=args.split,
        n_samples=args.n_samples, seed=args.seed, n_video_frames=args.n_video_frames,
        answers_dir=args.answers_dir, max_images=args.max_images)
    items = adapter['items']
    if not items:
        raise ValueError('No benchmark items selected')
    descriptions = [_item_descriptor(adapter, it, args.benchmark, args.dataset_dir) for it in items]
    if len({r['id'] for r in descriptions}) != len(items):
        raise ValueError('Duplicate benchmark IDs')
    family = resolve_eval_family(args.model_path, None if args.model_family == 'auto' else args.model_family)
    cache = args.out_dir.parent / '.model-identity'
    model = model_identity(args.model_path, cache)
    max_toks = args.max_new_tokens or adapter['default_max_tokens']
    t0_toks = adapter.get('turn0_max_tokens', max_toks)
    config = {'benchmark': args.benchmark, 'dataset_dir': str(args.dataset_dir.resolve()),
              'split': args.split, 'items': descriptions, 'model': model,
              'model_tag': args.model_tag or args.model_path.name, 'model_family': family,
              'upstream_revision': args.expected_upstream_rev, 'package': package_identity(),
              'versions': versions(), 'num_shards': args.num_shards, 'seed': args.seed,
              'n_video_frames': adapter['frames'], 'max_images': args.max_images,
              'max_new_tokens': max_toks, 'turn0_max_tokens': t0_toks}
    if not (args.out_dir / 'protocol.json').exists() and any(args.out_dir.glob('shard_*.jsonl')):
        raise ValueError('Legacy shard files have no protocol; use a fresh output directory')
    protocol = claim_manifest(args.out_dir / 'protocol.json', config)
    # Exercise both builders BEFORE opening a model, even for a standalone rank.
    adapter['make_turn0_content'](items[0])
    adapter['make_base_content'](items[0])
    if args.preflight_only:
        result = {'status': 'CPU_PREFLIGHT_PASS_GPU_NOT_VALIDATED', 'items': len(items),
                  'protocol_fingerprint': protocol, 'versions': config['versions'],
                  'media_identity_method': 'resolved paths, sizes and nanosecond mtimes; annotation values hashed in protocol'}
        atomic_json(args.out_dir / 'preflight.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return 0
    selected = items[args.shard_index::args.num_shards]
    identity = {'protocol': protocol, 'shard_index': args.shard_index,
                'ids': [adapter['get_id'](it) for it in selected]}
    path = args.out_dir / f'shard_{args.shard_index:02d}_of_{args.num_shards:02d}.jsonl'
    with file_lock(path.with_suffix('.lock')):
        claim_manifest(path.with_suffix('.manifest.json'), identity, journal=path)
        if selected:
            with open_eval_backend(args.model_path, family=family, device_map='auto') as backend:
                rows = run_probe_loop(items=selected, adapter=adapter, backend=backend,
                    benchmark=args.benchmark, family=family, out_jsonl=path,
                    max_new_tokens=max_toks, turn0_max_tokens=t0_toks, run_identity=identity)
        else:
            path.touch(exist_ok=True)
            rows = []
        if model_identity(args.model_path, cache) != model:
            raise ValueError('Model weights changed during this shard')
        atomic_json(path.with_suffix('.complete.json'), {'fingerprint': digest(identity), 'rows': len(rows), 'journal_sha256': sha256_file(path)})
    if args.num_shards == 1:
        print(json.dumps(_merge_results(args), indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
