"""Prepare Strictly Disjoint Balanced 512x320 MuJoCo Datasets for 2-Seed x 4-Gen Simulator-Verified RSI.

Generates (idempotently) under `--out-dir`:
  Shared held-out sets (0 overlap with any training seed):
    - test120_s91000.npz      (per_class=30, n=120)
    - fixeddraft80_s92000.npz (per_class=20, n=80)
    - xfertrain80_s93000.npz  (per_class=20, n=80)
  Seed 42 4-generation training pools (per_class=24, n=96 each):
    - train_s42_g0.npz (seed=11042), g1 (12042), g2 (13042), g3 (14042)
  Seed 43 4-generation training pools (per_class=24, n=96 each):
    - train_s43_g0.npz (seed=11043), g1 (12043), g2 (13043), g3 (14043)

Writes `dataset_manifest.json` with SHA256 hashes and verifies 0 UID overlap across all 11 splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from simphys_mujoco_gen_grid512 import generate_balanced_pool  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--out-dir",
        type=str,
        default="data/rsi_v1",
    )
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("test120_s91000.npz", 30, 91000),
        ("fixeddraft80_s92000.npz", 20, 92000),
        ("xfertrain80_s93000.npz", 20, 93000),
        ("train_s42_g0.npz", 24, 11042),
        ("train_s42_g1.npz", 24, 12042),
        ("train_s42_g2.npz", 24, 13042),
        ("train_s42_g3.npz", 24, 14042),
        ("train_s43_g0.npz", 24, 11043),
        ("train_s43_g1.npz", 24, 12043),
        ("train_s43_g2.npz", 24, 13043),
        ("train_s43_g3.npz", 24, 14043),
    ]

    manifest = {"splits": {}}
    seen_uids: set[str] = set()
    for fname, per_cls, seed in specs:
        npz_p = out_dir / fname
        meta_p = npz_p.with_suffix(".meta.json")
        if npz_p.exists() and meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if meta.get("total") == per_cls * 4 and meta.get("seed") == seed:
                print(f"[SKIP] {fname} already verified (n={meta['total']})", flush=True)
            else:
                meta = generate_balanced_pool(npz_p, per_class=per_cls, seed=seed)
        else:
            meta = generate_balanced_pool(npz_p, per_class=per_cls, seed=seed)

        uids = [it["uid"] for it in meta["items"]]
        overlap = seen_uids & set(uids)
        assert not overlap, f"UID overlap detected in {fname}: {list(overlap)[:5]}"
        seen_uids.update(uids)
        manifest["splits"][fname] = {
            "seed": seed,
            "total": meta["total"],
            "class_counts": meta["class_counts"],
            "subtype_counts": meta["subtype_counts"],
            "npz_sha256": meta["npz_sha256"],
            "meta_sha256": hashlib.sha256(meta_p.read_bytes()).hexdigest(),
        }

    manifest["total_unique_scenes"] = len(seen_uids)
    m_p = out_dir / "dataset_manifest.json"
    m_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[SIMPHYS PREP COMPLETE] 11 splits, {len(seen_uids)} strictly disjoint scenes -> {m_p}", flush=True)


if __name__ == "__main__":
    main()
