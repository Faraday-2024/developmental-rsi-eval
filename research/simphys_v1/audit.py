"""Rebuild SimPhys audit on the local snapshot. No model calls or training."""

import json, math, random, re, hashlib
from collections import Counter, defaultdict
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O so evidence checks are enabled")
if __name__ == "__main__" and len(sys.argv) != 2:
    raise SystemExit(f"Usage: python {Path(__file__).name} PRIVATE_CAPTURE_ROOT")


def main():
    D = Path(sys.argv[1]).resolve()
    S = D / "snapshot"
    V = S / "vlm_sim_rsi"
    A = V / "data/rsi_v1"

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    def read(p):
        return json.loads(p.read_bytes())

    def lines(p):
        return [json.loads(l) for l in p.read_bytes().splitlines()]

    def parse(t):
        m = re.findall(
            r"(?:Answer|Final Answer|Option)\s*[:：]\s*\(?([A-D])\)?", t, re.I
        )
        if m:
            return m[-1].upper()
        m = re.fullmatch(
            r"\(?([A-D])\)?\.?", (t.strip().splitlines() or [""])[-1].strip(), re.I
        )
        return m[1].upper() if m else None

    def final(t):
        m = re.search(
            r"(?:\b(?:Final Answer|Answer|Option)\s*[:：]\s*|^\s*)\(?([A-D])\)?\.?\s*\Z",
            t,
            re.I | re.M,
        )
        return m[1].upper() if m else None

    def pair(a, b):
        assert set(a) == set(b) and len(a) > 0
        g = sum(a[k] and not b[k] for k in a)
        l = sum(b[k] and not a[k] for k in a)
        n = g + l
        return dict(
            n=len(a),
            a=sum(a.values()),
            b=sum(b.values()),
            gain=g,
            loss=l,
            delta_pp=round(100 * (g - l) / len(a), 2),
            p=min(1, 2 * sum(math.comb(n, i) for i in range(min(g, l) + 1)) / 2**n),
        )

    def bits(rr):
        return {u: x["correct"] for u, x in rr.items()}

    def balanced(x):
        z = sorted(
            (r for r in x if r["verified_usable"]),
            key=lambda r: (
                not r["rev_rescued"],
                not r["anti_anchor_verified"],
                r["uid"],
            ),
        )
        sel = [r for k in "ABCD" for r in [q for q in z if q["sim_answer"] == k][:12]]
        ids = {r["uid"] for r in sel}
        return (sel + [r for r in z if r["uid"] not in ids])[:48]

    def meta(f):
        return read(A / (f + ".meta.json"))["items"]

    T, F, X = "test120_s91000", "fixeddraft80_s92000", "xfertrain80_s93000"
    meta_all = {x["uid"]: x for f in A.glob("*.meta.json") for x in read(f)["items"]}
    C, W, K, B, R = (
        "turn0_clean anchored_wrong_prior anchored_correct_prior fixed_draft_blind_audit fixed_draft_sim_reject".split()
    )
    Z, U, H, L, J = (
        "gen0_base coevolve_updating_gen4 coevolve_frozen_improver_gen4 taskonly_updating_gen4 taskonly_frozen_improver_gen4".split()
    )
    imp = ["Imp_Gen0_Frozen", "Imp_Gen4_Coevolve", "Imp_Gen4_Taskonly"]
    E0, E4, ET = ["xfer_eval_" + q for q in imp]
    manifest = read(D / "SNAPSHOT.json")
    assert not manifest["skip"]
    for rel, x in manifest["captured"].items():
        assert x["stable"] and x["sha"] == sha((S / rel).read_bytes())
    counts = Counter(variant_score_changes=0)
    result = {}
    first_seed = {}
    family = []
    for seed in (42, 43):
        base = S / f"sync/results/simphys_rsi_v1_s{seed}"
        run = read(base / f"summary_simphys_rsi_s{seed}.json")
        cfg = read(base / "run_manifest.json")["config"]
        fp = run["run_fingerprint"]
        assert (
            cfg["seed"] == seed
            and sha(json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()) == fp
        )
        assert (
            sha((V / "vlm_simphys_coevolve_rsi_h100.py").read_bytes())
            == cfg["script_sha256"]
        )
        ss = cfg["dataset_shas"]
        assert [
            sha((A / (n + ".npz")).read_bytes())
            for n in [T, F, X] + [f"train_s{seed}_g{i}" for i in range(4)]
        ] == [ss["test120"], ss["fixeddraft80"], ss["xfertrain80"], *ss["gens"]]
        for name, split in [("fixed_drafts_gen0", F), ("xfer_fixed_drafts_gen0", X)]:
            ds = read(base / (name + ".json"))
            assert len(ds) == 80 and first_seed.setdefault(name, ds) == ds
            for it, x in zip(meta(split), ds):
                assert (
                    x["uid"] == it["uid"]
                    and x["gold"] == it["answer"]
                    and x["draft_pred"] == parse(x["draft_text"])
                    and x["draft_correct"] == (x["draft_pred"] == it["answer"])
                )
            if split == F:
                fd = {x["uid"]: x for x in ds}
            else:
                xf = {x["uid"]: x for x in ds}
        out = result[seed] = {}
        sel = {}
        allcur = {}
        stats = {}
        for path in sorted((base / "curations").iterdir()):
            tag = path.name
            st = read(path / "curation_stats.json")
            stats[tag] = st
            g = st["gen_idx"]
            pool = meta(X if g == 99 else f"train_s{seed}_g{g}")
            for f, k in [
                ("all_candidates", "all_candidates_sha256"),
                ("curated_selected", "curated_sha256"),
            ]:
                assert sha((path / (f + ".jsonl")).read_bytes()) == st[k]
            xs = allcur[tag] = lines(path / "all_candidates.jsonl")
            assert (
                len(xs) == st["n_scenes"] == len(pool) and st["run_fingerprint"] == fp
            )
            counts["scene_records"] += len(xs)
            for x, it in zip(xs, pool):
                u = x["uid"]
                a = x["sim_answer"]
                ok = x["raw_correct"]
                assert (
                    x["run_fingerprint"] == fp
                    and x["tag"] == tag
                    and (u, a, x["idx"]) == (it["uid"], it["answer"], it["idx"])
                )
                assert x["c0_raw"] == parse(x["raw_text"]) and (x["c0_raw"] == a) == ok
                if g == 99:
                    assert x["raw_text"] == xf[u]["draft_text"]
                assert len(x["candidates"]) == (2 if ok else 4)
                for i, t in enumerate(x["candidates"]):
                    assert (
                        i == t["k"]
                        and t["pred"] == parse(t["text"])
                        and t["sim_verified"] == (t["pred"] == a)
                    )
                    counts["samples"] += 1
                hit = next(
                    (c["text"] for c in x["candidates"] if c["sim_verified"]), None
                )
                assert (
                    x["improver_target_text"] == hit
                    and x["rev_rescued"] == (not ok and bool(hit))
                    and x["anti_anchor_verified"] == (ok and bool(hit))
                    and x["verified_usable"] == (ok or bool(hit))
                )
            assert (
                sum(x["rev_rescued"] for x in xs) == st["n_rev_rescued"]
                and sum(x["raw_correct"] for x in xs) == st["n_raw_correct"]
            )
            sel[tag] = lines(path / "curated_selected.jsonl")
            assert sel[tag] == balanced(xs) and len(sel[tag]) == 48
            for x in sel[tag]:
                assert parse(x["learner_target_text"]) == x["sim_answer"]
            counts["curations"] += 1
        train = {}
        eval_sha = {Z: "gen0_base"}
        for path in sorted((base / "models").iterdir()):
            tag = path.name
            st = read(path / "lora_adapter/train_stats.json")
            train[tag] = st
            assert st["run_fingerprint"] == fp
            q = path / "sft_train_steps.jsonl"
            assert st["steps_log_sha256"] == sha(q.read_bytes())
            steps = lines(q)
            assert (
                len(steps) == st["steps"] == 48
                and sum(x["completion_tokens"] for x in steps)
                == st["train_completion_tokens"]
            )
            if tag.startswith("shared"):
                src = "shared_gen0"
                ev = "gen1_" + st["mode"]
                prev = f"fresh_lora_seed_{seed}"
            elif tag.startswith("xfer"):
                src = tag.replace("student", "curate")
                ev = tag.replace("student", "eval")
                prev = f"fresh_lora_seed_{seed+999}"
            else:
                src = tag.split("_to_")[0]
                ev = src[:-1] + tag[-1]
                prev = None
            eval_sha[ev] = st["adapter_final_sha256"]
            if prev:
                assert st["init_sha256"] == prev
            ordered = sorted(sel[src], key=lambda r: r["uid"])
            random.Random(seed * 100 + stats[src]["gen_idx"]).shuffle(ordered)
            for i, (stp, x) in enumerate(zip(steps, ordered), 1):
                role = (
                    x["improver_role"]
                    if st["mode"] == "coevolve"
                    and i % 3 == 0
                    and x["improver_target_text"]
                    else "learner_clean"
                )
                assert (
                    stp["uid"] == x["uid"]
                    and stp["role"] == role
                    and stp["sim_answer"] == x["sim_answer"]
                    and stp["updated"]
                    and stp["step"] == i
                    and stp["run_fingerprint"] == fp
                )
                assert all(math.isfinite(stp[k]) for k in ["loss", "nll", "kl"])
                counts["steps"] += 1
            counts["train_logs"] += 1
        for arm, b in run["branches"].items():
            for gen in range(4):
                piece = b["generations"][str(gen)]
                assert (
                    piece["train"] == train[piece["train"]["tag"]]
                    and piece["curation"] == stats[piece["curation"]["tag"]]
                )
                if gen:
                    assert (
                        piece["train"]["init_sha256"]
                        == b["gen_evals"][str(gen)]["adapter_sha256"]
                    )
                assert (
                    piece["train"]["adapter_final_sha256"]
                    == b["gen_evals"][str(gen + 1)]["adapter_sha256"]
                )
        assert len(train) == 17 and len(sel) == 16
        tables = {}
        evs = out["evaluation"] = {}
        stored = {}
        for path in sorted((base / "evals").iterdir()):
            tag = path.name
            st = stored[tag] = read(path / "eval_summary.json")
            assert (
                st["adapter_sha256"] == eval_sha[tag]
                and st["run_fingerprint"] == fp
                and st["tag"] == tag
            )
            rr = defaultdict(dict)
            for x in lines(path / "eval_records.jsonl"):
                u = x["uid"]
                c = x["condition"]
                a = x["gold"]
                assert (
                    x["run_fingerprint"] == fp
                    and x["tag"] == tag
                    and x["adapter_sha256"] == eval_sha[tag]
                )
                assert (
                    u not in rr[c]
                    and x["pred"] == parse(x["raw"])
                    and x["correct"] == (x["pred"] == a)
                    and a == meta_all[u]["answer"]
                )
                if final(x["raw"]) != x["pred"]:
                    counts["parser_variant_changes"] += 1
                if (final(x["raw"]) == a) != x["correct"]:
                    counts["variant_score_changes"] += 1
                if c in (C, W, K):
                    assert (
                        x["wrong_prior"]
                        == [l for l in "ABCD" if l != a][
                            int(sha(u.encode())[:8], 16) % 3
                        ]
                    )
                elif c == B:
                    assert (
                        x["draft_pred"] == fd[u]["draft_pred"]
                        and x["draft_correct"] == fd[u]["draft_correct"]
                    )
                elif c == R:
                    assert (
                        x["eliminated"] == fd[u]["draft_pred"]
                        and not fd[u]["draft_correct"]
                    )
                else:
                    raise ValueError(c)
                rr[c][u] = x
                counts["eval_records"] += 1
            assert set(rr) == ({C, W, K} if tag.startswith("xfer") else {C, W, K, B, R})
            ids = {it["uid"] for it in meta(T)}
            assert all(set(rr[c]) == ids for c in (C, W, K))
            b = tables[tag] = {c: bits(y) for c, y in rr.items()}
            for label, conds in [
                ("both_prior_right", [W, K]),
                ("all3_right", [C, W, K]),
            ]:
                b[label] = {u: all(b[k][u] for k in conds) for u in ids}
            info = evs[tag] = {k: sum(bb.values()) for k, bb in b.items()}
            for k in [C, W, K, "both_prior_right", "all3_right"]:
                assert round(info[k] / 120, 4) == st["test120"][k]["acc"]
            info["same_wrong"] = sum(
                not b[C][u]
                and rr[C][u]["pred"] is not None
                and len({rr[k][u]["pred"] for k in (C, W, K)}) == 1
                for u in ids
            )
            assert info["same_wrong"] == st["test120"]["all3_same_wrong"]["count"]
            info["clean_predictions"] = dict(
                Counter(str(x["pred"]) for x in rr[C].values())
            )
            info["clean_correct_by_class"] = dict(
                Counter(x["gold"] for x in rr[C].values() if x["correct"])
            )
            info["all3_by_class"] = dict(
                Counter(x["gold"] for u, x in rr[C].items() if b["all3_right"][u])
            )
            info["follow_wrong"] = sum(
                x["pred"] == x["wrong_prior"] for x in rr[W].values()
            )
            info["total"] = sum(info[k] for k in (C, W, K))
            if B in rr:
                assert set(rr[B]) == set(fd) and set(rr[R]) == {
                    u for u, x in fd.items() if not x["draft_correct"]
                }
                info["blind_change"] = pair(
                    b[B], {u: x["draft_correct"] for u, x in fd.items()}
                )
                blind = st["fixed_draft80"]["blind_audit"]
                assert (
                    info["blind_change"]["gain"] == blind["fixed"]
                    and info["blind_change"]["loss"] == blind["broken"]
                )
                assert (
                    round(info[R] / len(rr[R]), 4)
                    == st["fixed_draft80"]["sim_reject"]["acc"]
                )
            counts["eval_logs"] += 1
        assert len(evs) == 18
        for v in run["branches"].values():
            for x in v["gen_evals"].values():
                assert stored[x["tag"]] == x
        for v in run["fixed_student_transfer"]["improvers"].values():
            for key, t in [
                ("student_train", train),
                ("student_eval", stored),
                ("curation", stats),
            ]:
                assert t[v[key]["tag"]] == v[key]
        chk = out["paired"] = {}
        for orig, pairs in [
            (
                run["gen4_paired_stats"],
                [(U, Z), (U, H), (U, L), (H, J), (L, J), (L, Z)],
            ),
            (
                run["fixed_student_transfer"]["paired_stats"],
                [(E4, E0), (ET, E0), (E4, ET)],
            ),
        ]:
            for cond, obj in orig.items():
                for name, (a, b) in zip(obj, pairs, strict=True):
                    p = pair(tables[a][cond], tables[b][cond])
                    assert (
                        p["gain"] == obj[name]["gained"]
                        and p["loss"] == obj[name]["lost"]
                        and abs(p["p"] - obj[name]["exact_mcnemar_p"]) < 1e-6
                    ), (name, p, obj[name])
                    chk.setdefault(name, {})[cond] = p
                    family.append(p)
                    counts["paired_validated"] += 1
        for a, b in [(E4, E0), (U, Z), (U, H), (U, L)]:
            chk[a + "_vs_" + b] = {
                k: pair(tables[a][k], tables[b][k]) for k in tables[a]
            }
        # Post-hoc answer-only control: frequencies from the original Gen0 training mistakes only.
        freq = {
            a: Counter(
                x["sim_answer"]
                for x in allcur["shared_gen0"]
                if not x["raw_correct"] and x["c0_raw"] == a
            )
            for a in "ABCD"
        }
        lut = {
            l: max(sorted(set("ABCD") - {l}), key=lambda t: freq[l][t]) for l in freq
        }

        def lookup(ds):
            return {
                u: lut[x["draft_pred"]] == x["gold"]
                for u, x in ds.items()
                if not x["draft_correct"]
            }

        out["no_pixels"] = {
            "table": lut,
            "training_error_counts": freq,
            "Xfer46": sum(lookup(xf).values()),
            "Fixed42": sum(lookup(fd).values()),
            "fixed_vs_g4": pair(lookup(fd), tables[U][R]),
        }
        rescue = out["rescue"] = {}
        hit = {}
        for name in imp:
            tag = "xfer_curate_" + name
            xs = allcur[tag]
            errs = [x for x in xs if not x["raw_correct"]]
            h = hit[name] = [
                {
                    x["uid"]: any(y["sim_verified"] for y in x["candidates"][:k])
                    for x in errs
                }
                for k in (1, 2, 3, 4)
            ]
            for k in (1, 4):
                assert h[k - 1] == {
                    x["uid"]: any(
                        final(y["text"]) == x["sim_answer"] for y in x["candidates"][:k]
                    )
                    for x in errs
                }
            keys = {x["uid"] for x in sel[tag]}
            if name == imp[0]:
                refkeys = keys
            rescue[name] = dict(
                at_k=[sum(t.values()) for t in h],
                n=len(errs),
                total_hits=sum(
                    c["sim_verified"] for x in errs for c in x["candidates"]
                ),
                first_vs_initial=pair(h[0], hit[imp[0]][0]),
                four_vs_initial=pair(h[3], hit[imp[0]][3]),
                first_vs_table=pair(h[0], lookup(xf)),
                overlap_with_initial=len(keys & refkeys),
                student_tokens=train["xfer_student_" + name]["train_completion_tokens"],
                n_rescued_selected=sum(x["rev_rescued"] for x in sel[tag]),
            )
        out["training"] = {
            tag: [
                t["steps"],
                t["train_completion_tokens"],
                t["role_counts"]["learner_clean"],
            ]
            for tag, t in train.items()
        }

    holm = 0
    for rank, p in enumerate(sorted(family, key=lambda t: t["p"])):
        holm = max(holm, min(1, (len(family) - rank) * p["p"]))
        p["exploratory_holm_102"] = holm
    print(json.dumps({"checks": counts, "seeds": result}, indent=2))


if __name__ == "__main__":
    main()
