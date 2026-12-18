"""Synthetic threshold tasks for matched, shuffled and direct training."""

import os
import sys
import json
import math
import hashlib
import random
import collections
import numpy as np

OUT_DIR = os.environ.get("Q24_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(OUT_DIR, "data")


def sample_state_T1_slip(rng):
    ang = round(rng.uniform(10.0, 50.0), 1)
    v0 = round(rng.uniform(0.0, 10.0), 1)
    mass = round(rng.uniform(1.0, 9.0), 1)
    rough = round(rng.uniform(0.5, 4.5), 1)
    score = math.tan(math.radians(ang)) * (1.0 + 0.04 * v0) - 0.08 * rough
    return [ang, v0, mass, rough], f"angle={ang}deg, v0={v0}m/s, mass={mass}kg, rough={rough}", score

def sample_theta_T1(rng):
    return round(rng.uniform(0.25, 1.05), 3)

def sample_state_T2_bounce(rng):
    vx = round(rng.uniform(2.0, 12.0), 1)
    vy = round(rng.uniform(1.0, 8.0), 1)
    dist = round(rng.uniform(2.0, 10.0), 1)
    height = round(rng.uniform(1.0, 9.0), 1)
    score = (vx * math.sqrt(height)) / (dist + 1.0)
    return [vx, vy, dist, height], f"vx={vx}m/s, vy={vy}m/s, dist={dist}m, height={height}m", score

def sample_theta_T2(rng):
    return round(rng.uniform(1.2, 4.2), 3)

def sample_state_T3_heat(rng):
    t_cold = round(rng.uniform(10.0, 40.0), 1)
    t_hot = round(t_cold + rng.uniform(10.0, 80.0), 1)
    thick = round(rng.uniform(1.0, 6.0), 1)
    area = round(rng.uniform(1.0, 5.0), 1)
    score = (t_hot - t_cold) * area / (thick * 10.0)
    return [t_hot, t_cold, thick, area], f"T_hot={t_hot}C, T_cold={t_cold}C, thick={thick}cm, area={area}m2", score

def sample_theta_T3(rng):
    return round(rng.uniform(2.0, 8.0), 3)

def sample_state_T4_buoyancy(rng):
    vol = round(rng.uniform(1.0, 6.0), 1)
    mass = round(rng.uniform(1.0, 12.0), 1)
    temp = round(rng.uniform(5.0, 35.0), 1)
    speed = round(rng.uniform(0.0, 10.0), 1)
    score = (mass / vol) + 0.06 * speed
    return [vol, mass, temp, speed], f"vol={vol}L, mass={mass}kg, temp={temp}C, speed={speed}m/s", score

def sample_theta_T4(rng):
    return round(rng.uniform(1.2, 3.6), 3)

# --- 3 BLIND HELD-OUT MECHANISM FAMILIES ---

def sample_state_H1_optics(rng):
    inc = round(rng.uniform(15.0, 75.0), 1)
    wl = round(rng.uniform(400.0, 700.0), 0)
    slab = round(rng.uniform(1.0, 8.0), 1)
    tilt = round(rng.uniform(0.0, 20.0), 1)
    score = math.sin(math.radians(inc)) * (1.0 + 0.08 * (wl - 550.0) / 150.0)
    return [inc, wl, slab, tilt], f"inc={inc}deg, wl={int(wl)}nm, slab={slab}mm, tilt={tilt}deg", score

def sample_theta_H1(rng):
    return round(rng.uniform(0.45, 0.85), 3)

def sample_state_H2_circuit(rng):
    volt = round(rng.uniform(3.0, 15.0), 1)
    freq = round(rng.uniform(10.0, 100.0), 1)
    cap = round(rng.uniform(0.5, 4.0), 1)
    load = round(rng.uniform(10.0, 90.0), 1)
    score = volt / math.sqrt(1.0 + (freq * cap / 60.0) ** 2)
    return [volt, freq, cap, load], f"volt={volt}V, freq={freq}Hz, cap={cap}uF, load={load}ohm", score

def sample_theta_H2(rng):
    return round(rng.uniform(2.5, 7.5), 3)

def sample_state_H3_orbit(rng):
    radius = round(rng.uniform(2.0, 10.0), 1)
    speed = round(rng.uniform(2.0, 9.0), 1)
    mass_p = round(rng.uniform(1.0, 5.0), 1)
    spin = round(rng.uniform(0.0, 10.0), 1)
    score = (speed * speed * radius) / (10.0 * mass_p)
    return [radius, speed, mass_p, spin], f"radius={radius}Mm, speed={speed}km/s, mass_p={mass_p}Eu, spin={spin}rad/s", score

def sample_theta_H3(rng):
    return round(rng.uniform(3.0, 14.0), 3)


FAMILIES = {
    "T1_slip":     {"split": "train", "state_fn": sample_state_T1_slip,     "theta_fn": sample_theta_T1,     "theta_grid": np.linspace(0.25, 1.05, 41)},
    "T2_bounce":   {"split": "train", "state_fn": sample_state_T2_bounce,   "theta_fn": sample_theta_T2,     "theta_grid": np.linspace(1.2, 4.2, 41)},
    "T3_heat":     {"split": "train", "state_fn": sample_state_T3_heat,     "theta_fn": sample_theta_T3,     "theta_grid": np.linspace(2.0, 8.0, 41)},
    "T4_buoyancy": {"split": "train", "state_fn": sample_state_T4_buoyancy, "theta_fn": sample_theta_T4,     "theta_grid": np.linspace(1.2, 3.6, 41)},
    "H1_optics":   {"split": "blind", "state_fn": sample_state_H1_optics,   "theta_fn": sample_theta_H1,     "theta_grid": np.linspace(0.45, 0.85, 41)},
    "H2_circuit":  {"split": "blind", "state_fn": sample_state_H2_circuit,  "theta_fn": sample_theta_H2,     "theta_grid": np.linspace(2.5, 7.5, 41)},
    "H3_orbit":    {"split": "blind", "state_fn": sample_state_H3_orbit,    "theta_fn": sample_theta_H3,     "theta_grid": np.linspace(3.0, 14.0, 41)},
}

TRAIN_FAMS = ["T1_slip", "T2_bounce", "T3_heat", "T4_buoyancy"]
BLIND_FAMS = ["H1_optics", "H2_circuit", "H3_orbit"]


def generate_world_pool(fam_name: str, n_worlds: int, n_obs_pool: int, n_queries: int, seed: int):
    assert n_worlds % 4 == 0, "n_worlds must be divisible by 4 for exact 2x2 sign-balanced bijection"
    rng = random.Random(seed)
    fam = FAMILIES[fam_name]
    state_fn, theta_fn = fam["state_fn"], fam["theta_fn"]

    worlds = []
    for pair_idx in range(n_worlds // 2):
        for _ in range(50):
            theta = theta_fn(rng)
            probe_scores = [state_fn(rng)[2] for _ in range(40)]
            pos_frac = sum(1 for sc in probe_scores if sc > theta) / 40.0
            if 0.25 <= pos_frac <= 0.75:
                break

        queries_raw = []
        for _ in range(n_queries):
            feats, text, sc = state_fn(rng)
            while abs(sc - theta) < 1e-4:
                feats, text, sc = state_fn(rng)
            queries_raw.append((feats, text, sc))

        for sign in (+1, -1):
            wid = f"{fam_name}_w{len(worlds):04d}"
            obs_list = []
            for _ in range(n_obs_pool):
                feats, text, sc = state_fn(rng)
                while abs(sc - theta) < 1e-4:
                    feats, text, sc = state_fn(rng)
                lbl = 1 if sign * (sc - theta) > 0 else 0
                obs_list.append({"feats": feats, "text": text, "score": sc, "label": lbl})
            q_list = []
            for feats, text, sc in queries_raw:
                lbl = 1 if sign * (sc - theta) > 0 else 0
                q_list.append({"feats": feats, "text": text, "score": sc, "label": lbl})
            worlds.append({
                "world_id": wid,
                "pair_idx": pair_idx,
                "family": fam_name,
                "sign": sign,
                "theta": theta,
                "obs": obs_list,
                "queries": q_list,
            })
    return worlds


def build_balanced_bijection(worlds: list, rng: random.Random, flip_half: bool = True):
    """
    Build a strict 1-to-1 bijection donor_idx[wi] over worlds (len N, N % 4 == 0):
    - Fixed-point-free cyclic/random derangement on pair_idx (0 same-pair_idx).
    - If flip_half=True: flips sign on EXACTLY half of the pairs -> exact 2x2 sign balance (N/4 each).
    - If flip_half=False: preserves sign on ALL pairs -> exact same-sign threshold-only bijection.
    """
    n = len(worlds)
    n_pairs = n // 2
    assert n % 4 == 0 and n_pairs >= 2
    # Random cyclic derangement of pair indices
    perm_order = list(range(n_pairs))
    rng.shuffle(perm_order)
    pair_map = {perm_order[i]: perm_order[(i + 1) % n_pairs] for i in range(n_pairs)}

    # Choose exactly half of pairs to flip sign
    flip_pairs = set(perm_order[: n_pairs // 2]) if flip_half else set()

    donor_idx = [None] * n
    for wi, w in enumerate(worlds):
        p_dst = pair_map[w["pair_idx"]]
        flip = (w["pair_idx"] in flip_pairs)
        s_dst = -w["sign"] if flip else w["sign"]
        # World index in pair p_dst: even = +1, odd = -1
        di = 2 * p_dst + (0 if s_dst == 1 else 1)
        donor_idx[wi] = di

    # Strict assertions
    assert len(set(donor_idx)) == n, "Not a bijection"
    sign_tbl = collections.Counter()
    for wi, di in enumerate(donor_idx):
        assert worlds[wi]["pair_idx"] != worlds[di]["pair_idx"], "Same pair_idx collision"
        sign_tbl[(worlds[wi]["sign"], worlds[di]["sign"])] += 1
    if flip_half:
        for s1 in (+1, -1):
            for s2 in (+1, -1):
                assert sign_tbl[(s1, s2)] == n // 4, f"Unbalanced 2x2 sign table: {sign_tbl}"
    else:
        assert sign_tbl[(+1, +1)] == n // 2 and sign_tbl[(-1, -1)] == n // 2
    return donor_idx


def format_prompt(fam_name: str, obs_subset: list, query_text: str, explicit_params=None) -> str:
    lines = [
        f"Domain: {fam_name}",
        "Predict whether the outcome for the query state is YES or NO based on the hidden physical law of this world.",
    ]
    if explicit_params is not None:
        sign_str = "above_threshold" if explicit_params["sign"] == 1 else "below_threshold"
        lines.append(f"Known Law Parameters: polarity={sign_str}, threshold={explicit_params['theta']}")
    if obs_subset:
        lines.append("Observations:")
        for idx, ob in enumerate(obs_subset, start=1):
            ans = "YES" if ob["label"] == 1 else "NO"
            lines.append(f"  {idx}. {ob['text']} -> {ans}")
    else:
        lines.append("Observations: None")
    lines.append(f"Query: {query_text}")
    lines.append("Answer (YES or NO):")
    return "\n".join(lines)


def build_training_datasets(n_worlds_per_fam=300, seed=24001):
    """
    Build 3 strictly equal-size (N = 4,800 = 4 families x 300 worlds x 4 queries) training sets.
    Within each (family, k), Shuffled_Hist uses a strict 2x2 balanced bijection -> EXACT identical
    multiset of observation histories as Feedback_ICL
    """
    rng = random.Random(seed)
    fb_rows, sh_rows, cl_rows = [], [], []
    k_choices = [2, 4, 6, 8]

    for fi, fam in enumerate(TRAIN_FAMS):
        worlds = generate_world_pool(fam, n_worlds=n_worlds_per_fam, n_obs_pool=8, n_queries=4, seed=seed + 100 * (fi + 1))
        # Separate exact bijection per query slot qi (which corresponds 1-to-1 with k in {2,4,6,8})
        bijs = [build_balanced_bijection(worlds, rng, flip_half=True) for _ in range(4)]

        for qi, k in enumerate(k_choices):
            bij = bijs[qi]
            fb_hist_multiset = []
            sh_hist_multiset = []
            for wi, w in enumerate(worlds):
                q = w["queries"][qi]
                ans_str = "YES" if q["label"] == 1 else "NO"
                obs_true = w["obs"][:k]
                obs_shuf = worlds[bij[wi]]["obs"][:k]

                fb_hist_multiset.append(tuple((o["text"], o["label"]) for o in obs_true))
                sh_hist_multiset.append(tuple((o["text"], o["label"]) for o in obs_shuf))

                fb_rows.append({
                    "id": f"{w['world_id']}_q{qi}_k{k}",
                    "family": fam,
                    "world_id": w["world_id"],
                    "k": k,
                    "prompt": format_prompt(fam, obs_true, q["text"]),
                    "label": q["label"],
                    "answer": ans_str,
                })
                sh_rows.append({
                    "id": f"{w['world_id']}_q{qi}_k{k}",
                    "family": fam,
                    "world_id": w["world_id"],
                    "donor_world_id": worlds[bij[wi]]["world_id"],
                    "k": k,
                    "prompt": format_prompt(fam, obs_shuf, q["text"]),
                    "label": q["label"],
                    "answer": ans_str,
                })
                cl_rows.append({
                    "id": f"{w['world_id']}_q{qi}_k0_clean",
                    "family": fam,
                    "world_id": w["world_id"],
                    "k": 0,
                    "prompt": format_prompt(fam, [], q["text"], explicit_params={"sign": w["sign"], "theta": w["theta"]}),
                    "label": q["label"],
                    "answer": ans_str,
                })
            # Assert exact multiset equality of histories
            assert collections.Counter(fb_hist_multiset) == collections.Counter(sh_hist_multiset), "History multiset mismatch"
    return fb_rows, sh_rows, cl_rows


def build_eval_suite(n_worlds_per_fam: int, seed: int, split_name: str):
    """Build unseen-family eval items with matched, full 2x2 independent bijection mismatch, AND same-sign mismatch."""
    rng = random.Random(seed)
    eval_items = []
    for fi, fam in enumerate(BLIND_FAMS):
        worlds = generate_world_pool(fam, n_worlds=n_worlds_per_fam, n_obs_pool=8, n_queries=4, seed=seed + 1000 * (fi + 1))
        bij_full = build_balanced_bijection(worlds, rng, flip_half=True)
        bij_same = build_balanced_bijection(worlds, rng, flip_half=False)

        for wi, w in enumerate(worlds):
            donor_full = worlds[bij_full[wi]]
            donor_same = worlds[bij_same[wi]]
            for qi, q in enumerate(w["queries"]):
                for k in (0, 2, 4, 8):
                    eval_items.append({
                        "split": split_name,
                        "family": fam,
                        "world_id": w["world_id"],
                        "pair_idx": w["pair_idx"],
                        "sign": w["sign"],
                        "query_idx": qi,
                        "k": k,
                        "mode": "matched",
                        "prompt": format_prompt(fam, w["obs"][:k], q["text"]),
                        "label": q["label"],
                        "query_feats": q["feats"],
                        "query_score": q["score"],
                        "obs_feats": [ob["feats"] for ob in w["obs"][:k]],
                        "obs_scores": [ob["score"] for ob in w["obs"][:k]],
                        "obs_labels": [ob["label"] for ob in w["obs"][:k]],
                    })
                    if k > 0:
                        for mode_name, dw in (("mismatch_full", donor_full), ("mismatch_samesign", donor_same)):
                            eval_items.append({
                                "split": split_name,
                                "family": fam,
                                "world_id": w["world_id"],
                                "donor_world_id": dw["world_id"],
                                "pair_idx": w["pair_idx"],
                                "sign": w["sign"],
                                "donor_sign": dw["sign"],
                                "query_idx": qi,
                                "k": k,
                                "mode": mode_name,
                                "prompt": format_prompt(fam, dw["obs"][:k], q["text"]),
                                "label": q["label"],
                                "query_feats": q["feats"],
                                "query_score": q["score"],
                                "obs_feats": [ob["feats"] for ob in dw["obs"][:k]],
                                "obs_scores": [ob["score"] for ob in dw["obs"][:k]],
                                "obs_labels": [ob["label"] for ob in dw["obs"][:k]],
                            })
    return eval_items


def run_strong_baselines(eval_items: list):
    from sklearn.linear_model import LogisticRegression

    fam_stats = {}
    for fam in BLIND_FAMS:
        arr = np.array([it["query_feats"] for it in eval_items if it["family"] == fam and it["k"] == 0], dtype=np.float64)
        fam_stats[fam] = (arr.mean(axis=0), arr.std(axis=0) + 1e-8)

    res = {}
    for k in (0, 2, 4, 8):
        modes = ("matched",) if k == 0 else ("matched", "mismatch_full", "mismatch_samesign")
        for mode in modes:
            sub = [it for it in eval_items if it["k"] == k and it["mode"] == mode]
            y_true = np.array([it["label"] for it in sub], dtype=np.float64)

            p_maj = np.full(len(sub), 0.5)
            p_freq = np.full(len(sub), 0.5)
            p_lr = np.full(len(sub), 0.5)
            p_rbf = np.full(len(sub), 0.5)
            p_orc = np.full(len(sub), 0.5)

            if k > 0:
                for idx, it in enumerate(sub):
                    mu, sd = fam_stats[it["family"]]
                    X = (np.array(it["obs_feats"], dtype=np.float64) - mu) / sd
                    y = np.array(it["obs_labels"], dtype=np.int32)
                    xq = (np.array(it["query_feats"], dtype=np.float64) - mu) / sd

                    # 1. Pure label-frequency shortcut (ignores all x features)
                    p_freq[idx] = (float(np.sum(y)) + 1.0) / (k + 2.0)

                    # 2. Logistic Regression
                    if len(set(y)) < 2:
                        p_lr[idx] = p_freq[idx]
                    else:
                        clf = LogisticRegression(C=1.0, max_iter=100)
                        clf.fit(X, y)
                        p_lr[idx] = float(clf.predict_proba(xq[None, :])[0, 1])

                    # 3. RBF Kernel
                    d2 = np.sum((X - xq[None, :]) ** 2, axis=1)
                    w = np.exp(-0.5 * d2)
                    p_rbf[idx] = float((np.sum(w * y) + 0.5) / (np.sum(w) + 1.0))

                    # 4. Oracle_Family_Bayes
                    grid = FAMILIES[it["family"]]["theta_grid"]
                    obs_sc = np.array(it["obs_scores"], dtype=np.float64)
                    q_sc = float(it["query_score"])
                    post_w, q_preds = [], []
                    for sgn in (+1, -1):
                        for th in grid:
                            pred_obs = (sgn * (obs_sc - th) > 0).astype(np.int32)
                            mism = int(np.sum(pred_obs != y))
                            post_w.append(0.01 ** mism)
                            q_preds.append(1.0 if sgn * (q_sc - th) > 0 else 0.0)
                    pw = np.array(post_w, dtype=np.float64)
                    pw /= pw.sum()
                    p_orc[idx] = float(np.dot(pw, q_preds))

            def metrics(p):
                brier = float(np.mean((p - y_true) ** 2))
                acc = float(np.mean((p >= 0.5).astype(np.float64) == y_true))
                return {"brier": round(brier, 5), "acc": round(acc, 4)}

            res[f"k{k}_{mode}"] = {
                "n": len(sub),
                "Majority_Prior": metrics(p_maj),
                "Obs_LabelFreq": metrics(p_freq),
                "Linear_LogReg_kShot": metrics(p_lr),
                "RBF_Kernel_kShot": metrics(p_rbf),
                "Oracle_Family_Bayes": metrics(p_orc),
            }
    return res


def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return h, os.path.getsize(path)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    gen_blind = ("--generate-blind" in sys.argv)

    fb_rows, sh_rows, cl_rows = build_training_datasets(n_worlds_per_fam=300, seed=24001)
    dev_items = build_eval_suite(n_worlds_per_fam=48, seed=24501, split_name="dev_unseen")

    assert set(TRAIN_FAMS).isdisjoint(set(BLIND_FAMS))
    for name, rows in (("train_fb", fb_rows), ("train_sh", sh_rows), ("train_cl", cl_rows), ("dev_unseen", dev_items)):
        pos_rate = sum(r["label"] for r in rows) / len(rows)
        assert abs(pos_rate - 0.5) < 1e-9, f"{name} imbalanced: {pos_rate}"

    hashes = {}
    for fn, rows in (
        ("train_feedback.jsonl", fb_rows),
        ("train_shuffled.jsonl", sh_rows),
        ("train_clean_nohist.jsonl", cl_rows),
        ("eval_dev_unseen.jsonl", dev_items),
    ):
        h, sz = save_jsonl(os.path.join(DATA_DIR, fn), rows)
        hashes[fn] = {"bytes": sz, "rows": len(rows), "sha256": h}

    dev_baselines = run_strong_baselines(dev_items)
    print(f"[EXACT BIJECTION VERIFIED] N_train={len(fb_rows)} | mean_char_len: fb={np.mean([len(r['prompt']) for r in fb_rows]):.2f}, sh={np.mean([len(r['prompt']) for r in sh_rows]):.2f}")
    print("\nDevelopment baselines (seed 24501)")
    for k_mode, d in dev_baselines.items():
        print(
            f"  {k_mode:20s} (n={d['n']:3d}): "
            f"Freq={d['Obs_LabelFreq']['brier']:.4f}({d['Obs_LabelFreq']['acc']*100:.1f}%) | "
            f"LogReg={d['Linear_LogReg_kShot']['brier']:.4f}({d['Linear_LogReg_kShot']['acc']*100:.1f}%) | "
            f"RBF={d['RBF_Kernel_kShot']['brier']:.4f}({d['RBF_Kernel_kShot']['acc']*100:.1f}%) | "
            f"OracleBayes={d['Oracle_Family_Bayes']['brier']:.4f}({d['Oracle_Family_Bayes']['acc']*100:.1f}%)"
        )

    # Assert mismatch_full is genuinely near 50% even for OracleBayes
    assert 0.45 <= dev_baselines["k8_mismatch_full"]["Oracle_Family_Bayes"]["acc"] <= 0.55, "mismatch_full leaked sign"

    if gen_blind:
        blind_items = build_eval_suite(n_worlds_per_fam=48, seed=24999, split_name="blind_unseen")
        assert abs(sum(r["label"] for r in blind_items) / len(blind_items) - 0.5) < 1e-9
        h, sz = save_jsonl(os.path.join(DATA_DIR, "eval_blind_unseen.jsonl"), blind_items)
        hashes["eval_blind_unseen.jsonl"] = {"bytes": sz, "rows": len(blind_items), "sha256": h}
        print(f"\n[EVAL SET GENERATED (seed=24999, historical split)] rows={len(blind_items)}, sha256={h}")

    pf = {
        "train_families": TRAIN_FAMS,
        "blind_families": BLIND_FAMS,
        "dataset_files": hashes,
        "dev_unseen_baselines_seed24501": dev_baselines,
    }
    with open(os.path.join(OUT_DIR, "q24_preflight_baselines.json"), "w", encoding="utf-8") as f:
        json.dump(pf, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
