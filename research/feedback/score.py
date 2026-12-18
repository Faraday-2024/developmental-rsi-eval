"""Regenerate the matched tasks, then rescore the saved model probabilities."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from worlds import build_eval_suite, build_training_datasets

ROOT = Path(__file__).resolve().parent
MODELS = ("Feedback_ICL", "Shuffled_Hist", "Clean_NoHist", "Base")
KS = (0, 2, 4, 8)


def data():
    manifest = json.loads((ROOT / "sources.json").read_text("utf8"))

    def check_rows(name, rows):
        h = hashlib.sha256()
        for r in rows:
            h.update((json.dumps(r, ensure_ascii=False) + "\n").encode())
        if h.hexdigest() != manifest["source_sha256"]["data/" + name + ".jsonl"]:
            raise ValueError(f"Split changed: {name}")

    for name, training in zip(("train_feedback", "train_shuffled", "train_clean_nohist"),
                              build_training_datasets(300, 24001), strict=True):
        check_rows(name, training)
    rows = build_eval_suite(48, 24999, "blind_unseen")
    check_rows("eval_blind_unseen", rows)
    path = ROOT / "predictions.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["predictions_sha256"]:
        raise ValueError("Prediction file changed")
    with np.load(path, allow_pickle=False) as saved:
        return rows, {arm: saved[arm + "_p_yes"] for arm in MODELS}


def matched(rows):
    index = {}
    for i, r in enumerate(rows):
        if r["mode"] == "matched":
            key = r["family"], r["pair_idx"], r["world_id"], r["query_idx"]
            index.setdefault(key, {})[r["k"]] = i
    ids = np.array([[index[key][k] for k in KS] for key in sorted(index)])
    if ids.shape != (576, 4) or len({key[:2] for key in index}) != 72:
        raise ValueError("Incomplete pairs")
    for group in ids:
        last = rows[group[-1]]
        for i in group:
            r = rows[i]
            if any(r[k] != last[k] for k in ("query_feats", "label")) or any(
                r[k] != last[k][:r["k"]] for k in ("obs_feats", "obs_labels")
            ):
                raise ValueError("Query or observation prefix changed")
    return ids


def logit(rows, ids):
    # Four queries share a world. Estimate scales from its observed examples only.
    out = np.full(ids.shape, .5)
    for i in range(0, len(ids), 4):
        query = np.array([rows[j]["query_feats"] for j in ids[i:i+4, 0]])
        for k in range(1, len(KS)):
            row = rows[ids[i, k]]
            x = np.array(row["obs_feats"])
            y = row["obs_labels"]
            if len(set(y)) == 1:
                out[i:i+4, k] = (1 + sum(y)) / (len(y) + 2)
            else:
                mu, sd = x.mean(0), x.std(0) + 1e-8
                fit = LogisticRegression().fit((x - mu) / sd, y)
                out[i:i+4, k] = fit.predict_proba((query - mu) / sd)[:, 1]
    return out


def interval(difference):
    # One draw keeps both worlds, all questions and all training seeds together.
    d = difference.mean(0).reshape(3, 24, 8).mean(2)
    rng = np.random.default_rng(4424)
    samples = [rng.choice(family, size=(20000, 24)) for family in d]
    return np.quantile(np.concatenate(samples, axis=1).mean(1), [.025, .975])


def main():
    rows, saved = data()
    ids = matched(rows)
    y = np.array([r["label"] for r in rows])[ids]
    predictions = {name: p[:, ids] for name, p in saved.items()}
    predictions["Logistic"] = logit(rows, ids)[None, :, :]
    accuracy = {}
    print("Accuracy (%)             0      2      4      8    mean(2,4,8)    Brier")
    for name, p in predictions.items():
        accuracy[name] = acc = ((p >= .5) == y).astype(float)
        brier = ((p - y)**2)[:, :, 1:].mean()
        print(f"{name:19}", *(f"{100*x:6.2f}" for x in acc.mean((0, 1))),
              f"{100*acc[:, :, 1:].mean():10.2f}       {brier:.5f}")
    print("Additional gain from 2 to 8 observations (percentage points, paired 95% CI)")
    for control in ("Shuffled_Hist", "Clean_NoHist", "Logistic"):
        delta = accuracy["Feedback_ICL"] - accuracy[control]
        gain = 100 * (delta[:, :, 3] - delta[:, :, 1])
        low, high = interval(gain)
        print(f"Feedback_ICL - {control}: {gain.mean():+.2f} [{low:+.2f}, {high:+.2f}]")


if __name__ == "__main__":
    main()
