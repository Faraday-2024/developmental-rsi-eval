"""Refit the last learner after teacher withdrawal from fixed synthetic features."""

import hashlib
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
DIGESTS = {
    "withdrawal": "56ee9e9122df4ef1ed6877290a7e7042c40841e084ac243319b737f8b05aedb9",
    "handoff": "e6280670c42a99093aff24b13713e2fc41a06a45da356f15a2edd3e3ee9cd1ab",
}


def representations(bank, phase):
    x = bank["X"]
    if phase == "withdrawal":
        a, b, c, d, u, v, w = x.T
        norm2 = u*u + (v-w)**2 + 1e-12
        time = -((a-c)*u + (b-d)*(v-w)) / norm2
        offset = ((a-c)*(v-w) - (b-d)*u) / np.sqrt(norm2)
        return {
            "NoTeacher_Raw7": x,
            "Raw_CheapGeo7": np.c_[a, b, time, offset, u, v, w],
            "Stu_B0": np.c_[x, bank["b0"]],
            "Stu_B1": np.c_[x, bank["b1"]],
            "Stu_B1_Mismatched": np.c_[x, bank["mismatch"]],
            "KeepTool_B1": np.c_[x, bank["tool"]],
            "Stu_Oracle": np.c_[x, bank["oracle"]],
            "Stu_CheapGeo": np.c_[x, bank["geo"]],
            "Stu_NoTeacher_Rand11": np.c_[x, bank["rand"]],
            "Stu_B1_Out4Only": bank["b1"],
            "Stu_B1_ShufFB": np.c_[x, bank["b1"]],
        }
    return {
        "NoPrior_Raw7": x,
        "DirectRaw80_MLP": np.c_[x, bank["direct"]],
        "S2_From_B0_Full": np.c_[x, bank["before"]],
        "S2_Stage1Only_Redist": np.c_[x, bank["old"]],
        "S2_Stage2_Broken": np.c_[x, bank["broken"]],
        "S2_From_S1_Full": np.c_[x, bank["full"]],
        "S2_From_S1_S2Out4": bank["full"][:, 4:],
        "S2_From_S1_ShufFB": np.c_[x, bank["full"]],
        "DirectTwoStage_D1+D2": np.c_[x, bank["s1_3"], bank["keep"]],
        "Oracle_S2True4": bank["truth"],
    }


def predict(features, labels):
    """Choose the penalty using four interleaved folds of the support prefix."""
    if not len(labels):
        return np.zeros(128)

    def solve(train, test, penalty):
        x = features[train]
        scale = x.std(axis=0)
        scale[scale < 1e-8] = 1

        def kernel(z):
            distances = cdist(z / scale, x / scale, "sqeuclidean")
            return np.exp(-distances / x.shape[1])

        y = labels[train]
        systems = kernel(x) + penalty[:, None, None] * np.eye(len(x))
        rhs = np.tile((y - y.mean())[None, :, None], (len(penalty), 1, 1))
        weights = np.linalg.solve(systems, rhs)
        return kernel(features[test]) @ weights[:, :, 0].T + y.mean()

    grid = np.array([.001, .01, .1, 1, 10])
    errors = np.zeros(len(grid))
    support = np.arange(len(labels))
    for fold in range(4):
        mask = support % 4 == fold
        pred = solve(support[~mask], support[mask], grid)
        errors += ((pred - labels[mask, None]) ** 2).sum(axis=0)
    return solve(support, np.arange(64, 192), grid[[errors.argmin()]])[:, 0]


def replay(phase):
    path = ROOT / (phase + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[phase]:
        raise ValueError(f"Changed input: {path.name}")
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    tasks, methods, budgets = (arrays.pop(key).tolist() for key in ("tasks", "methods", "budgets"))
    recorded = arrays.pop("r2")
    scores = np.empty_like(recorded)
    for i in range(12):
        for j, task in enumerate(tasks):
            bank = {k: v[i, j] for k, v in arrays.items()}
            y = bank.pop("y")
            x = representations(bank, phase)
            tag = f"q36_blind_shuf_fb|{i}|{task}" if phase == "withdrawal" else f"q37_blind_s3_shuf_fb|{i}"
            seed = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")
            rng = np.random.default_rng(seed % (2**32 - 1))
            for k, n in enumerate(budgets):
                order = rng.permutation(n)
                while (order == np.arange(n)).any():
                    order = rng.permutation(n)
                for m, name in enumerate(methods):
                    train = y[order] if name.endswith("_ShufFB") else y[:n]
                    residual = predict(x[name], train) - y[64:]
                    scores[i, j, m, k] = 1 - np.mean(residual**2) / (y[64:].var() + 1e-12)

    np.testing.assert_allclose(scores, recorded, atol=5.1e-7, rtol=0)
    print(f"{phase}: {scores.size} scores reproduced")
    for j, task in enumerate(tasks):
        print(f"\n{task:28}", *[f"{k:7}" for k in budgets])
        for m, name in enumerate(methods):
            print(f"{name:28}", *[f"{val:7.3f}" for val in scores[:, j, m].mean(0)])
        a, b = (("Stu_B1", "Stu_B0") if phase == "withdrawal"
                else ("S2_From_S1_Full", "S2_Stage1Only_Redist"))
        delta = scores[:, j, methods.index(a)] - scores[:, j, methods.index(b)]
        for n in (16, 32):
            d = delta[:, budgets.index(n)]
            half = t.ppf(.975, 11) * d.std(ddof=1) / np.sqrt(12)
            print(f"{a} - {b} ({n}): {d.mean():.4f} [{d.mean()-half:.4f}, {d.mean()+half:.4f}]")


if __name__ == "__main__":
    for phase in DIGESTS:
        replay(phase)
