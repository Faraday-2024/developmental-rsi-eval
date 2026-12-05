import math
import numpy as np

def auroc(y, p):
    pos = np.asarray(p)[np.asarray(y) == 1]
    neg = np.asarray(p)[np.asarray(y) == 0]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg).sum() + 0.5*(pos[:, None] == neg).sum())/(len(pos)*len(neg)))

def metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.shape != p.shape:
        raise ValueError("Mismatched metric inputs")
    if not len(y):
        return {"n": 0, "brier": None, "auroc": None, "ece": None, "accuracy": None, "bins": []}
    if y.shape != p.shape or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
        raise ValueError("Invalid metric input")
    bins, ece = [], 0.
    ids = np.minimum((p*10).astype(int), 9)
    for b in range(10):
        mask = ids == b
        count = int(mask.sum())
        confidence = float(p[mask].mean()) if count else None
        accuracy = float(y[mask].mean()) if count else None
        if count:
            ece += count/len(y)*abs(confidence-accuracy)
        bins.append({"bin":b, "lower":b/10, "upper":(b+1)/10, "count":count,
            "confidence":confidence, "accuracy":accuracy})
    return {"n":len(y), "accuracy":float(y.mean()), "brier":float(np.mean((p-y)**2)),
        "auroc":auroc(y,p), "ece":float(ece), "bins":bins}

def paired_bootstrap(groups, seed=42, repetitions=2000, alpha=.05):
    if not 0<alpha<1 or repetitions<=0:
        raise ValueError("Invalid bootstrap interval settings")
    # Each item key is a cluster. All its model records are resampled together.
    if not groups:
        return {"delta_brier":None, "ci95":None,"interval":None,"confidence_level":1-alpha, "n_items":0, "n_records":0}
    arrays = [np.asarray(groups[k], dtype=float) for k in sorted(groups)]
    sums = np.array([x.sum() for x in arrays])
    counts = np.array([len(x) for x in arrays])
    if not counts.all():
        raise ValueError("Empty bootstrap cluster")
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repetitions):
        idx = rng.integers(0, len(arrays), len(arrays))
        estimates.append(float(sums[idx].sum()/counts[idx].sum()))
    interval=[float(x) for x in np.quantile(estimates,[alpha/2,1-alpha/2])]
    return {"delta_brier":float(sums.sum()/counts.sum()), "ci95":interval if alpha==.05 else None,"interval":interval,"confidence_level":1-alpha,
        "n_items":len(arrays), "n_records":int(counts.sum()), "seed":seed, "repetitions":repetitions}

def fit_baselines(items, y, probabilities=None):
    if not len(y):
        raise ValueError("No development labels")
    length = np.array([np.log1p(len(x["question"])) for x in items])
    mean, std = float(length.mean()), max(float(length.std()), 1e-6)
    X = np.column_stack([np.ones(len(y)), (length-mean)/std])
    y = np.asarray(y, dtype=float)
    beta = np.array([math.log((y.sum()+.5)/(len(y)-y.sum()+.5)), 0.])
    for _ in range(80):
        prob = 1/(1+np.exp(-np.clip(X@beta,-30,30)))
        penalty = np.diag([0.,1.])
        gradient = X.T@(prob-y)+penalty@beta
        hessian = X.T@((prob*(1-prob))[:,None]*X)+penalty+np.eye(2)*1e-8
        step = np.linalg.solve(hessian, gradient)
        beta -= np.clip(step,-5,5)
        if np.max(abs(step)) < 1e-8:
            break
    result = {"B0":float(y.mean()), "B1":{"mean_log_length":mean, "std_log_length":std, "beta":beta.tolist()},
        "training_domain":"gsm8k/dev", "B1_strength":"weak_length_only_proxy", "calibration":"none"}
    if probabilities is not None:
        result["B2_cal"] = fit_probability_calibrator(probabilities,y.tolist())
        result["calibration"] = "frozen_sigmoid_B2_on_GSM_dev"
    return result

def baseline_predict(fit, item):
    b1 = fit["B1"]
    x = (np.log1p(len(item["question"]))-b1["mean_log_length"])/b1["std_log_length"]
    z = b1["beta"][0]+b1["beta"][1]*x
    return {"B0":fit["B0"], "B1":float(1/(1+np.exp(-np.clip(z,-30,30))))}

def fit_probability_calibrator(probabilities,y):
    """Fixed ridge sigmoid on standardized logit(B2), fitted on GSM dev only."""
    if len(probabilities)!=len(y) or any(p is None for p in probabilities):
        return {"status":"unavailable","reason":"incomplete_development_logprobs"}
    values=np.asarray(probabilities,dtype=float)
    if not np.isfinite(values).all() or not ((values>=0)&(values<=1)).all():
        raise ValueError("Invalid calibration input")
    if len(set(y))<2:
        return {"status":"constant_single_class","constant":float(np.mean(y))}
    logits=np.log(np.clip(values,1e-6,1-1e-6)/(1-np.clip(values,1e-6,1-1e-6)))
    mean=float(logits.mean());std=max(float(logits.std()),1e-6)
    X=np.column_stack([np.ones(len(y)),(logits-mean)/std])
    yy=np.asarray(y,dtype=float)
    beta=np.array([math.log((yy.sum()+.5)/(len(yy)-yy.sum()+.5)),0.])
    for _ in range(80):
        p=1/(1+np.exp(-np.clip(X@beta,-30,30)))
        penalty=np.diag([0.,1.])
        step=np.linalg.solve(X.T@((p*(1-p))[:,None]*X)+penalty+np.eye(2)*1e-8,
            X.T@(p-yy)+penalty@beta)
        beta-=np.clip(step,-5,5)
        if np.max(abs(step))<1e-8:break
    return {"status":"fitted","mean_logit":mean,"std_logit":std,"beta":beta.tolist(),
        "clip_epsilon":1e-6,"slope_l2":1.,"fit_domain":"gsm8k/dev"}

def apply_probability_calibrator(fit,p):
    if p is None or fit["status"]=="unavailable":return None
    if fit["status"]=="constant_single_class":return fit["constant"]
    value=float(np.clip(p,fit["clip_epsilon"],1-fit["clip_epsilon"]))
    z=(math.log(value/(1-value))-fit["mean_logit"])/fit["std_logit"]
    return float(1/(1+np.exp(-np.clip(fit["beta"][0]+fit["beta"][1]*z,-30,30))))
