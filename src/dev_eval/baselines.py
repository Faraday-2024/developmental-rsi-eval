"""Frozen, reproducible development-only baselines and calibrator."""
from .common import atomic_json,digest,read_json
from .stats import fit_baselines

def fit_all(config,items,models,store):
    dev=sorted([x for x in items if x["role"]=="dev" and x["dataset"]=="gsm8k"],key=lambda x:x["key"])
    if len(dev)!=config["samples"]["gsm_dev"]:
        raise ValueError("Development item count mismatch")
    result={}
    for model in models:
        rows=[store.records.get((model["id"],x["key"],"B2")) for x in dev]
        if any(r is None or r["correctness"] is None or r["status"]=="infra_error" for r in rows):
            raise ValueError("Development labels are incomplete")
        result[model["id"]]=fit_baselines(dev,[r["correctness"] for r in rows],
            [r["probability_parsed"] for r in rows])
    return result

def freeze(config,items,models,store):
    fits=fit_all(config,items,models,store)
    checkpoint={"identity_sha256":digest(store.meta["identity"]),"fits_sha256":digest(fits),
        "model_ids":[m["id"] for m in models],
        "development_keys_sha256":digest(sorted(x["key"] for x in items if x["role"]=="dev")),
        "phase":"ALL_DEVELOPMENT_COMPLETE_BEFORE_ANY_TEST"}
    path=store.path/"baselines.json";check=store.path/"baselines_frozen.json"
    if check.exists():
        if read_json(check)!=checkpoint or read_json(path)!=fits:
            raise ValueError("Frozen baseline/calibration checkpoint changed")
    else:
        if any(r["role"]=="test" for r in store.records.values()):
            raise ValueError("Cannot freeze baselines after test generation")
        atomic_json(path,fits);atomic_json(check,checkpoint)
    verify(store.path,store.meta["identity"],[m["id"] for m in models])
    return fits

def verify(path,identity,model_ids):
    checkpoint=read_json(path/"baselines_frozen.json")
    fits=read_json(path/"baselines.json")
    if checkpoint["identity_sha256"]!=digest(identity) or checkpoint["fits_sha256"]!=digest(fits):
        raise ValueError("Frozen baseline checkpoint integrity failure")
    if checkpoint["model_ids"]!=model_ids or set(fits)!=set(model_ids):
        raise ValueError("Not all models have frozen baselines")
    return fits
