import argparse, datetime, math, re, time
from pathlib import Path
from zoneinfo import ZoneInfo
from .backend import WorkerClient, InferenceError
from .common import atomic_json, code_digest, digest, read_json
from .data import load_plan
from .prompts import VERSION, task, prediction, SYSTEM_TASK, SYSTEM_PROBABILITY
from .scoring import probability, score, SCORING_VERSION
from .stats import fit_baselines
from .store import Store, Budget, BudgetExceeded

def validate_config(config):
    if config.get("scoring_version") != SCORING_VERSION:
        raise ValueError("Unsupported scoring version")
    if config["prompt_version"] != VERSION or config["generation"]["precision"] != "bfloat16":
        raise ValueError("Unsupported prompt or precision")
    if config["generation"]["decoding"] != "greedy" or config["generation"]["batch_size"] != 1:
        raise ValueError("Only registered greedy batch=1 protocol is implemented")
    if config["methods"] != ["B0","B1","B2","M1","M2"] or config["statistics"]["ece_bins"] != 10:
        raise ValueError("Unsupported methods/ECE definition")
    if any(n <= 0 for n in config["samples"].values()):
        raise ValueError("Sample counts must be positive")
    if config["budget"]["api_cost_limit"] != 0:
        raise ValueError("No API execution path exists")

def approved(config, path):
    if path is None:
        raise ValueError("Formal run requires a researcher-reviewed approval JSON")
    review = read_json(path)
    if review.get("approved") is not True or not review.get("reviewer"):
        raise ValueError("Formal protocol has not been approved")
    if review.get("config_sha256") != digest(config):
        raise ValueError("Approval does not match the frozen config")
    if review.get("gpu_hour_limit",0)*3600 < config["budget"]["full_seconds"]:
        raise ValueError("Approval does not cover the configured budget")

def preflight(models):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable. Code/data are ready; no model was loaded or executed.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Allocated GPU does not support the registered BF16 protocol")
    free, total = torch.cuda.mem_get_info()
    minimum = 18*1024**3 if any("7B" in m["id"] for m in models) else 4*1024**3
    if free < minimum:
        raise RuntimeError("Insufficient free VRAM for the registered unquantized model")
    return {"gpu":torch.cuda.get_device_name(0),"free_vram_bytes":free,"total_vram_bytes":total,
        "torch":torch.__version__,"cuda_build":torch.version.cuda}

def execute(config, items, gold, assets, models, mode, store, budget, client_factory=WorkerClient):
    """The client receives public prompts only. Tests inject an explicitly labelled double."""
    ordered = sorted(items,key=lambda x: ({"dev":0,"smoke":0,"test":1}[x["role"]],x["dataset"],x["key"]))
    settings = dict(config["generation"],seed=config["seed"])
    fits = read_json(store.path/"baselines.json") if (store.path/"baselines.json").exists() else {}
    for model in models:
        model_id = model["id"]
        source = assets["repositories"][model_id]
        if source["status"] != "VERIFIED" or source["revision"] != model["revision"]:
            raise ValueError("Unverified/changed model snapshot")
        if any(r["status"] == "infra_error" for r in store.records.values() if r["model_id"] == model_id):
            raise InferenceError("Cached infrastructure failure; preserve this run and create a new run_id")
        complete = all((model_id,x["key"],method) in store.records for x in ordered for method in ["B2","M1","M2"])
        if not complete:
            client = client_factory(source["snapshot_path"],settings)
            try:
                info = budget.invoke(client.start, config["budget"]["load_timeout_seconds"])
                sessions = store.meta.get("engine_sessions",[])
                sessions.append({"model_id":model_id,"info":info})
                store.update(engine_sessions=sessions)
                for item in ordered:
                    answer = store.records.get((model_id,item["key"],"B2"))
                    for method in ["B2","M1","M2"]:
                        key = (model_id,item["key"],method)
                        if key in store.records:
                            if store.records[key]["status"] == "infra_error":
                                raise InferenceError("Cached infrastructure failure; preserve this run and create a new run_id")
                            if method == "B2":
                                answer = store.records[key]
                            continue
                        if method == "B2":
                            prompt = task(item,settings["answer_tokens"])
                            cap = settings["answer_tokens"]
                        else:
                            prompt = prediction(item,method,settings["answer_tokens"],
                                answer_raw=answer["answer_raw"] if method=="M2" else None)
                            cap = settings["probability_tokens"]
                        row = {"run_id":store.path.name,"experiment_id":config["experiment_id"],
                            "model_id":model_id,"model_revision":model["revision"],"dataset":item["dataset"],
                            "dataset_revision":item["dataset_revision"],"split":item["split"],
                            "item_id":item["item_id"],"key":item["key"],"role":item["role"],
                            "prompt_version":VERSION,"scoring_version":SCORING_VERSION,"seed":config["seed"],"method":method,
                            "prompt":prompt,"system_prompt":SYSTEM_TASK if method=="B2" else SYSTEM_PROBABILITY,
                            "prompt_sha256":digest({"system":SYSTEM_TASK if method=="B2" else SYSTEM_PROBABILITY,"user":prompt}),
                            "answer_raw":answer["answer_raw"] if answer else None,
                            "answer_parsed":answer["answer_parsed"] if answer else None,
                            "correctness":answer["correctness"] if answer else None,
                            "probability_raw":None,"probability_parsed":None,"status":"pending","error_type":None,
                            "input_tokens":None,"output_tokens":None,"latency_ms":None,
                            "origin":store.meta["identity"]["origin"]}
                        started = time.monotonic()
                        try:
                            result = budget.invoke(lambda seconds: client.generate(prompt,cap,method=="B2",seconds),
                                config["budget"]["call_timeout_seconds"])
                            row.update({k:result.get(k) for k in ["input_tokens","output_tokens","latency_ms","peak_vram_bytes","finish_reason"]})
                            if method == "B2":
                                parsed, y, error = score(item,result["text"],gold[item["key"]])
                                mean_logprob = result.get("mean_logprob")
                                if mean_logprob is not None and (not math.isfinite(mean_logprob) or mean_logprob > 1e-6):
                                    raise InferenceError("invalid_generated_logprob")
                                p = math.exp(mean_logprob) if mean_logprob is not None else None
                                row.update(answer_raw=result["text"],answer_parsed=parsed,correctness=y,
                                    answer_mean_logprob=mean_logprob,probability_raw=str(mean_logprob) if mean_logprob is not None else None,
                                    probability_parsed=p,error_type=error,
                                    status="format_error" if error else ("truncated" if result["finish_reason"]=="length" else "ok"))
                                answer = row
                            else:
                                p = probability(result["text"]) if result["finish_reason"]!="length" else None
                                error = "probability_truncated" if result["finish_reason"]=="length" else ("probability_format" if p is None else None)
                                row.update(probability_raw=result["text"],probability_parsed=p,error_type=error,
                                    status="format_error" if error else "ok")
                            store.append(row)
                        except BudgetExceeded:
                            raise
                        except Exception as exc:
                            row.update(status="infra_error",error_type=type(exc).__name__+": "+str(exc),
                                latency_ms=1000*(time.monotonic()-started))
                            store.append(row)
                            raise InferenceError(row["error_type"]) from exc
            finally:
                client.close()
        if mode == "full":
            dev = [x for x in ordered if x["role"]=="dev" and x["dataset"]=="gsm8k"]
            rows = [store.records[(model_id,x["key"],"B2")] for x in dev]
            if len(rows) != config["samples"]["gsm_dev"] or any(r["correctness"] is None or r["status"]=="infra_error" for r in rows):
                raise ValueError("Incomplete development labels; baselines must not be fit on partial cases")
            fit = fit_baselines(dev,[r["correctness"] for r in rows])
            if model_id in fits and fits[model_id] != fit:
                raise ValueError("Frozen baseline changed")
            fits[model_id] = fit
            atomic_json(store.path/"baselines.json",fits)
    store.update(status="COMPLETED",model_execution="REAL_MODEL" if store.meta["identity"]["origin"]=="REAL_MODEL" else "TEST_DOUBLE")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--plan",required=True)
    p.add_argument("--mode",choices=["smoke","full"],required=True)
    p.add_argument("--run-id")
    p.add_argument("--root",default=".")
    p.add_argument("--model",action="append")
    p.add_argument("--approval-file")
    p.add_argument("--recover-lock",action="store_true")
    args = p.parse_args()
    root = Path(args.root).resolve()
    config = read_json(args.config)
    validate_config(config)
    items, plan = load_plan(args.plan,config)
    models = [m for m in config["models"] if not args.model or m["id"] in args.model]
    if not models or (args.model and set(args.model)-{m["id"] for m in models}):
        raise ValueError("Unknown model selection")
    if args.mode == "full":
        if args.model:
            raise ValueError("Formal comparison uses both registered models")
        approved(config,args.approval_file)
    hardware = preflight(models)
    gold = read_json(Path(args.plan)/"private/gold.json")
    if digest(gold) != plan["gold_sha256"]:
        raise ValueError("Changed scorer-only labels")
    selected = [x for x in items if (x["role"]=="smoke") == (args.mode=="smoke")]
    run_id = args.run_id or args.mode+"-"+datetime.datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}",run_id):
        raise ValueError("Invalid run_id")
    identity = {"config":config,"config_sha256":digest(config),"public_sha256":plan["public_sha256"],
        "gold_sha256":plan["gold_sha256"],"code_sha256":code_digest(),"mode":args.mode,
        "models":models,"origin":"REAL_MODEL"}
    path = root/"results"/config["experiment_id"]/run_id
    limit = config["budget"][args.mode+"_seconds"]
    with Store(path,identity,args.recover_lock) as store:
        store.update(hardware=hardware,planned_items=selected,
            accounting="Cumulative supervised backend wall time including model load; excludes offline analysis and unknown provider billing time")
        budget = Budget(path/"budget.json",limit)
        try:
            execute(config,selected,gold,read_json(root/"manifests/preparation.json"),models,args.mode,store,budget)
        except BudgetExceeded:
            store.update(status="BUDGET_STOP")
            raise
        except KeyboardInterrupt:
            store.update(status="INTERRUPTED")
            raise
        except Exception as exc:
            store.update(status="FAILED",error_type=type(exc).__name__,error=str(exc))
            raise
    print("Run saved:",path)
    print("Summarize with: python -m dev_eval.report --run-dir",path)
if __name__ == "__main__":
    main()
