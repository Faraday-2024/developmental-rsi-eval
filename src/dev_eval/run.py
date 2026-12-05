import argparse, datetime, math, re, time
from pathlib import Path
from zoneinfo import ZoneInfo
from .backend import WorkerClient, InferenceError
from .common import atomic_json, code_digest, digest, read_json
from .data import load_plan
from .prompts import VERSION, task, prediction, SYSTEM_TASK, SYSTEM_PROBABILITY
from .scoring import probability, score, SCORING_VERSION
from .baselines import freeze, verify
from .store import Store, Budget, BudgetExceeded

def validate_config(config):
    expected_cal={"method":"ridge_sigmoid_logit_B2","slope_l2":1.,"clip_epsilon":1e-6,"training_domain":"gsm8k/dev","arc_refit":False}
    if config.get("calibration")!=expected_cal:
        raise ValueError("Unsupported or mismatched calibration protocol")
    if config["statistics"].get("primary_domain")!="gsm8k" or config["statistics"].get("primary_role")!="test" or config["statistics"].get("primary_pooling")!="question_cluster_all_models":
        raise ValueError("Unsupported primary analysis scope")
    if set(config["generation"])!={"answer_tokens","probability_tokens","max_context_tokens","precision","decoding","batch_size"}:
        raise ValueError("Unknown generation setting")
    if config.get("protocol_revision") != "EXP-001-v4":
        raise ValueError("Unsupported experiment revision")
    if config["statistics"].get("primary_comparisons") != [["M1","B0"],["M2","B0"]]:
        raise ValueError("Primary comparisons must be preregistered")
    if config["statistics"].get("primary_fwer") != .05:
        raise ValueError("Unsupported familywise error level")
    if config.get("quality",{}).get("min_dev_probability_coverage") != .95:
        raise ValueError("Unsupported development quality threshold")
    if config.get("scoring_version") != SCORING_VERSION:
        raise ValueError("Unsupported scoring version")
    if config["prompt_version"] != VERSION or config["generation"]["precision"] != "bfloat16":
        raise ValueError("Unsupported prompt or precision")
    if config["generation"]["decoding"] != "greedy" or config["generation"]["batch_size"] != 1:
        raise ValueError("Only registered greedy batch=1 protocol is implemented")
    if config["methods"] != ["B0","B1","B2","B2_cal","M1","M2"] or config["statistics"]["ece_bins"] != 10:
        raise ValueError("Unsupported methods/ECE definition")
    if any(n <= 0 for n in config["samples"].values()):
        raise ValueError("Sample counts must be positive")
    if config["budget"]["api_cost_limit"] != 0:
        raise ValueError("No API execution path exists")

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

def _generate_items(config, items, gold, assets, models, store, budget, client_factory):
    ordered=sorted(items,key=lambda x:(x["dataset"],x["key"]))
    settings=dict(config["generation"],seed=config["seed"])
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
                        row["attempt_id"]=store.start_attempt(row)
                        started = time.monotonic()
                        try:
                            result = budget.invoke(lambda seconds: client.generate(prompt,cap,method=="B2",seconds),
                                config["budget"]["call_timeout_seconds"])
                            row.update({k:result.get(k) for k in ["input_tokens","output_tokens","latency_ms","peak_vram_bytes","finish_reason"]})
                            if method == "B2":
                                parsed, y, error, detail = score(item,result["text"],gold[item["key"]],return_details=True)
                                row["answer_parse_details"] = detail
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
                        except BudgetExceeded:
                            store.finish_attempt(row["attempt_id"],"budget_stop_unknown_dispatch",row)
                            raise
                        except Exception as exc:
                            row.update(status="infra_error",error_type=type(exc).__name__+": "+str(exc),
                                latency_ms=1000*(time.monotonic()-started))
                            store.append(row)
                            store.finish_attempt(row["attempt_id"],"failed",row)
                            raise InferenceError(row["error_type"]) from exc
                        except BaseException:
                            store.finish_attempt(row["attempt_id"],"interrupted_unknown_dispatch",row)
                            raise
                        store.append(row)
                        store.finish_attempt(row["attempt_id"],"completed",row)
            finally:
                client.close()


def execute(config,items,gold,assets,models,mode,store,budget,client_factory=WorkerClient):
    """All-model development, immutable baseline checkpoint, then held-out tests."""
    if mode=="full":
        dev=[x for x in items if x["role"]=="dev"]
        test=[x for x in items if x["role"]=="test"]
        if len(dev)+len(test)!=len(items):
            raise ValueError("Formal items must be development or test")
        if any(r["role"]=="test" for r in store.records.values()) and not (store.path/"baselines_frozen.json").exists():
            raise ValueError("Existing test output without a frozen development checkpoint")
        store.update(phase="DEVELOPMENT")
        _generate_items(config,dev,gold,assets,models,store,budget,client_factory)
        minimum=config.get("quality",{}).get("min_dev_probability_coverage",.95)
        for model in models:
            for method in ["M1","M2"]:
                valid=sum(store.records[(model["id"],x["key"],method)]["probability_parsed"] is not None for x in dev)
                if valid/len(dev)<minimum:
                    raise ValueError("Development probability coverage below frozen interface threshold")
        freeze(config,dev,models,store)
        store.update(phase="TEST")
        verify(store.path,store.meta["identity"],[m["id"] for m in models])
        _generate_items(config,test,gold,assets,models,store,budget,client_factory)
        verify(store.path,store.meta["identity"],[m["id"] for m in models])
    else:
        if any(x["role"]!="smoke" for x in items):
            raise ValueError("Smoke items only")
        _generate_items(config,items,gold,assets,models,store,budget,client_factory)
    store.update(status="COMPLETED",phase="COMPLETED",
        model_execution="REAL_MODEL" if store.meta["identity"]["origin"]=="REAL_MODEL" else "TEST_DOUBLE")


def _execute_payload(payload,deadline):
    root=Path(payload["root"]);config=payload["config"];path=Path(payload["path"])
    with Store(path,payload["identity"],payload["recover_lock"]) as store:
        store.update(planned_items=payload["items"],phase="PREFLIGHT",
            accounting="Backend timing plus independent cumulative whole-run wall supervisor; provider billing idle time unknown")
        try:
            store.update(hardware=preflight(payload["models"]))
            budget=Budget(path/"budget.json",config["budget"][payload["mode"]+"_seconds"],deadline=deadline)
            execute(config,payload["items"],payload["gold"],read_json(root/"manifests/preparation.json"),
                payload["models"],payload["mode"],store,budget)
        except BudgetExceeded:
            store.update(status="BUDGET_STOP");raise
        except KeyboardInterrupt:
            store.update(status="INTERRUPTED");raise
        except BaseException as exc:
            store.update(status="FAILED",error_type=type(exc).__name__,error=str(exc));raise

def main():
    from .governance import authorize,file_hash
    from .supervision import WallBudget,supervised
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--plan",required=True)
    p.add_argument("--mode",choices=["smoke","full"],required=True)
    p.add_argument("--run-id",required=True)
    p.add_argument("--root",default=".")
    p.add_argument("--model",action="append")
    p.add_argument("--review-file",required=True)
    p.add_argument("--approval-file",required=True)
    p.add_argument("--recover-lock",action="store_true")
    p.add_argument("--check-only",action="store_true")
    args=p.parse_args()
    root=Path(args.root).resolve()
    config=read_json(args.config);validate_config(config)
    items,plan=load_plan(args.plan,config)
    gold=read_json(Path(args.plan)/"private/gold.json")
    if digest(gold)!=plan["gold_sha256"]:
        raise ValueError("Scorer-only labels changed")
    models=[m for m in config["models"] if not args.model or m["id"] in args.model]
    if not models or (args.model and set(args.model)-{m["id"] for m in models}):
        raise ValueError("Unknown model selection")
    if args.mode=="full" and args.model:
        raise ValueError("Formal comparison uses both registered models")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}",args.run_id):
        raise ValueError("Invalid run_id")
    reviewed,review_hash=authorize(config,plan,args.mode,models,args.review_file,args.approval_file,root,args.run_id)
    if args.check_only:
        print("Review/approval binding verified; no CUDA preflight or model execution.")
        return
    selected=[x for x in items if (x["role"]=="smoke")==(args.mode=="smoke")]
    identity={"config":config,"config_sha256":digest(config),"public_sha256":plan["public_sha256"],
        "gold_sha256":plan["gold_sha256"],"code_sha256":code_digest(),"mode":args.mode,"models":models,
        "origin":"REAL_MODEL","review_manifest_sha256":review_hash,
        "approval_sha256":file_hash(args.approval_file),"study_id":reviewed["study_id"]}
    path=root/"results"/config["experiment_id"]/args.run_id
    if (path/"run.json").exists() and read_json(path/"run.json")["identity"]!=identity:
        raise ValueError("Resume identity mismatch before model launch")
    payload=dict(root=str(root),path=str(path),config=config,items=selected,gold=gold,models=models,
        identity=identity,mode=args.mode,recover_lock=args.recover_lock)
    ledger=root/"results/_study_budgets"/reviewed["study_id"]/"wall_budget.json"
    lease=WallBudget(ledger,reviewed["budget_seconds"],reviewed["study_id"],args.recover_lock)
    failure=None
    try:
        supervised(_execute_payload,payload,lease)
    except BudgetExceeded as exc:
        failure=exc;status="BUDGET_STOP"
    except KeyboardInterrupt as exc:
        failure=exc;status="INTERRUPTED"
    except BaseException as exc:
        failure=exc;status="FAILED"
    finally:
        meta_path=path/"run.json"
        if meta_path.exists():
            meta=read_json(meta_path)
            meta.update(study_wall_spent_seconds=lease.state["spent_seconds"],
                study_wall_budget_path=str(ledger),wall_execution_cap_seconds=reviewed["budget_seconds"])
            if failure is not None:meta.update(status=status,error=str(failure))
            atomic_json(meta_path,meta)
        lock=path/"active.lock"
        if lock.exists() and read_json(lock)["pid"]==getattr(lease,"runner_pid",None):
            try:__import__("os").kill(read_json(lock)["pid"],0)
            except ProcessLookupError:lock.unlink()
    if failure is not None:raise failure
    print("Run saved:",path)

if __name__=="__main__":
    main()
