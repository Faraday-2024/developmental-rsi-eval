import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path
from .common import atomic_json, canonical, read_json, read_jsonl
from .stats import metrics, paired_bootstrap, fit_baselines, baseline_predict, apply_probability_calibrator

def summarize(run_dir, plots=True):
    path=Path(run_dir)
    meta=read_json(path/"run.json")
    identity=meta["identity"]
    config=identity["config"]
    rows=read_jsonl(path/"raw.jsonl")
    lookup={}
    for row in rows:
        key=(row["model_id"],row["key"],row["method"])
        if key in lookup:
            raise ValueError("Duplicate raw record")
        if row["origin"] != identity["origin"]:
            raise ValueError("Mixed test-double and model records")
        lookup[key]=row
    items=meta["planned_items"]
    models=identity["models"]
    fits={}
    if config.get("protocol_revision")=="EXP-001-v4":
        if (path/"baselines_frozen.json").exists():
            from .baselines import verify
            fits=verify(path,identity,[m["id"] for m in models])
            for model in models:
                dev=sorted([x for x in items if x["role"]=="dev" and x["dataset"]=="gsm8k"],key=lambda x:x["key"])
                data=[lookup[(model["id"],x["key"],"B2")] for x in dev]
                rebuilt=fit_baselines(dev,[r["correctness"] for r in data],[r["probability_parsed"] for r in data])
                if rebuilt!=fits[model["id"]]:raise ValueError("Frozen baselines cannot be reproduced")
    else:
        fits={}
        for model in models:
            model_id=model["id"]
            dev=[x for x in items if x["role"]=="dev" and x["dataset"]=="gsm8k"]
            data=[lookup.get((model_id,x["key"],"B2")) for x in dev]
            if len(dev)==config["samples"]["gsm_dev"] and all(r and r["correctness"] is not None and r["status"]!="infra_error" for r in data):
                fits[model_id]=fit_baselines(dev,[r["correctness"] for r in data])
        if (path/"baselines.json").exists() and read_json(path/"baselines.json") != fits:
            raise ValueError("Recorded baselines cannot be reproduced from the raw development labels")
    budget=read_json(path/"budget.json") if (path/"budget.json").exists() else {}
    result={"origin":identity["origin"],"run_id":path.name,"status":meta["status"],
        "mode":identity["mode"],"config_sha256":identity["config_sha256"],"code_sha256":identity["code_sha256"],
        "groups":[],"pooled_primary_comparisons":[],"cross_model":{},"fits":fits,
        "limitations":["B1 is a weak length-only proxy; this does not establish privileged introspection.",
            "Raw geometric token likelihood is an uncalibrated B2 proxy, not correctness probability.",
            "Public benchmark contamination is unknown. Cross-dataset transfer is protocol-relative.",
            "Smoke results and TEST_DOUBLE records cannot validate scientific hypotheses."]}
    all_values={}
    pooled=defaultdict(lambda:defaultdict(list))
    reps=config["statistics"]["bootstrap_repetitions"]
    seed=config["statistics"]["seed"]
    for model in models:
        model_id=model["id"]
        for dataset,role in sorted({(x["dataset"],x["role"]) for x in items}):
            planned=[x for x in items if x["dataset"]==dataset and x["role"]==role]
            eligible=[]
            values={}
            for item in planned:
                answer=lookup.get((model_id,item["key"],"B2"))
                if not answer or answer["correctness"] is None or answer["status"]=="infra_error":
                    continue
                eligible.append((item,answer))
                pred={}
                for method in ["B2","M1","M2"]:
                    row=lookup.get((model_id,item["key"],method))
                    pred[method]=row.get("probability_parsed") if row and row["status"]!="infra_error" else None
                pred.update(baseline_predict(fits[model_id],item) if model_id in fits else {"B0":None,"B1":None})
                if "B2_cal" in config["methods"]:
                    pred["B2_cal"]=apply_probability_calibrator(fits[model_id]["B2_cal"],pred["B2"]) if model_id in fits else None
                values[item["key"]]=(answer["correctness"],pred)
                all_values[(model_id,item["key"])]=(answer["correctness"],pred)
            group={"model_id":model_id,"dataset":dataset,"role":role,"planned_n":len(planned),
                "answered_n":len(eligible),"answer_coverage":len(eligible)/len(planned),
                "accuracy":sum(a["correctness"] for _,a in eligible)/len(eligible) if eligible else None,
                "answer_status_counts":dict(Counter(a["status"] for _,a in eligible)),
                "methods":{},"comparisons":{}}
            for method in config["methods"]:
                cases=[(y,pred[method]) for y,pred in values.values() if pred[method] is not None]
                out=metrics([y for y,p in cases],[p for y,p in cases])
                out["eligible_n"]=len(values)
                out["coverage"]=len(cases)/len(values) if values else 0.
                out["planned_coverage"]=len(cases)/len(planned)
                method_rows=[lookup.get((model_id,x["key"],method)) for x in planned] if method in ["B2","M1","M2"] else []
                out["failure_types"]=dict(Counter((r.get("error_type") or r["status"]) if r else "not_executed" for r in method_rows if not r or r.get("error_type") or r["status"]=="infra_error"))
                if model_id in fits:
                    filled=[(y,pred[method] if pred[method] is not None else fits[model_id]["B0"]) for y,pred in values.values()]
                    out["B0_fill_sensitivity"]=metrics([y for y,p in filled],[p for y,p in filled])
                group["methods"][method]=out
            for method,base in (config["statistics"].get("primary_comparisons",[["M1","B0"],["M2","B2"]])+([["M2","B2_cal"],["M2","B2"]] if config.get("protocol_revision")=="EXP-001-v4" else [])):
                deltas={}
                filled_deltas={}
                for key,(y,pred) in values.items():
                    if pred[method] is not None and pred[base] is not None:
                        delta=(pred[method]-y)**2-(pred[base]-y)**2
                        deltas[key]=[delta]
                        pooled[(dataset,role,method,base)][key].append(delta)
                    if model_id in fits:
                        left=pred[method] if pred[method] is not None else fits[model_id]["B0"]
                        right=pred[base] if pred[base] is not None else fits[model_id]["B0"]
                        filled_deltas[key]=[(left-y)**2-(right-y)**2]
                comparison=paired_bootstrap(deltas,seed,reps)
                comparison["eligible_n"]=len(values)
                comparison["intersection_coverage"]=len(deltas)/len(values) if values else 0.
                if filled_deltas:
                    comparison["B0_fill_sensitivity"]=paired_bootstrap(filled_deltas,seed,reps)
                group["comparisons"][method+"-"+base]=comparison
            result["groups"].append(group)
    for (dataset,role,method,base),clusters in sorted(pooled.items()):
        entry={"dataset":dataset,"role":role,"comparison":method+"-"+base,**paired_bootstrap(clusters,seed,reps)}
        if config.get("protocol_revision")=="EXP-001-v4":
            primary=dataset=="gsm8k" and role=="test" and [method,base] in config["statistics"]["primary_comparisons"]
            entry["primary"]=primary
            if primary:
                family=paired_bootstrap(clusters,seed,reps,alpha=config["statistics"]["primary_fwer"]/2)
                entry["familywise_interval"]={"confidence_level":.975,"interval":family["interval"],"method":"Bonferroni two primary endpoints"}
        result["pooled_primary_comparisons"].append(entry)
    result["confirmatory_comparisons"]=[x for x in result["pooled_primary_comparisons"] if x.get("primary")]
    result["exploratory_comparisons"]=[x for x in result["pooled_primary_comparisons"] if not x.get("primary")]
    if len(models)==2:
        first,second=[m["id"] for m in models]
        for dataset in sorted({x["dataset"] for x in items if x["role"]=="test"}):
            common=[]
            for item in items:
                if item["role"]!="test" or item["dataset"]!=dataset:
                    continue
                a=all_values.get((first,item["key"]))
                b=all_values.get((second,item["key"]))
                if a is not None and b is not None:
                    common.append((item["key"],a,b))
            discordant=[x for x in common if x[1][0]!=x[2][0]]
            diagnostic={"shared_items":len(common),"discordant_items":len(discordant),"exploratory":True,"alignment":{}}
            for method in ["B0","B1","B2","M1","M2"]:
                contrasts={key:[(a[1][method]-b[1][method])*(a[0]-b[0])] for key,a,b in discordant
                    if a[1][method] is not None and b[1][method] is not None}
                diagnostic["alignment"][method]=paired_bootstrap(contrasts,seed,reps)
                point=diagnostic["alignment"][method]
                point["mean_alignment"]=point.pop("delta_brier")
                adjusted={key:[((a[1][method]-b[1][method])-(a[1]["B0"]-b[1]["B0"]))*(a[0]-b[0])]
                    for key,a,b in discordant if all(v is not None for v in [a[1][method],b[1][method],a[1]["B0"],b[1]["B0"]])}
                adjusted_result=paired_bootstrap(adjusted,seed,reps)
                adjusted_result["mean_alignment"]=adjusted_result.pop("delta_brier")
                diagnostic["alignment"][method]["minus_B0_alignment"]=adjusted_result
            result["cross_model"][dataset]=diagnostic
    costs={}
    attempts=[read_json(p) for p in (path/"attempts").glob("*.json")]
    for method in ["B2","M1","M2"]:
        selected=[r for r in rows if r["method"]==method]
        costs[method]={"calls":len(selected),"dispatch_reservations":sum(a["method"]==method for a in attempts),
            "interrupted_or_unfinished_attempts":sum(a["method"]==method and a["status"] not in ["completed","completed_recovered","failed"] for a in attempts),
            "known_input_tokens":sum(r["input_tokens"] or 0 for r in selected),
            "known_output_tokens":sum(r["output_tokens"] or 0 for r in selected),
            "unknown_token_usage_calls":sum(r["input_tokens"] is None or r["output_tokens"] is None for r in selected),
            "latency_ms":sum(r["latency_ms"] or 0 for r in selected)}
    result["cost"]={"methods":costs,"attempt_accounting":"Reservations precede dispatch; interrupted reservations have unknown dispatch/token usage and are not scientific observations.","supervised_backend_seconds":budget.get("spent_seconds"),
        "supervised_backend_gpu_hours":budget["spent_seconds"]/3600 if "spent_seconds" in budget and identity["origin"]=="REAL_MODEL" else None,
        "study_wall_seconds":meta.get("study_wall_spent_seconds"),"wall_execution_cap_seconds":meta.get("wall_execution_cap_seconds"),
        "gpu_billing_hours":None,"peak_vram_bytes":max([r.get("peak_vram_bytes") or 0 for r in rows],default=0) or None,
        "engine_sessions":meta.get("engine_sessions",[]),"accounting":meta.get("accounting","TEST_DOUBLE")}
    failure_cases=[{k:r.get(k) for k in ["model_id","dataset","key","method","status","error_type","answer_raw","probability_raw"]}
        for r in rows if r.get("error_type") or (r["method"]=="B2" and r.get("correctness")==0)]
    (path/"failure_cases.jsonl").write_text("".join(canonical(x)+"\n" for x in failure_cases[:50]))
    if config.get("protocol_revision")=="EXP-001-v4":
        from .label_audit import export_label_audit
        result["label_audit"]=export_label_audit(path,items,models,lookup,config["seed"])
    atomic_json(path/"summary.json",result)
    with (path/"summary.csv").open("w",newline="") as f:
        fields=["model_id","dataset","role","method","n","coverage","planned_coverage","accuracy","brier","auroc","ece"]
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for group in result["groups"]:
            for method,m in group["methods"].items():
                writer.writerow({**{k:group[k] for k in ["model_id","dataset","role"]},"method":method,
                    **{k:m[k] for k in fields if k in m}})
    if plots:
        draw_reliability(path,result)
    write_report(path,result)
    return result

def draw_reliability(path,result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures=path/"figures"
    figures.mkdir(exist_ok=True)
    for group in result["groups"]:
        if group["role"]=="dev":
            continue
        fig,ax=plt.subplots(figsize=(5,4))
        ax.plot([0,1],[0,1],"--",color="gray")
        for method,m in group["methods"].items():
            bins=[b for b in m["bins"] if b["count"]]
            if bins:
                ax.plot([b["confidence"] for b in bins],[b["accuracy"] for b in bins],"o-",label=method)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="Predicted correctness",ylabel="Observed correctness",
            title=result["origin"]+" / "+group["model_id"].split("/")[-1]+" / "+group["dataset"]+" / "+group["role"])
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        fig.tight_layout()
        name=group["model_id"].split("/")[-1]+"-"+group["dataset"]+"-"+group["role"]
        fig.savefig(figures/(name+".png"),dpi=150)
        plt.close(fig)

def write_report(path,result):
    test=result["mode"]=="full" and result["origin"]=="REAL_MODEL" and result["status"]=="COMPLETED"
    text=["# EXP-001 report: "+result["run_id"],
        "**Origin: "+result["origin"]+"; execution status: "+result["status"]+"; mode: "+result["mode"]+"**",
        "## 1. Actual execution scope",
        "Scientific interpretation is eligible for review." if test else "This run cannot establish scientific results (test double, smoke, or incomplete execution).",
        "## 2. Reuse and adaptation",
        "Custom fixed-correctness adapter. Self-Modeling Eval is read-only reference; E1-E10 and trained P(IK) were not reproduced.",
        "## 3. Data, models, budget, protocol and deviations",
        "Frozen config/code hashes: "+result["config_sha256"]+" / "+result["code_sha256"]+".",
        "B0 and length-only B1 use GSM development labels only; their ARC predictions remain frozen. Any B2 calibrator is fitted only on GSM development data and frozen before test generation. Raw B2 remains separate.",
        "## 4. Accuracy, Brier, AUROC, ECE, coverage, intervals and cost",
        "Full tables: summary.csv / summary.json. Reliability bins (including empty bins), paired-bootstrap intervals, and cost are in summary.json.",
        "| Model | Dataset | Role | Method | N | Coverage | Accuracy | Brier | AUROC | ECE |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    def f(value):
        return "NA" if value is None else f"{value:.5f}"
    for g in result["groups"]:
        for method,m in g["methods"].items():
            text.append("| "+" | ".join([g["model_id"],g["dataset"],g["role"],method,str(m["n"]),f(m["coverage"]),
                f(m["accuracy"]),f(m["brier"]),f(m["auroc"]),f(m["ece"])])+" |")
    text+=["","Primary differences are method minus baseline Brier; negative values favor the self-prediction method."]
    for comparison in result["pooled_primary_comparisons"]:
        text.append("- "+canonical(comparison))
    text+=["","Backend cost: "+canonical(result["cost"]),
        "## 5. Cross-model/task results, failures and alternatives",
        "Paired discordant-item diagnostics: "+canonical(result["cross_model"]),
        "Failure examples are the first 50 failures in recorded order (failure_cases.jsonl). Public contamination and weak difficulty control limit interpretation.",
        "## 6. Hypotheses",
        "No automatic significance or RSI claim is made. Review the registered primary intervals, completeness, and sensitivity results before interpreting RQ1/RQ2; non-significance does not exclude small benefits.",
        "RQ3 remains exploratory with a weak difficulty proxy and two related models. RQ4 compares frozen GSM mappings on ARC; it does not demonstrate unseen knowledge or privileged introspection.",
        "## 7. Reproduction and blockers",
        "python -m dev_eval.report --run-dir "+str(path.resolve()),
        "Raw records: raw.jsonl; frozen run: run.json; budget: budget.json. Missing/failed calls remain explicit. Billing GPU hours are unavailable.",
        "## 8. Next researcher decision",
        "After a complete valid run, inspect probability-format coverage and compare M1 against B0 before extending to another model family.",
        ""]
    formatted=[]
    for line in text:
        if line.startswith("#") or line.startswith("| Model"):
            formatted.append("")
        formatted.append(line)
        if line.startswith("#"):
            formatted.append("")
    (path/"report.md").write_text("\n".join(formatted)+"\n")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-dir",required=True)
    p.add_argument("--no-plots",action="store_true")
    args=p.parse_args()
    result=summarize(args.run_dir,not args.no_plots)
    print("Summary saved",Path(args.run_dir).resolve(),"origin",result["origin"],"status",result["status"])
if __name__=="__main__":
    main()
