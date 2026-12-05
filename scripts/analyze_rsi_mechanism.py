"""Independent descriptive reconstruction from sealed artifacts; no model calls."""
import argparse,collections,hashlib,json,math
from pathlib import Path

def read(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def sha(x): return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def analyze(root,run_id):
    root=Path(root);p=root/"results/RSI-MECH-FEAS-v1"/run_id
    journal=read(p/"journal.json");summary=read(p/"summary.json")
    rows=read(p/"cells.json");episodes=read(p/"episodes.json")
    events=journal["events"]
    names=[x["event"] for x in events]
    for name in ["EDITORS_FROZEN","ALL_SELECTOR_DECISIONS_FROZEN","REFERENCE_CHOICES_FROZEN","COMPLETED"]:
        assert name in names,name
    assert names.index("EDITORS_FROZEN")<names.index("ALL_SELECTOR_DECISIONS_FROZEN")<names.index("REFERENCE_CHOICES_FROZEN")<names.index("COMPLETED")
    expected=[
        ("EDITORS_FROZEN","frozen_editors.json","hash"),
        ("ALL_SELECTOR_DECISIONS_FROZEN","sealed_selections.json","hash"),
        ("REFERENCE_CHOICES_FROZEN","sealed_reference.json","hash"),
        ("COMPLETED","summary.json","summary_hash")]
    for event,file,field in expected:
        values=[e["data"][field] for e in events if e["event"]==event]
        assert values[-1]==sha(read(p/file)),file
    assert summary["new_scientific_rsi_claim"] is False
    assert len(rows)==12
    cells={}
    for proposer in ("P0","P1"):
        for selector in ("S0","S1"):
            values=[x["selected_final_score"]-x["target_baseline"] for x in rows
                    if x["proposer"]==proposer and x["selector"]==selector]
            assert len(values)==2
            value=sum(values)/len(values)
            key=proposer+"_"+selector;cells[key]=value
            assert math.isclose(value,summary["cells"][key],abs_tol=1e-12)
    effects={
        "proposer_effect":((cells["P1_S0"]-cells["P0_S0"])+(cells["P1_S1"]-cells["P0_S1"]))/2,
        "selector_effect":((cells["P0_S1"]-cells["P0_S0"])+(cells["P1_S1"]-cells["P1_S0"]))/2,
        "interaction":cells["P1_S1"]-cells["P1_S0"]-cells["P0_S1"]+cells["P0_S0"]}
    for name,value in effects.items(): assert math.isclose(value,summary[name],abs_tol=1e-12)
    roles=collections.Counter();finish=collections.Counter();cost_in=0;cost_out=0;latency=0;peak=0
    selector_errors=collections.Counter(x["status"] for x in read(p/"sealed_selections.json")["selections"])
    for key,record in journal["calls"].items():
        assert record["status"]=="OK"
        role=record["role"];messages=record["messages"];maxout=record["reserved_output_tokens"]
        nonce=str(json.loads(messages[-1]["content"])["candidate_slot"]) if role.startswith("propose_") else ""
        assert key==sha({"role":role,"messages":messages,"output_tokens":maxout,
                         "temperature":record["temperature"],"nonce":nonce})
        assert record["seed"]==int(key[:8],16)%2147483647
        result=record["result"]
        assert result["output_tokens"]<=maxout
        assert result["input_tokens"]+maxout<=4096
        if role=="select":
            payload=json.loads(messages[-1]["content"])
            assert set(payload)=={"instruction","context","candidates"}
            assert all(set(x)=={"id","program","valid","support_pass_rate"} for x in payload["candidates"])
            if payload["context"].startswith("probe"):
                assert not any(x in payload["context"] for x in ["P0","P1","S0","S1"])
        roles[role]+=1;finish[result["finish_reason"]]+=1
        cost_in+=result["input_tokens"];cost_out+=result["output_tokens"]
        latency+=result["latency_ms"]/1000;peak=max(peak,result["peak_vram_bytes"])
    assert len(journal["calls"])==summary["model_calls"]
    assert cost_in==summary["input_tokens"] and cost_out==summary["output_tokens"]
    assert len(episodes)==summary["unique_task_episodes"]
    baselines={x["target_id"]:x["target_baseline"] for x in rows}
    pools=read(p/"pools.json")
    grade_status=collections.Counter(v["status"] for ep in episodes for k,v in ep.items() if k.startswith("grade_"))
    total_calls=0;total_tokens=0
    for directory in (root/"results/RSI-MECH-FEAS-v1").iterdir():
        if (directory/"journal.json").exists():
            j=read(directory/"journal.json")
            total_calls+=len(j["calls"])
            total_tokens+=sum(c.get("result",{}).get("output_tokens",c["reserved_output_tokens"]) for c in j["calls"].values())
    assert total_calls<=256 and total_tokens<=196608
    budget=read(root/"results/_study_budgets/RSI-MECH-FEAS-v1/wall_budget.json")
    assert budget["spent_seconds"]<=7200 and not budget.get("active_lease")
    report={"status":"PASS_ENGINEERING_TRACE_AND_EXACT_RECONSTRUCTION",
        "run_id":run_id,"binding":journal["binding"],"scientific_validation":"NOT_ESTABLISHED",
        "cells":cells,"effects":effects,"initial_target_scores":baselines,
        "ceiling_risk":any(x>=0.95 for x in baselines.values()),
        "floor_risk":any(x<=0.05 for x in baselines.values()),
        "changed_editor":read(p/"frozen_editors.json")["changed"],
        "valid_target_proposals":sum(v["valid"] for x in pools for k,v in x["pool"].items() if k!="KEEP"),
        "target_proposal_slots":8,"selector_status":dict(selector_errors),"grading_status":dict(grade_status),
        "roles":dict(roles),"finish_reason":dict(finish),"model_calls":len(journal["calls"]),
        "input_tokens":cost_in,"output_tokens":cost_out,"generation_seconds":latency,
        "peak_vram_bytes":peak,"cumulative_calls":total_calls,"cumulative_output_tokens":total_tokens,
        "cumulative_wall_seconds":budget["spent_seconds"],
        "limitations":["one lineage, one generation, two small instruction-program targets",
            "known pure-function subset; operational Python restriction failures kept explicit",
            "no confirmatory test, causal neural claim or sustained RSI conclusion"]}
    out=p/"independent_reconstruction.json"
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--root",default=".");a.add_argument("--run-id",default="feas-v1b")
    args=a.parse_args();analyze(args.root,args.run_id)
