"""CPU-only counterfactual replay; never overwrites original records."""
import json
import re
import hashlib
from pathlib import Path
from rsi_mechanism.core import sha, write_json
from rsi_development_v2b.executor import grade, Unsupported
from .adapter import extract


def audit(root):
    root=Path(root);read=lambda n:json.loads((root/n).read_text(encoding="utf-8"))
    previous=root/"results/RSI-MECH-FEAS-v1/development-v2b"
    private=read("cache/rsi-mechanism/private_development-v2b.json")
    manifest=read("manifests/rsi-development-v2b.json")
    if sha(private)!=manifest["private_sha256"]:raise ValueError("private material changed")
    episodes=json.loads((previous/"episodes.json").read_text(encoding="utf-8"))
    pool=json.loads((previous/"candidate_pool.json").read_text(encoding="utf-8"))
    rows=[]
    for episode in episodes:
        task=private["tasks"][episode["task_id"]]
        try:
            adapted=extract(episode["source"],task["entry_point"])
            after=grade(adapted["source"],task,"strong")
            status="ACCEPTED_FUNCTION_ARTIFACT"
        except (SyntaxError,Unsupported) as exc:
            adapted={"source":episode["source"],"changed":False,"function_ast_unchanged":False,"error":str(exc)}
            after=episode["grade_strong"];status="ADAPTER_REJECTED"
        rows.append(dict(episode_key=episode["key"],target_hash=episode["target_hash"],task_id=episode["task_id"],
                         original_source_sha256=hashlib.sha256(episode["source"].encode()).hexdigest(),
                         original_grade=episode["grade_strong"],adapted_grade=after,adapter_status=status,artifact=adapted))
    scores={};instructions={}
    for name,candidate in pool.items():
        relevant=[r for r in rows if r["target_hash"]==candidate["program_hash"]]
        values=[r["adapted_grade"] for r in relevant]
        scores[name]={"task_pass_rate":sum(v["pass"] for v in values)/len(values),
                      "mean_test_fraction":sum(v.get("passed_tests",0)/v["total_tests"] if v.get("total_tests") else 0 for v in values)/len(values),
                      "adapter_changed_episodes":sum(r["artifact"]["changed"] for r in relevant)}
        text=" ".join(candidate["program"].values())
        symbols=[t["entry_point"] for t in private["tasks"].values() if len(t["entry_point"])>=4]
        instructions[name]={"literal_development_function_references":sorted({n for n in symbols if re.search(r"\b"+re.escape(n)+r"\b",text)}),
                            "heuristic_only_not_semantic_proof":True}
    runtime=[r["episode_key"] for r in rows if r["adapted_grade"]["status"]=="WRONG_RUNTIME"]
    result=dict(scope="CPU_COUNTERFACTUAL_DEVELOPMENT_REPLAY_NOT_NEW_MODEL_OR_RETROACTIVE_LABELS",
                input_episodes_sha256=hashlib.sha256((previous/"episodes.json").read_bytes()).hexdigest(),
                private_sha256=sha(private),rows=rows,scores=scores,instruction_audit=instructions,
                repair_cases=sorted(runtime),model_calls=0,old_selector_decisions_unchanged=True,
                generalization_or_rsi_established=False)
    write_json(root/"results/RSI-MECH-FEAS-v1/repair-v3/cpu_audit.json",result)
    return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--root",default=".")
    result=audit(p.parse_args().root)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))
