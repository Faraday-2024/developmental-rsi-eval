"""Development-only admission check for a future informative crossover.

Does not dispatch inference or inspect final-task scores. Existing frozen runs
are not changed. A pass is necessary, not proof of functional or RSI improvement.
"""
import argparse,json,hashlib
from pathlib import Path

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

def assess(frozen,episodes,manifest):
    old=frozen["initial"];new=frozen["evolved"]
    dev=set(manifest["splits"]["evolve"])
    checked=[ep for ep in episodes if ep["task_id"] in dev]
    errors=[{"task_id":ep["task_id"],"status":value["status"],"error":value.get("error")}
            for ep in checked for k,value in ep.items() if k.startswith("grade_") and value["status"]!="OK"]
    differences={key:digest(old[key])!=digest(new[key]) for key in ("propose","select")}
    issues=[]
    if not all(differences.values()):
        issues.append("two-factor crossover requires distinct P and S interventions; no-op is not an evolved control")
    if errors:
        issues.append("development code/executor compatibility unresolved; inspect operational rejection causes")
    if not checked:
        issues.append("development execution evidence absent")
    if frozen.get("development_scores") and all(x>=0.999999 for x in frozen["development_scores"].values() if x>=0):
        issues.append("development editor objective saturated; no useful development discrimination")
    return {"status":"REVISE" if issues else "PASS_NECESSARY_DEVELOPMENT_GATES",
        "uses_final_scores":False,"component_differences":differences,
        "development_episodes":len(checked),"development_execution_rejections":errors,
        "issues":issues,"grants_execution":False,"program_difference_is_not_proof_of_functional_difference":True}

def main():
    p=argparse.ArgumentParser();p.add_argument("--run-dir",required=True);p.add_argument("--manifest",required=True)
    a=p.parse_args();root=Path(a.run_dir)
    read=lambda p:json.loads(Path(p).read_text(encoding="utf-8"))
    out=assess(read(root/"frozen_editors.json"),read(root/"episodes.json"),read(a.manifest))
    (root/"next_stage_readiness.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2))
    return 2 if out["status"]=="REVISE" else 0

if __name__=="__main__": raise SystemExit(main())
