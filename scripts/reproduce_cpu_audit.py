"""Reproduce self-audit artifacts and conditional primary results; no gold or inference."""
import argparse,collections,json,sys
from pathlib import Path
from cpu_audit import ROOT,PACK,OUT,read,readlines,sha,check_freeze
from audit_tools.selection import draft
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--integrity-only",action="store_true");args=p.parse_args()
 check_freeze()
 index=read(OUT/"release_index.json")
 for name,expected in index["artifacts"].items():
  target=(OUT/name).resolve()
  if not target.is_relative_to(OUT.resolve()) or sha(target.read_bytes())!=expected:raise ValueError("Audit artifact changed: "+name)
 assert sha((ROOT/"audits/exp001-cpu-v1/manual_self_resolutions.json").read_bytes())==index["manual_resolution_sha256"]
 lock=read(OUT/"annotations.lock.json")
 assert sha((OUT/"annotations.jsonl").read_bytes())==lock["annotations_sha256"]
 cases=readlines(OUT/"packet.jsonl")
 assert len(cases)==567 and all(set(x)=={"case_id","dataset","question","choices","answer_raw"} for x in cases)
 drafts=[draft(x) for x in cases]
 assert drafts==readlines(OUT/"draft_annotations.jsonl"),"Frozen rule drafts cannot reproduce"
 manual={x["case_id"]:x for x in read(ROOT/"audits/exp001-cpu-v1/manual_self_resolutions.json")}
 for row in drafts:
  if row["flags"] or all(e["source"]=="terminal_single_number" for e in row["evidence"]):row["self_cue_check"]=True
  if row["case_id"] in manual:
   r=manual[row["case_id"]];row["initial_draft_selection"]=row["selection"];row["selection"]=r["selection"]
   row["reason"]=r["reason"];row["status"]="manual_self_resolution" if row["selection"] is not None else "self_confirmed_abstention"
   row["reviewer"]=r["reviewer"];row["reviewed_at"]=r["date"];row["reference_answer_seen"]=False
 assert drafts==readlines(OUT/"annotations.jsonl"),"Annotation ledger cannot reproduce"
 assert all(sha((PACK/name).read_bytes())==h for name,h in read(PACK/"index.json")["files"].items())
 if not args.integrity_only:
  sys.path.insert(0,str(ROOT/"src"))
  from dev_eval.stats import paired_bootstrap
  decisions=readlines(OUT/"derived_decisions.jsonl")
  import gzip
  rows=[json.loads(x) for x in gzip.decompress((PACK/"raw.jsonl.gz").read_bytes()).splitlines()]
  answer={(r["model_id"],r["key"]):r for r in rows if r["method"]=="B2"}
  predicted={(r["model_id"],r["key"],r["method"]):r["probability_parsed"] for r in rows}
  labels={k:r["correctness"] for k,r in answer.items()}
  for r in decisions:
   key=(r["model_id"],r["key"])
   assert labels[key]==r["original_y"]
   if not r["resolved"]:assert r["scenario_y"]==r["original_y"]
   labels[key]=r["scenario_y"]
  models=sorted({r["model_id"] for r in rows})
  b0={m:sum(labels[k] for k,r in answer.items() if k[0]==m and r["role"]=="dev")/200 for m in models}
  result=read(OUT/"sensitivity.json")
  assert sum(r["label_changed"] for r in decisions)==result["label_changes"]==47
  for mid,value in b0.items():assert value==result["scenario_fits"][mid]["B0"]
  for target in result["scenario_primary"]:
   method=target["comparison"].split("-")[0];clusters=collections.defaultdict(list)
   for (mid,key),row in answer.items():
    if row["dataset"]=="gsm8k" and row["role"]=="test":
     y=labels[(mid,key)];p=predicted[(mid,key,method)]
     clusters[key].append((p-y)**2-(b0[mid]-y)**2)
   ordinary=paired_bootstrap(clusters,42,2000);family=paired_bootstrap(clusters,42,2000,alpha=.025)
   assert all(ordinary[k]==target[k] for k in ordinary)
   assert family["interval"]==target["familywise_interval"]
 print(json.dumps(dict(status="PASS_SELF_AUDIT_REPRODUCTION",cases=567,resolved=559,unresolved=8,label_changes=47,
  primary_sensitivity_reproduced=not args.integrity_only,new_model_calls=0,independent_confirmation="PENDING",scientific_validation="PENDING",
  interpretation="Conditional partial-label-change scenario only; no whole-test correction claim."),indent=2))
if __name__=="__main__":main()
