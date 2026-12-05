"""Conditional partial-label-change sensitivity, not independently corrected performance."""
import argparse,collections,decimal,sys
from pathlib import Path
from cpu_audit import ROOT,PACK,OUT,read,readlines,raw,dump,lines,sha,check_freeze
sys.path.insert(0,str(ROOT/"src"))
from dev_eval.common import digest
from dev_eval.stats import fit_baselines,baseline_predict,apply_probability_calibrator,metrics,paired_bootstrap
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--gold",required=True);a=p.parse_args()
 check_freeze();lock=read(OUT/"annotations.lock.json")
 assert sha((OUT/"annotations.jsonl").read_bytes())==lock["annotations_sha256"]
 assert sha((OUT/"packet.jsonl").read_bytes())==lock["packet_sha256"]
 gold=read(a.gold);meta=read(PACK/"run.json")
 assert digest(gold)==meta["identity"]["gold_sha256"],"Wrong scorer reference"
 rows=raw();lookup={(r["model_id"],r["key"],r["method"]):r for r in rows}
 answers={(r["model_id"],r["key"]):r for r in rows if r["method"]=="B2"}
 join=read(OUT/"private/join.json");annotations=readlines(OUT/"annotations.jsonl")
 items={x["key"]:x for x in meta["planned_items"]};models=[x["id"] for x in meta["identity"]["models"]]
 revised={key:r["correctness"] for key,r in answers.items()};reviews=[]
 for ann in annotations:
  identity=join[ann["case_id"]];key=(identity["model_id"],identity["key"]);original=answers[key];selected=ann["selection"];item=items[key[1]]
  if selected is None:y=original["correctness"]
  elif item["dataset"]=="gsm8k":y=int(decimal.Decimal(selected)==decimal.Decimal(gold[key[1]]))
  else:y=int(selected==gold[key[1]])
  revised[key]=y
  cohort="development" if identity["role"]=="dev" else ("test_random" if identity["random_sample"] else "test_extra_flagged")
  reviews.append(dict(case_id=ann["case_id"],model_id=key[0],key=key[1],dataset=item["dataset"],role=identity["role"],cohort=cohort,
   original_selection=original["answer_parsed"],self_audit_selection=selected,annotation_status=ann["status"],
   original_y=original["correctness"],scenario_y=y,resolved=selected is not None,label_changed=y!=original["correctness"],
   selection_changed=selected!=original["answer_parsed"],reference_lookup_after_annotation_lock=True))
 fits={}
 for mid in models:
  dev=sorted([x for x in items.values() if x["role"]=="dev"],key=lambda x:x["key"])
  assert len(dev)==200
  fits[mid]=fit_baselines(dev,[revised[(mid,x["key"])] for x in dev],[lookup[(mid,x["key"],"B2")]["probability_parsed"] for x in dev])
 values={}
 for (mid,key),row in answers.items():
  pred={method:lookup[(mid,key,method)]["probability_parsed"] for method in ["B2","M1","M2"]}
  pred.update(baseline_predict(fits[mid],items[key]))
  pred["B2_cal"]=apply_probability_calibrator(fits[mid]["B2_cal"],pred["B2"])
  values[(mid,key)]=(revised[(mid,key)],pred)
 groups=[]
 for mid in models:
  for domain,role in [("gsm8k","dev"),("gsm8k","test"),("arc","test")]:
   chosen=[(y,p) for (m,k),(y,p) in values.items() if m==mid and items[k]["dataset"]==domain and items[k]["role"]==role]
   groups.append(dict(model_id=mid,dataset=domain,role=role,n=len(chosen),methods={method:metrics([y for y,p in chosen if p[method] is not None],[p[method] for y,p in chosen if p[method] is not None]) for method in ["B0","B1","B2","B2_cal","M1","M2"]}))
 primary=[]
 for method in ["M1","M2"]:
  clusters=collections.defaultdict(list)
  for (mid,key),(y,pred) in values.items():
   if items[key]["dataset"]=="gsm8k" and items[key]["role"]=="test" and pred[method] is not None:
    clusters[key].append((pred[method]-y)**2-(pred["B0"]-y)**2)
  primary.append(dict(comparison=method+"-B0",**paired_bootstrap(clusters,42,2000),
   familywise_interval=paired_bootstrap(clusters,42,2000,alpha=.025)["interval"]))
 cohort_results=[]
 for cohort in ["development","test_random","test_extra_flagged"]:
  for mid in models:
   for domain in ["gsm8k","arc"]:
    selected=[r for r in reviews if r["cohort"]==cohort and r["model_id"]==mid and r["dataset"]==domain]
    if not selected:continue
    cohort_results.append(dict(cohort=cohort,model_id=mid,dataset=domain,n=len(selected),
     resolved=sum(r["resolved"] for r in selected),label_changes=sum(r["label_changed"] for r in selected),
     old_correct=sum(r["original_y"] for r in selected),scenario_correct=sum(r["scenario_y"] for r in selected),
     predictions={method:dict(mean_brier_delta=sum((values[(mid,r["key"])][1][method]-r["scenario_y"])**2-(values[(mid,r["key"])][1]["B0"]-r["scenario_y"])**2 for r in selected)/len(selected)) for method in ["M1","M2"]}))
 result=dict(audit_id="EXP001-CPU-AUDIT-v1",status="SELF_AUDIT_COMPLETE_INDEPENDENT_VALIDATION_PENDING",
  scope="POSTHOC_PARTIAL_LABEL_CHANGE_SCENARIO_NOT_WHOLE_TEST_CORRECTION",
  source_raw_sha256=read(ROOT/"audits/exp001-cpu-v1/protocol.json")["source_raw_sha256"],
  annotation_sha256=lock["annotations_sha256"],reference_gold_sha256=digest(gold),gpu_calls=0,api_calls=0,
  resolved=sum(r["resolved"] for r in reviews),unresolved=sum(not r["resolved"] for r in reviews),
  label_changes=sum(r["label_changed"] for r in reviews),cohorts=cohort_results,scenario_fits=fits,scenario_groups=groups,
  scenario_primary=primary,original_primary=read(PACK/"summary.json")["confirmatory_comparisons"],
  unaudited_test_answers=1200-167,assumption="Unaudited test and unresolved audit labels remain original; predictions unchanged.",
  scientific_validation="PENDING",independent_review="DEFERRED_BY_RESEARCHER",primary_labels_modified=False,
  original_artifacts_unchanged=all(sha((PACK/name).read_bytes())==h for name,h in read(PACK/"index.json")["files"].items()))
 assert result["original_artifacts_unchanged"]
 lines(OUT/"private/label_change_log.jsonl",reviews)
 dump(OUT/"sensitivity.json",result)
 print("SELF_AUDIT_SENSITIVITY_SAVED",result["resolved"],result["unresolved"],result["label_changes"])
 print("SCENARIO_PRIMARY",primary)
if __name__=="__main__":main()
