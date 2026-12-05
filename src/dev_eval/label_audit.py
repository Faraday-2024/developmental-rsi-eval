"""Deterministic blinded label-quality audit. Primary labels remain immutable."""
import math
from .common import atomic_json,canonical,digest

def export_label_audit(path,items,models,lookup,seed,fraction=.1):
    selected={}
    for model in models:
        mid=model["id"]
        for dataset in sorted({x["dataset"] for x in items if x["role"]=="test"}):
            pool=[x for x in items if x["role"]=="test" and x["dataset"]==dataset]
            ranked=sorted(pool,key=lambda x:digest([seed,mid,x["key"]]))
            for item in ranked[:math.ceil(fraction*len(pool))]:
                selected[(mid,item["key"])]=(item,True)
    for model in models:
        mid=model["id"]
        for item in items:
            row=lookup.get((mid,item["key"],"B2"))
            if item["role"]=="test" and row and (row.get("error_type") or row["status"]=="truncated"):
                selected.setdefault((mid,item["key"]),(item,False))
    cases=[];mapping={}
    for (mid,key),(item,random_sample) in sorted(selected.items()):
        row=lookup.get((mid,key,"B2"));blind_id=digest([seed,mid,key])[:20]
        cases.append(dict(blind_id=blind_id,dataset=item["dataset"],question=item["question"],choices=item["choices"],
            answer_raw=row["answer_raw"] if row else None,random_sample=random_sample,
            execution_status="generated" if row else "not_executed",manual_selection=None,manual_format_status=None))
        mapping[blind_id]=dict(model_id=mid,key=key,automatic_selection=row["answer_parsed"] if row else None,
            source_status=row["status"] if row else "not_executed",random_sample=random_sample)
    (path/"label_audit_blinded.jsonl").write_text("".join(canonical(x)+"\n" for x in cases))
    atomic_json(path/"private/label_audit_mapping.json",mapping)
    return dict(seed=seed,fraction=fraction,random_cases=sum(x["random_sample"] for x in cases),
        extra_flagged_cases=sum(not x["random_sample"] for x in cases),total_cases=len(cases),
        primary_labels_modified=False,interpretation="Estimate population error from random strata; report flagged cases separately.")
