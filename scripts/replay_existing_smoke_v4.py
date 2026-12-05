"""Offline replay only. Does not load or call any model; originals stay immutable."""
from pathlib import Path
import hashlib,json
from dev_eval.common import read_json,read_jsonl,atomic_json,code_digest
from dev_eval.scoring import parse_numeric,parse_arc
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"results/REVIEW-ONLY/exp001-v4"
out.mkdir(parents=True,exist_ok=True)
public=read_jsonl(ROOT/"manifests/exp001-v4/public_items.jsonl")
items={x["key"]:x for x in public if x["role"]=="smoke"}
paths=[ROOT/"results/EXP-001"/name/"raw.jsonl" for name in ["smoke-1p5b-v1","smoke-1p5b-v2","smoke-1p5b-v3","smoke-7b-v3"]]
before={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
rows=[]
for name in ["smoke-1p5b-v3","smoke-7b-v3"]:
    for record in read_jsonl(ROOT/"results/EXP-001"/name/"raw.jsonl"):
        if record["method"]!="B2":continue
        item=items[record["key"]]
        detail=parse_numeric(record["answer_raw"]) if item["dataset"]=="gsm8k" else parse_arc(record["answer_raw"],len(item["choices"]),item["choices"])
        rows.append(dict(source_run=name,key=record["key"],dataset=item["dataset"],
            previous_parsed=record["answer_parsed"],proposed_parsed=detail["value"],details=detail,
            changed=detail["value"]!=record["answer_parsed"],
            answer_raw=record["answer_raw"],choices=item["choices"]))
after={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
assert before==after
result=dict(scope="OFFLINE_REPLAY_OF_EXISTING_V3_GENERATIONS_NOT_A_NEW_MODEL_EXPERIMENT",
    production_code_sha256=code_digest(),new_model_calls=0,records=len(rows),
    parsed=sum(x["proposed_parsed"] is not None for x in rows),
    changed=sum(x["changed"] for x in rows),source_raw_sha256=before,source_records_unchanged=True,items=rows)
atomic_json(out/"replay.json",result)
print("REPLAY",result["records"],"PARSED",result["parsed"],"CHANGED",result["changed"])
for i,row in enumerate(rows):
    print(json.dumps(dict(index=i,model=row["source_run"],dataset=row["dataset"],old=row["previous_parsed"],
        new=row["proposed_parsed"],status=row["details"]["status"],candidates=row["details"]["candidates"],
        tail=row["answer_raw"][-320:]),ensure_ascii=True))
