"""Finite CPU-only self-audit; no inference or mutation of frozen v4 data."""
import argparse,gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PACK=ROOT/"evidence/EXP-001/full-v4"
OUT=ROOT/"evidence/CPU-AUDIT/exp001-v1"
PROTOCOL=ROOT/"audits/exp001-cpu-v1/protocol.json"
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def readlines(p):return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
def lines(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text("".join(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n" for x in v),encoding="utf-8")
def raw():
 b=gzip.decompress((PACK/"raw.jsonl.gz").read_bytes())
 if sha(b)!=read(PROTOCOL)["source_raw_sha256"]:raise ValueError("Original raw changed")
 return [json.loads(x) for x in b.splitlines() if x.strip()]
def freeze():
 if (OUT/"freeze.json").exists():raise ValueError("Already frozen")
 names=["audits/exp001-cpu-v1/protocol.json","scripts/cpu_audit.py","scripts/cpu_audit_analyze.py","scripts/audit_tools/selection.py","tests/test_cpu_audit.py"]
 dump(OUT/"freeze.json",dict(status="FROZEN_FOR_APPROVED_SELF_AUDIT",files={n:sha((ROOT/n).read_bytes()) for n in names},
  authorization="Researcher: proceed; self-audit first, independent confirmation later",gpu_calls=0,api_calls=0))
 print("SOURCE_AND_PROTOCOL_FROZEN")
def check_freeze():
 for n,h in read(OUT/"freeze.json")["files"].items():
  if sha((ROOT/n).read_bytes())!=h:raise ValueError("Audit source changed: "+n)
def prepare():
 check_freeze()
 if (OUT/"packet.jsonl").exists():raise ValueError("Packet exists")
 items={x["key"]:x for x in read(PACK/"run.json")["planned_items"]}
 selected={x["blind_id"]:x for x in readlines(PACK/"label_audit_blinded.jsonl")}
 cases=[];join={}
 for r in raw():
  if r["method"]!="B2":continue
  old=sha(json.dumps([42,r["model_id"],r["key"]],ensure_ascii=False,sort_keys=True,separators=(",",":")).encode())[:20]
  if r["role"]!="dev" and old not in selected:continue
  item=items[r["key"]];cid=sha(("EXP001-CPU-AUDIT-v1|"+r["model_id"]+"|"+r["key"]).encode())[:20]
  cases.append(dict(case_id=cid,dataset=item["dataset"],question=item["question"],choices=item["choices"],answer_raw=r["answer_raw"]))
  join[cid]=dict(model_id=r["model_id"],key=r["key"],role=r["role"],random_sample=selected[old]["random_sample"] if r["role"]=="test" else False)
 cases.sort(key=lambda x:x["case_id"])
 assert len(cases)==567 and sum(x["role"]=="dev" for x in join.values())==400
 assert sum(x["role"]=="test" and x["random_sample"] for x in join.values())==120
 lines(OUT/"packet.jsonl",cases);dump(OUT/"private/join.json",join)
 dump(OUT/"packet_manifest.json",dict(cases=567,development=400,test_random=120,test_extra=47,packet_sha256=sha((OUT/"packet.jsonl").read_bytes()),
  forbidden_fields_absent=["model_id","role","probability","automatic_selection","correctness","reference_answer"]))
 print("BLINDED_PACKET_READY",len(cases))
def draft_labels():
 check_freeze()
 from audit_tools.selection import draft
 if (OUT/"annotations.jsonl").exists():raise ValueError("Annotations exist")
 assert sha((OUT/"packet.jsonl").read_bytes())==read(OUT/"packet_manifest.json")["packet_sha256"]
 lines(OUT/"annotations.jsonl",[draft(x) for x in readlines(OUT/"packet.jsonl")])
 print("DRAFTS_READY")
def lock():
 check_freeze()
 if (OUT/"annotations.lock.json").exists():raise ValueError("Already locked")
 a=readlines(OUT/"annotations.jsonl");c=readlines(OUT/"packet.jsonl")
 assert len(a)==567 and {x["case_id"] for x in a}=={x["case_id"] for x in c}
 dump(OUT/"annotations.lock.json",dict(scope="SELECTIONS_LOCKED_BEFORE_REFERENCE_LOOKUP",annotations_sha256=sha((OUT/"annotations.jsonl").read_bytes()),
  packet_sha256=sha((OUT/"packet.jsonl").read_bytes()),cases=567,resolved=sum(x["selection"] is not None for x in a),
  provenance="RULE_ASSISTED_SELF_AUDIT_WITH_LOGGED_MANUAL_RESOLUTIONS",independent_confirmation="PENDING"))
 print("ANNOTATIONS_LOCKED")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["freeze","prepare","draft","lock"]);a=p.parse_args()
 {"freeze":freeze,"prepare":prepare,"draft":draft_labels,"lock":lock}[a.action]()
if __name__=="__main__":main()
