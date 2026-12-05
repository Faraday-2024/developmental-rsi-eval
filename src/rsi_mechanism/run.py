"""Review-bound supervised launch; a code/config/data change invalidates the binding."""
import argparse,hashlib,json,os,sys
from pathlib import Path
from .core import sha,write_json
from .journal import Journal
from .engine import Engine
from dev_eval.supervision import WallBudget,supervised
from .backend import LocalBackend

def files_binding(root):
    paths=list((root/"src/rsi_mechanism").glob("*.py"))
    paths += [root/"src/dev_eval/backend.py",root/"src/dev_eval/supervision.py",
              root/"src/dev_eval/common.py",root/"src/dev_eval/store.py",
              root/"configs/rsi-mechanism-feas-v1.json",
              root/"manifests/rsi-model-assets-v1.json",
              root/"manifests/rsi-mechanism-v1.json"]
    return {str(p.relative_to(root)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}

def load_binding(root):
    config=json.loads((root/"configs/rsi-mechanism-feas-v1.json").read_text())
    manifest=json.loads((root/"manifests/rsi-mechanism-v1.json").read_text())
    private=json.loads((root/"cache/rsi-mechanism/private_tasks.json").read_text())
    if sha(private)!=manifest["private_sha256"]: raise ValueError("private task hash mismatch")
    if private["splits"]!=manifest["splits"]: raise ValueError("split mismatch")
    assets=json.loads((root/"manifests/rsi-model-assets-v1.json").read_text())
    if assets["model_revision"]!=config["model_revision"]: raise ValueError("model revision mismatch")
    for item in assets["files"]:
        path=Path(config["model_path"])/item["name"]
        stat=path.stat()
        if stat.st_size!=item["size"] or stat.st_mtime_ns!=item["mtime_ns"]:
            raise ValueError("model asset metadata changed: "+item["name"])
    bound={"files":files_binding(root),"private_sha256":sha(private),
           "workspace":str(root.resolve()),"model_path":config["model_path"],
           "model_revision":config["model_revision"],"budget":config["budget"]}
    return config,private,bound

def target(payload,deadline):
    root=Path(payload["root"]);config,data,binding=load_binding(root)
    if sha(binding)!=payload["binding"]: raise ValueError("runtime binding changed")
    config["binding"]=sha(binding)
    backend=LocalBackend(config["model_path"],config["generation"])
    out=root/"results"/config["study_id"]/payload["run_id"]
    try:
        meta=backend.start(min(300,deadline-__import__("time").monotonic()))
        for name,expected in config["runtime_expected"].items():
            if meta.get(name)!=expected: raise ValueError("runtime version changed: "+name)
        write_json(out/"backend.json",meta)
        journal=Journal(out,config,backend,deadline)
        summary=Engine(data,config,journal,out).run()
        print(json.dumps(summary,indent=2),flush=True)
    finally: backend.close(force=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",default=".")
    parser.add_argument("--run-id",default="feas-v1")
    parser.add_argument("--bind-only",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args();root=Path(args.root).resolve()
    if args.run_id!="feas-v1": raise ValueError("only the authorized feasibility run id is accepted")
    config,data,binding=load_binding(root);token=sha(binding)
    if args.bind_only:
        write_json(root/"manifests"/"rsi-mechanism-binding-v1.json",{"sha256":token,"binding":binding})
        print(json.dumps({"binding":token,"study_id":config["study_id"]}));return
    review=json.loads((root/"docs/reviews/RSI-MECH-FEAS-v1-review.json").read_text())
    approval=json.loads((root/"configs/approval-rsi-mechanism-v1.json").read_text())
    if review.get("status")!="PASS" or review.get("binding")!=token: raise ValueError("review not PASS/bound")
    if approval.get("approved") is not True or approval.get("binding")!=token:
        raise ValueError("approval binding mismatch")
    if approval.get("review_sha256")!=hashlib.sha256((root/"docs/reviews/RSI-MECH-FEAS-v1-review.json").read_bytes()).hexdigest():
        raise ValueError("review approval hash mismatch")
    if approval.get("run_id")!=args.run_id or approval.get("study_id")!=config["study_id"]:
        raise ValueError("approval scope mismatch")
    if args.check_only:
        print(json.dumps({"status":"CHECK_PASS","binding":token,"model_calls":0}));return
    lease=WallBudget(root/"results/_study_budgets"/config["study_id"]/"wall_budget.json",
                     config["budget"]["wall_seconds"],config["study_id"])
    supervised(target,{"root":str(root),"binding":token,"run_id":args.run_id},lease)

if __name__=="__main__": main()
