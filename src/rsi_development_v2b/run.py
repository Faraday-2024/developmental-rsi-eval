"""Hash-bound, reviewed development-only execution under the original shared cap."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from rsi_mechanism.core import sha, write_json
from rsi_mechanism.backend import LocalBackend
from rsi_mechanism.journal import Journal
from dev_eval.supervision import WallBudget, supervised
from .study import Development, limits

RUN_ID = "development-v2b"
REVIEW = "docs/reviews/RSI-DEVELOPMENT-v2b-review.json"


def load(root):
    config = json.loads((root/"configs/rsi-development-v2b.json").read_text())
    manifest = json.loads((root/"manifests/rsi-development-v2b.json").read_text())
    private = json.loads((root/"cache/rsi-mechanism/private_development-v2b.json").read_text())
    if sha(private) != manifest["private_sha256"] or private["splits"] != manifest["splits"]:
        raise ValueError("private data binding mismatch")
    if set(private["splits"]) != {"evolve"} or len(private["splits"]["evolve"]) != 6:
        raise ValueError("only six development tasks; final/reference splits forbidden")
    count = tokens = 0
    for name, expected in config["prior_runs"].items():
        journal = json.loads((root/"results"/config["study_id"]/name/"journal.json").read_text())
        if journal["binding"] != expected["binding"] or any(c["status"] != "OK" for c in journal["calls"].values()):
            raise ValueError("prior run binding or dispatch status changed")
        n = len(journal["calls"]); t = sum(c["result"]["output_tokens"] for c in journal["calls"].values())
        if (n,t) != (expected["calls"],expected["output_tokens"]): raise ValueError("prior accounting mismatch")
        count += n; tokens += t
    planned = limits()
    if count+config["budget"]["max_calls"] > 256 or tokens+config["budget"]["max_output_tokens"] > 196608:
        raise ValueError("original cumulative cap exceeded")
    if any(planned[k] > config["budget"][k] for k in planned): raise ValueError("worst-case budget insufficient")
    assets_path = root/"manifests/rsi-model-assets-v1.json"
    assets = json.loads(assets_path.read_text())
    if assets["model_revision"] != config["model_revision"]: raise ValueError("model revision changed")
    for item in assets["files"]:
        st = (Path(config["model_path"])/item["name"]).stat()
        if st.st_size != item["size"] or st.st_mtime_ns != item["mtime_ns"]: raise ValueError("model assets changed")
    paths = list((root/"src/rsi_development_v2b").glob("*.py")) + list((root/"src/rsi_mechanism").glob("*.py"))
    paths += [root/"src/dev_eval"/n for n in ("backend.py","supervision.py","common.py","store.py")]
    paths += [root/"configs/rsi-development-v2b.json", root/"manifests/rsi-development-v2b.json", assets_path]
    binding = dict(files={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
                   private_sha256=sha(private), workspace=str(root.resolve()), budget=config["budget"],
                   model_path=config["model_path"], model_revision=config["model_revision"])
    return config, private, binding


class CappedLease(WallBudget):
    """The outer supervisor kills the process group at the smaller revision deadline."""
    def reserve(self):
        original = super().reserve()
        self.deadline = min(original, self.started+900)
        return self.deadline


def target(payload, deadline):
    root=Path(payload["root"]); config,data,binding=load(root)
    if sha(binding)!=payload["binding"]: raise ValueError("runtime binding changed")
    config["binding"]=sha(binding)
    backend=LocalBackend(config["model_path"],config["generation"])
    out=root/"results"/config["study_id"]/RUN_ID
    try:
        meta=backend.start(min(180, deadline-time.monotonic()))
        if any(meta.get(k)!=v for k,v in config["runtime_expected"].items()): raise ValueError("runtime version changed")
        write_json(out/"backend.json",meta)
        journal=Journal(out,config,backend,deadline)
        print(json.dumps(Development(data,config,journal,out).run(),indent=2),flush=True)
    finally: backend.close(force=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--root",default=".");p.add_argument("--bind-only",action="store_true");p.add_argument("--check-only",action="store_true")
    args=p.parse_args();root=Path(args.root).resolve();config,data,binding=load(root);digest=sha(binding)
    if args.bind_only:
        write_json(root/"manifests/rsi-development-v2b-binding.json",{"sha256":digest,"binding":binding})
        print(json.dumps({"binding":digest,"planned":limits()}));return
    review_path=root/REVIEW; review=json.loads(review_path.read_text())
    approval=json.loads((root/"configs/approval-rsi-development-v2b.json").read_text())
    if review.get("status")!="PASS" or review.get("binding")!=digest: raise ValueError("review not PASS/bound")
    if not approval.get("approved") or approval.get("binding")!=digest or approval.get("run_id")!=RUN_ID:
        raise ValueError("approval mismatch")
    if approval.get("review_sha256")!=hashlib.sha256(review_path.read_bytes()).hexdigest(): raise ValueError("review approval mismatch")
    if args.check_only: print(json.dumps({"status":"CHECK_PASS","binding":digest,"model_calls":0}));return
    lease=CappedLease(root/"results/_study_budgets"/config["study_id"]/"wall_budget.json",7200,config["study_id"])
    supervised(target,{"root":str(root),"binding":digest},lease)


if __name__=="__main__":main()
