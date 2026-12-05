"""Bind reviews and researcher approval to the exact executable experiment."""
import hashlib,importlib.metadata,platform,re
from pathlib import Path
from .common import code_digest,digest,read_json

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def versions():
    names=["torch","transformers","tokenizers","huggingface-hub","jinja2","accelerate","numpy","safetensors","datasets"]
    return dict(python=platform.python_version(),**{n:importlib.metadata.version(n) for n in names})

def binding(config,plan,mode,models=None,root=None):
    models=config["models"] if models is None else models
    prefix=config["study_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}",prefix):
        raise ValueError("Invalid study_id")
    return dict(workspace_root=str(Path(root or ".").resolve()),experiment_id=config["experiment_id"],protocol_revision=config["protocol_revision"],
        mode=mode,study_id=prefix+"-"+mode,models=models,config_sha256=digest(config),
        code_sha256=code_digest(),public_sha256=plan["public_sha256"],gold_sha256=plan["gold_sha256"],
        dependency_versions=versions(),budget_seconds=config["budget"][mode+"_seconds"])

def check_review(expected,path,root):
    if not path:
        raise ValueError("A PASS review manifest is required before real model execution")
    path=Path(path).resolve()
    review=read_json(path)
    required={"scoring","phase_order","wall_budget","approval_binding","statistics","offline_replay"}
    if not review.get("reviewer") or not review.get("evidence") or set(review.get("checks",{}))!=required or any(v!="PASS" for v in review["checks"].values()):
        raise ValueError("Review checklist/evidence is incomplete")
    if review.get("status")!="PASS" or review.get("unresolved_critical")!=[]:
        raise ValueError("Experiment review has unresolved findings")
    if review.get("binding")!=expected:
        raise ValueError("Review binding mismatch: code/config/data/dependencies/scope/budget")
    root=Path(root).resolve()
    report=(root/review["report_path"]).resolve()
    if not report.is_relative_to(root) or file_hash(report)!=review["report_sha256"]:
        raise ValueError("Review report changed or is outside the project")
    for evidence in review.get("evidence",[]):
        target=(root/evidence["path"]).resolve()
        if not target.is_relative_to(root) or file_hash(target)!=evidence["sha256"]:
            raise ValueError("Review evidence changed")
    return file_hash(path)

def check_approval(expected,path,review_hash,run_id):
    if not path:
        raise ValueError("Researcher approval of the reviewed experiment is required")
    approval=read_json(path)
    if approval.get("approved") is not True or not approval.get("approved_by"):
        raise ValueError("Researcher approval is pending")
    if approval.get("binding")!=expected or approval.get("review_manifest_sha256")!=review_hash:
        raise ValueError("Approval is not for the exact reviewed experiment")
    if approval.get("run_id")!=run_id:
        raise ValueError("Approval is not for this run_id")
    return approval

def authorize(config,plan,mode,models,review_path,approval_path,root,run_id):
    expected=binding(config,plan,mode,models,root)
    review_hash=check_review(expected,review_path,root)
    check_approval(expected,approval_path,review_hash,run_id)
    return expected,review_hash
