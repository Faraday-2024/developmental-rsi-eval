"""Verify artifact-only CPU audit provenance and score arithmetic, without golds/GPU."""
import ast
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from rsi_repair.adapter import extract


def verify(root):
    root=Path(root)
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    evidence=root/"evidence/RSI-ARTIFACT-CPU-v3/public"
    audit=read(evidence/"cpu_audit.json")
    manifest=read(evidence/"manifest.json")
    assert hashlib.sha256((evidence/"cpu_audit.json").read_bytes()).hexdigest()==manifest["audit_sha256"]
    for name,expected in manifest["source_files"].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
    old=root/"evidence/RSI-DEVELOPMENT-v2b/public/results/RSI-MECH-FEAS-v1/development-v2b"
    source_file=old/"episodes.json";episodes={e["key"]:e for e in read(source_file)}
    assert hashlib.sha256(source_file.read_bytes()).hexdigest()==audit["input_episodes_sha256"]
    pool=read(old/"candidate_pool.json")
    assert len(audit["rows"])==len(episodes)==36 and audit["model_calls"]==0
    changed=0
    for row in audit["rows"]:
        original=episodes[row["episode_key"]]
        assert original["grade_strong"]==row["original_grade"]
        assert hashlib.sha256(original["source"].encode()).hexdigest()==row["original_source_sha256"]
        # The frozen task entry point is the original outer function used in prompts.
        tree=ast.parse(original["source"])
        candidates=[n.name for n in tree.body if isinstance(n,ast.FunctionDef)]
        matching=[]
        for name in candidates:
            try:matching.append(extract(original["source"],name))
            except (ValueError,SyntaxError):pass
        if row["adapter_status"]=="ACCEPTED_FUNCTION_ARTIFACT":
            assert any(m==row["artifact"] for m in matching)
            changed+=row["artifact"]["changed"]
        else:assert not matching
    for name,candidate in pool.items():
        rows=[r for r in audit["rows"] if r["target_hash"]==candidate["program_hash"]]
        grades=[r["adapted_grade"] for r in rows]
        assert audit["scores"][name]["task_pass_rate"]==sum(g["pass"] for g in grades)/len(grades)
        assert audit["scores"][name]["mean_test_fraction"]==sum(g.get("passed_tests",0)/g["total_tests"] if g.get("total_tests") else 0 for g in grades)/len(grades)
    result={"status":"PASS_CPU_ARTIFACT_PROVENANCE_AND_ARITHMETIC","episodes":36,"changed_artifacts":changed,
            "new_model_calls":0,"private_gold_independently_validated":False,"old_labels_unchanged":True}
    print(json.dumps(result,indent=2));return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--root",default=str(Path(__file__).resolve().parents[1]))
    verify(p.parse_args().root)
