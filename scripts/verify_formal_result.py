"""Verify frozen formal artifacts; optionally reproduce statistics on a temporary copy."""
import argparse
import gzip
import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "evidence/EXP-001/full-v4"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(value):
    return sha(json.dumps(value,sort_keys=True,ensure_ascii=False,
                          separators=(",",":"),allow_nan=False).encode())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce",action="store_true")
    args=parser.parse_args()
    index=read(PACK/"index.json")
    for relative,expected in index["files"].items():
        target=(PACK/relative).resolve()
        if not target.is_relative_to(PACK.resolve()) or sha(target.read_bytes())!=expected:
            raise ValueError("Artifact hash mismatch: "+relative)
    raw=gzip.decompress((PACK/"raw.jsonl.gz").read_bytes())
    if sha(raw)!=index["raw_uncompressed_sha256"]:
        raise ValueError("Raw data changed")
    rows=[json.loads(x) for x in raw.splitlines() if x.strip()]
    meta=read(PACK/"run.json")
    if meta["status"]!="COMPLETED" or meta["identity"]["origin"]!="REAL_MODEL":
        raise ValueError("Not a completed real-model run")
    identity=meta["identity"]
    source=ROOT/"src/dev_eval"
    actual_code=digest({p.name:p.read_text(encoding="utf-8") for p in sorted(source.glob("*.py"))})
    if actual_code!=identity["code_sha256"] or actual_code!=index["runtime_code_sha256"]:
        raise ValueError("Frozen runtime source changed")
    if digest(read(ROOT/"configs/exp001-v4.json"))!=identity["config_sha256"]:
        raise ValueError("Frozen config changed")
    expected={(m["id"],x["key"],method) for m in identity["models"]
              for x in meta["planned_items"] for method in ["B2","M1","M2"]}
    keys=[(r["model_id"],r["key"],r["method"]) for r in rows]
    if len(rows)!=4800 or len(set(keys))!=4800 or set(keys)!=expected:
        raise ValueError("Missing or duplicate formal observations")
    if any(r["origin"]!="REAL_MODEL" or r["status"]=="infra_error" for r in rows):
        raise ValueError("Unexpected origin or infrastructure failure")
    first=next(i for i,r in enumerate(rows) if r["role"]=="test")
    if first!=1200 or any(r["role"]!="dev" for r in rows[:first]) or any(r["role"]!="test" for r in rows[first:]):
        raise ValueError("Development/test ordering mismatch")
    phase=read(PACK/"phase-integrity-check.json")
    for name,key in [("baselines_frozen.json","baseline_checkpoint_sha256"),
                     ("baselines.json","baseline_parameters_sha256")]:
        if sha((PACK/name).read_bytes())!=phase[key]:
            raise ValueError("Frozen baseline changed")
    wall=read(PACK/"wall-budget.json")
    if wall.get("active_lease") or len(wall["sessions"])!=1 or wall["sessions"][0]["outcome"]!="COMPLETED" or wall["spent_seconds"]>10800:
        raise ValueError("Budget/session mismatch")
    with tarfile.open(PACK/"attempts.tar.gz") as archive:
        members=archive.getmembers()
        if len(members)!=4800 or len({m.name for m in members})!=4800:
            raise ValueError("Incomplete attempt trace")
        for member in members:
            if not member.isfile() or not member.name.startswith("attempts/") or ".." in Path(member.name).parts:
                raise ValueError("Unexpected attempt archive member")
            if json.load(archive.extractfile(member))["status"]!="completed":
                raise ValueError("Unfinished dispatch attempt")
    if args.reproduce:
        sys.path.insert(0,str(ROOT/"src"))
        from dev_eval.report import summarize
        with tempfile.TemporaryDirectory(prefix="exp001-reproduce-") as tmp:
            target=Path(tmp)/"full-v4"
            shutil.copytree(PACK,target)
            (target/"raw.jsonl").write_bytes(raw)
            with tarfile.open(PACK/"attempts.tar.gz") as archive:
                for member in archive.getmembers():
                    destination=(target/member.name).resolve()
                    if not destination.is_relative_to(target.resolve()) or not member.isfile():
                        raise ValueError("Unsafe archive path")
                archive.extractall(target,filter="data")
            result=summarize(target,False)
            if digest(result)!=digest(read(PACK/"summary.json")):
                raise ValueError("Summary did not reproduce exactly")
    print(json.dumps(dict(status="PASS_DATA_INTEGRITY",records=4800,
        unique_item_model_pairs=1600,completed_dispatches=4800,
        exact_summary_reproduction=args.reproduce,new_model_calls=0,
        label_validity="REVISE: explicit-answer extraction misses require adjudication",
        scientific_validation="PENDING",primary_labels_modified=False),indent=2))

if __name__=="__main__":
    main()
