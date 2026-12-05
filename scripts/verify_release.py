"""Verify the packaged v4 source and historical evidence; stdlib only, no model."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(value):
    body = json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inside(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Evidence path outside repository")
    return path

def main():
    review_path = inside("docs/reviews/EXP-001-v4-review.json")
    review = read(review_path)
    index = read(inside("evidence/exp001-v4/index.json"))
    if review["status"] != "PASS" or review["unresolved_critical"]:
        raise ValueError("Historical preflight review is not PASS")
    if file_hash(review_path) != index["original_review_sha256"]:
        raise ValueError("Review manifest changed")
    source = ROOT / "src/dev_eval"
    code_hash = digest({p.name: p.read_text(encoding="utf-8")
                        for p in sorted(source.glob("*.py"))})
    if code_hash != review["binding"]["code_sha256"]:
        raise ValueError("Frozen runtime source changed")
    if digest(read(inside("configs/exp001-v4.json"))) != review["binding"]["config_sha256"]:
        raise ValueError("Frozen experiment config changed")
    if file_hash(inside(review["report_path"])) != review["report_sha256"]:
        raise ValueError("Historical review report changed")
    for entry in review["evidence"]:
        target = inside(index["packaged_paths"][entry["path"]])
        if file_hash(target) != entry["sha256"]:
            raise ValueError("Evidence changed: " + entry["path"])

    # Import only the stdlib-based parser, never the inference backend.
    sys.path.insert(0, str(ROOT / "src"))
    from dev_eval.scoring import parse_numeric, parse_arc
    replay = read(inside(index["packaged_paths"][
        "results/REVIEW-ONLY/exp001-v4/replay.json"]))
    annotations = read(inside(index["packaged_paths"][
        "results/REVIEW-ONLY/exp001-v4/format_annotations.json"]))
    if replay["production_code_sha256"] != code_hash:
        raise ValueError("Replay was produced by different source")
    if len(replay["items"]) != 80 or len(annotations["cases"]) != 80:
        raise ValueError("Incomplete 80-case historical replay")
    definitive = 0
    for position, (row, annotation) in enumerate(zip(replay["items"], annotations["cases"])):
        detail = (parse_numeric(row["answer_raw"]) if row["dataset"] == "gsm8k"
                  else parse_arc(row["answer_raw"], len(row["choices"]), row["choices"]))
        if detail != row["details"] or detail["value"] != annotation["expected_selected_answer"]:
            raise ValueError("Parser/format review mismatch at " + str(position))
        if annotation["index"] != position or annotation["key"] != row["key"]:
            raise ValueError("Annotation order mismatch")
        definitive += detail["value"] is not None
    if definitive != 79:
        raise ValueError("Historical coverage changed")
    print(json.dumps(dict(
        status="PASS", scope="OFFLINE_SOURCE_AND_EVIDENCE_VERIFICATION",
        runtime_code_sha256=code_hash, replay_cases=80,
        definitive_selections=definitive, new_model_calls=0,
        authorization="NOT_AN_EXECUTION_GRANT",
        limitation="Checks final-answer selection, not reasoning truth or general parser accuracy."
    ), indent=2))

if __name__ == "__main__":
    main()
