"""Unit tests & CPU MockBackend end-to-end verification for drsi_playbook_exp."""
import tempfile
import gzip
import json
import pytest
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from experience_playbook.dataset import prepare_tasks
from experience_playbook.experiment import run_experiment
from experience_playbook.playbook import format_matched_raw_trace, format_playbook_block, sanitize_rule
from experience_playbook.sandbox import ExtractionError, extract_code, grade_solution, _equal


def test_extract_code_strips_prints_and_adds_imports():
    raw = """Here is the code:
```python
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if abs(numbers[i] - numbers[j]) < threshold:
                return True
    return False

print(has_close_elements([1.0, 2.0], 0.5))
assert has_close_elements([1.0, 1.2], 0.5)
if __name__ == "__main__":
    print("done")
```"""
    prompt = "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    pass\n"
    code = extract_code(raw, "has_close_elements", prompt=prompt)
    assert "from typing import List" in code
    assert "print(" not in code
    assert "assert " not in code
    assert "__main__" not in code


def test_grade_solution_detects_pass_and_fail():
    task = {
        "task_id": "Test/0",
        "entry_point": "add_one",
        "prompt": "def add_one(x: int) -> int:\n    pass\n",
        "atol": 1e-9,
        "weak": [{"args": [1], "expected": 2}, {"args": [0], "expected": 1}],
        "strong": [{"args": [1], "expected": 2}, {"args": [0], "expected": 1}, {"args": [-5], "expected": -4}],
    }
    good = "```python\ndef add_one(x: int) -> int:\n    return x + 1\n```"
    bad_edge = "```python\ndef add_one(x: int) -> int:\n    return x + 1 if x >= 0 else 0\n```"
    assert grade_solution(good, task, "strong")["pass"] is True
    assert grade_solution(bad_edge, task, "weak")["pass"] is True
    g_strong = grade_solution(bad_edge, task, "strong")
    assert g_strong["pass"] is False
    assert g_strong["first_failure"]["kind"] == "wrong_answer"


def test_sanitize_rule_blocks_leakage_and_matches_length():
    assert sanitize_rule({"when": "x", "rule": "check has_close_elements", "anti_pattern": ""}, forbidden_terms={"has_close_elements"}) is None
    r = sanitize_rule({"when": "empty list", "rule": "return default early", "anti_pattern": "indexing [0]"})
    assert r is not None
    pb = format_playbook_block([r])
    raw = format_matched_raw_trace([{"snippet": "sample failure log abc " * 30}], len(pb))
    assert len(raw) == len(pb)


@pytest.fixture
def mock_corpus(tmp_path, monkeypatch):
    """Keep mock runs independent of the training server and its private cache."""
    from experience_playbook import dataset, experiment

    archive = tmp_path / "fixture.jsonl.gz"
    with gzip.open(archive, "wt", encoding="utf-8") as stream:
        for i in range(25):
            name = f"offset_{i}"
            task = {
                "task_id": f"Fixture/{i}", "entry_point": name,
                "prompt": f'def {name}(x):\n    """Add {i + 1} to x."""\n',
                "canonical_solution": f"    return x + {i + 1}\n",
                "base_input": [[0], [1]], "plus_input": [[-1], [10]], "atol": 0.0,
            }
            stream.write(json.dumps(task) + "\n")

    prepare = partial(prepare_tasks, archive, tmp_path / "cache.json")
    # The mock solver reads the same reference functions as the task builder.
    monkeypatch.setattr(dataset, "DEFAULT_ARCHIVE", archive)
    monkeypatch.setattr(experiment, "prepare_tasks", prepare)
    return prepare


def test_prepare_tasks_disjoint(mock_corpus):
    data = mock_corpus(stage1_size=10, stage2_size=15)
    s1 = set(data["splits"]["stage1"])
    s2 = set(data["splits"]["stage2"])
    assert len(s1) == 10 and len(s2) == 15
    assert s1.isdisjoint(s2)


def test_end_to_end_mock_dry_run(mock_corpus):
    with tempfile.TemporaryDirectory() as tmp:
        args = SimpleNamespace(
            mode="smoke",
            stage1=4,
            stage2=6,
            max_turns=3,
            model_path="MOCK",
            out_dir=str(Path(tmp) / "smoke_mock"),
            mock=True,
        )
        summary = run_experiment(args)
        assert summary["is_mock"] is True
        assert summary["arm_metrics"]["dev_playbook"]["strong_turn0_pass_rate"] == 1.0
        assert summary["arm_metrics"]["cold_start"]["strong_turn0_pass_rate"] == 0.0
        assert summary["arm_metrics"]["cold_start"]["strong_final_pass_rate"] == 1.0
        assert (Path(tmp) / "smoke_mock" / "report.md").exists()
        output = Path(args.out_dir)
        manifest = json.loads((output / "manifest.json").read_text())
        calls = [json.loads(l) for l in (output / "calls.jsonl").read_text().splitlines()]
        assert manifest["origin"] == "MOCK_CPU_ONLY"
        assert all(c["messages"] and c["origin"] == "MOCK_CPU_ONLY" for c in calls)
        assert summary["whole_run_cost"]["calls"] == len(calls)
        assert summary["whole_run_cost"]["output_tokens"] == sum(c["output_tokens"] for c in calls)
        requests = [json.loads(l) for l in (output / "requests.jsonl").read_text().splitlines()]
        assert sum(r["status"] == "STARTED" for r in requests) == len(calls)
        assert sum(r["status"] == "COMPLETED" for r in requests) == len(calls)
        # The same directory must fail BEFORE a real backend could be loaded.
        args.mock = False
        with pytest.raises(FileExistsError):
            run_experiment(args)


def test_large_integer_counterexample_and_float_boundary():
    assert not _equal(10**12 + 1, 10**12, 1e-9)
    assert not _equal(float(2**53), 2**53 + 1, 1e-9)
    assert _equal(10**12, 10**12, 1e-9)
    assert not _equal(True, 1, 1e-9)
    assert _equal(1.0 + 1e-10, 1.0, 1e-9)
    assert not _equal(float("nan"), 1.0, 1e-9)


def test_cache_binds_inputs_and_excludes_special_oracle(tmp_path):
    rows = [
        {"task_id": f"Fixture/{i}", "entry_point": f"f{i}",
         "prompt": f"def f{i}(x):\n",
         "canonical_solution": "    return x + 1\n",
         "base_input": [[0]], "plus_input": [[1], [2]], "atol": 0.0}
        for i in range(3)
    ]
    rows.append({**rows[0], "task_id": "Fixture/special", "entry_point": "find_zero"})
    archive, cache = tmp_path / "tiny.gz", tmp_path / "cache.json"
    def write_archive():
        with gzip.open(archive, "wt") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    write_archive()
    first = prepare_tasks(archive, cache, 1, 1, max_plus_cases=1)
    assert first["total_prepared"] == 3
    assert first["skipped"] == [["Fixture/special", "unsupported non-unique-output oracle"]] or first["skipped"] == [("Fixture/special", "unsupported non-unique-output oracle")]
    second = prepare_tasks(archive, cache, 1, 1, max_plus_cases=2)
    assert second["identity"] != first["identity"]
    assert len(second["tasks"]["Fixture/0"]["strong"]) == 3
    rows[0]["canonical_solution"] = "    return x + 2\n"
    write_archive()
    third = prepare_tasks(archive, cache, 1, 1, max_plus_cases=2)
    assert third["identity"]["archive_sha256"] != second["identity"]["archive_sha256"]
    assert third["tasks"]["Fixture/0"]["weak"][0]["expected"] == 2


def test_unpaired_or_duplicate_tasks_rejected():
    from experience_playbook.experiment import summarize_stage2
    with pytest.raises(ValueError, match="identical unique"):
        summarize_stage2({"a": [{"task_id": "a"}], "b": [{"task_id": "b"}]})
    with pytest.raises(ValueError, match="identical unique"):
        summarize_stage2({"a": [{"task_id": "a"}, {"task_id": "a"}],
                          "b": [{"task_id": "a"}]})


def test_failed_request_is_preserved_without_retry(tmp_path, monkeypatch, mock_corpus):
    from experience_playbook.backend import MockBackend
    def fail(*args, **kwargs):
        raise RuntimeError("injected backend failure")
    monkeypatch.setattr(MockBackend, "generate", fail)
    args = SimpleNamespace(mode="smoke", stage1=1, stage2=1, max_turns=3,
                           model_path="MOCK", out_dir=str(tmp_path / "failed"), mock=True)
    with pytest.raises(RuntimeError, match="injected backend failure"):
        run_experiment(args)
    requests = [json.loads(l) for l in (Path(args.out_dir) / "requests.jsonl").read_text().splitlines()]
    assert [r["status"] for r in requests] == ["STARTED", "ERROR"]
    assert requests[0]["messages"] and requests[0]["origin"] == "MOCK_CPU_ONLY"
    assert not (Path(args.out_dir) / "summary.json").exists()
