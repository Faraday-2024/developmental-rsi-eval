import json
from pathlib import Path
import subprocess
import sys
import pytest
from dev_eval.store import BudgetExceeded
from rsi_lineage.model import check_config, check_data, recipe, INITIAL_EDITOR, INITIAL_TARGET
from rsi_lineage.ledger import Ledger
from rsi_lineage.engine import Study
from rsi_lineage.double import DoubleBackend, data_fixture, fake_grade, token_units

ROOT = Path(__file__).resolve().parents[1]


def config():
    result = json.loads((ROOT / "configs/rsi-lineage-pilot-v1.json").read_text())
    result["binding"] = "TEST_DOUBLE"
    return result


def test_exact_bound_and_schema():
    cfg = config()
    bound = check_config(cfg)
    assert bound["phase_max_calls"] == {"acquisition": 120, "prospective_construction": 45,
                                       "cross_editing": 135, "sealed_final": 72}
    assert bound["max_calls"] == 372
    assert bound["max_input_tokens"] == 1142784
    assert bound["max_output_tokens"] == 190464
    cfg["budget"]["max_calls"] -= 1
    with pytest.raises(ValueError): check_config(cfg)
    for invalid in ({"steps": []}, {"steps": ["x"] * 4}, {"steps": ["x"], "extra": 1}):
        with pytest.raises(ValueError): recipe(invalid, "target")
    with pytest.raises(ValueError): recipe({**INITIAL_EDITOR, "candidates": True}, "editor")
    with pytest.raises(ValueError): recipe({**INITIAL_EDITOR, "proposal": "x" * 241}, "editor")
    cfg = config()
    cfg["design"]["roots"] = 1
    with pytest.raises(ValueError, match="two-lineage"): check_config(cfg)


def test_disjoint_prospective_and_final_data():
    cfg = config()
    data = data_fixture(cfg)
    check_data(data, cfg)
    data["splits"]["root0_construct"] = data["splits"]["root0_train"]
    with pytest.raises(ValueError, match="overlap"): check_data(data, cfg)


def test_full_graph_worst_case_sealing_privacy_and_shared_columns(tmp_path):
    cfg = config()
    data = data_fixture(cfg)
    backend = DoubleBackend()
    ledger = Ledger(tmp_path, cfg, backend, token_units)
    def grader(source, task):
        if task["task_id"] in data["splits"]["final"]:
            assert any(x["name"] == "ALL_EDIT_DECISIONS_SEALED" for x in ledger.state["events"])
        return fake_grade(source, task)
    study = Study(data, cfg, ledger, tmp_path, grader)
    result = study.run()
    assert result["data_kind"] == "TEST_DOUBLE" and result["model_calls"] == 0
    assert result["test_double_dispatches"] == backend.dispatches == 372
    assert result["result"]["lineage_gap"] == 0
    assert result["result"]["inference"].startswith("DESCRIPTIVE_PILOT")
    events = [e["name"] for e in ledger.state["events"]]
    assert events.index("ALL_EDITORS_FROZEN") < events.index("PROSPECTIVE_TARGETS_FROZEN") < events.index("ALL_EDIT_DECISIONS_SEALED")
    calls = list(ledger.state["calls"].values())
    first_construct = min(i for i, c in enumerate(calls) if c["nonce"].startswith("construct/"))
    assert not any(c["nonce"].startswith("root") for c in calls[first_construct:])
    encoded = json.dumps([c["messages"] for c in calls])
    assert "PRIVATE_CANARY" not in encoded
    assert '"tag":' not in encoded and '"input_editor_hash":' not in encoded
    for c in calls:
        if not c["nonce"].startswith("final/"):
            assert not any(ident in json.dumps(c["messages"]) for ident in data["splits"]["final"])
    cells = json.loads((tmp_path / "sealed_cells.json").read_text())
    assert len(cells) == 9
    assert len({c["evidence_hash"] for c in cells}) == 1
    for target in range(3):
        assert len({c["input_target_hash"] for c in cells if c["target"] == target}) == 1
    assert len({c["editor_hash"] for c in cells}) == 3


def test_final_cannot_be_requested_early(tmp_path):
    cfg = config()
    ledger = Ledger(tmp_path, cfg, DoubleBackend(), token_units)
    study = Study(data_fixture(cfg), cfg, ledger, tmp_path, fake_grade)
    with pytest.raises(RuntimeError, match="before"): study.evaluate(INITIAL_TARGET, "final", "forbidden")
    assert not ledger.state["calls"]


def test_failure_stays_charged_and_resume_is_closed(tmp_path):
    cfg = config()
    class Fails:
        def request(self, *args): raise RuntimeError("simulated disconnect")
    ledger = Ledger(tmp_path, cfg, Fails(), token_units)
    with pytest.raises(RuntimeError): ledger.call("x", [{"role": "user", "content": "x"}], "0")
    assert len(ledger.state["calls"]) == 1
    with pytest.raises(RuntimeError, match="no automatic retry"):
        ledger.call("x", [{"role": "user", "content": "x"}], "0")
    with pytest.raises(RuntimeError, match="no automatic retry"):
        Ledger(tmp_path, cfg, DoubleBackend(), token_units)


def test_cache_does_not_merge_independent_repeats(tmp_path):
    cfg = config()
    backend = DoubleBackend()
    ledger = Ledger(tmp_path, cfg, backend, token_units)
    msg = [{"role": "system", "content": "Review the proposed recipe"}, {"role": "user", "content": "{}"}]
    ledger.call("review", msg, "repeat0")
    ledger.call("review", msg, "repeat0")
    ledger.call("review", msg, "repeat1")
    assert backend.dispatches == 2
    with pytest.raises(ValueError, match="binding"):
        Ledger(tmp_path, {**cfg, "binding": "changed"}, backend, token_units)


def test_context_and_persisted_deadline_preflight(tmp_path):
    cfg = config()
    backend = DoubleBackend()
    ledger = Ledger(tmp_path, cfg, backend, lambda m: 3073, clock=lambda: 100)
    with pytest.raises(BudgetExceeded, match="preflight"): ledger.call("x", [], "0")
    assert backend.dispatches == 0 and not ledger.state["calls"]
    resumed = Ledger(tmp_path, cfg, backend, token_units, clock=lambda: 7301)
    with pytest.raises(BudgetExceeded, match="deadline"): resumed.call("x", [], "0")


def test_degenerate_acquisition_stops_before_target_construction(tmp_path):
    cfg = config()
    ledger = Ledger(tmp_path, cfg, DoubleBackend(), token_units)
    study = Study(data_fixture(cfg), cfg, ledger, tmp_path, fake_grade)
    study.acquire = lambda number: INITIAL_EDITOR
    result = study.run()
    assert result["status"] == "DEGENERATE_EDITORS_NO_LINEAGE_TEST"
    assert not any(e["name"] == "PROSPECTIVE_TARGETS_FROZEN" for e in ledger.state["events"])
    assert not ledger.state["calls"]


@pytest.mark.parametrize("field,value", [("max_calls", 0), ("max_input_tokens", 0), ("max_output_tokens", 0)])
def test_dispatch_reservations_enforce_each_cumulative_budget(tmp_path, field, value):
    cfg = config()
    cfg["budget"][field] = value
    backend = DoubleBackend()
    ledger = Ledger(tmp_path, cfg, backend, token_units)
    with pytest.raises(BudgetExceeded):
        ledger.call("review", [{"role": "system", "content": "Review the proposed"},
                               {"role": "user", "content": "{}"}], "0")
    assert backend.dispatches == 0


@pytest.mark.parametrize("change", [{"finish_reason": "length"}, {"input_tokens": -1}, {"output_tokens": 513}])
def test_backend_violation_stops_without_free_retry(tmp_path, change):
    cfg = config()
    class Bad(DoubleBackend):
        def request(self, *args): return {**super().request(*args), **change}
    ledger = Ledger(tmp_path, cfg, Bad(), token_units)
    with pytest.raises(RuntimeError):
        ledger.call("review", [{"role": "system", "content": "Review the proposed"},
                               {"role": "user", "content": "{}"}], "0")
    assert next(iter(ledger.state["calls"].values()))["status"] == "ERROR"


def test_real_cli_cannot_dispatch_before_environment_review(tmp_path):
    result = subprocess.run([sys.executable, "-m", "rsi_lineage.run", "--mode", "REAL",
                             "--out", str(tmp_path / "should_not_exist")], capture_output=True, text=True)
    assert result.returncode != 0 and "REAL launch disabled" in result.stderr
    assert not (tmp_path / "should_not_exist").exists()
