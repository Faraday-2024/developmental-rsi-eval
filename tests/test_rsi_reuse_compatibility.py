"""Budget, information and projection boundaries independent of archive access."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/check_rsi_reuse_compatibility.py"
spec = importlib.util.spec_from_file_location("reuse_compatibility", PATH)
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)


def observation(ident="task-1", passed=False):
    return {"task_id": ident, "category": "python", "passed": passed, "error": ""}


def test_failed_dispatch_is_charged_and_cannot_be_retried_for_free():
    budget = compat.DispatchBudget(calls=1)
    entered = []
    def fail():
        entered.append(1)
        raise OSError("synthetic backend failure")
    with pytest.raises(OSError):
        budget.invoke({}, fail)
    with pytest.raises(compat.BudgetStop, match="before backend"):
        budget.invoke({}, lambda: entered.append(2))
    assert entered == [1] and budget.calls == 1 and budget.attempts == 2


@pytest.mark.parametrize("settings", [{"input_bytes": 1}, {"seconds": -1}, {"calls": 0}])
def test_pre_dispatch_limits_never_enter_backend(settings):
    budget = compat.DispatchBudget(**settings)
    entered = []
    with pytest.raises(compat.BudgetStop):
        budget.invoke({"msg": "do not dispatch"}, lambda: entered.append(True))
    assert not entered and budget.calls == 0


def test_excessive_stub_output_is_rejected_but_call_is_not_refunded():
    budget = compat.DispatchBudget(calls=1, output_bytes=2)
    with pytest.raises(compat.BudgetStop, match="output byte"):
        budget.invoke({}, lambda: "too long")
    assert budget.calls == 1 and budget.output_bytes == 8
    with pytest.raises(compat.BudgetStop, match="before backend"):
        budget.invoke({}, lambda: "x")


def test_feedback_retains_failed_observations_in_denominator():
    rows = [observation("a", True), observation("b"), observation("c")]
    packet = compat.feedback_packet(rows)
    assert len(packet["tasks"]) == 3
    assert packet["success_rate"] == packet["by_category"]["python"] == 1 / 3


def test_common_evidence_contains_the_same_history_as_helper_views():
    current = [observation("a", True), observation("b")]
    history = [[observation("old", True)], current]
    evidence = compat.public_evidence(current, history)
    assert evidence["current"] == compat.feedback_packet(current)
    assert evidence["history_oldest_first"] == [compat.feedback_packet(r) for r in history]
    assert evidence["history_oldest_first"][1] == evidence["current"]


@pytest.mark.parametrize("rows", [[], [observation(), observation()],
    [{**observation(), "passed": None}], [{**observation(), "answer": "protected"}],
    [{**observation(), "passed": True, "error": "contradictory"}]])
def test_invalid_or_protected_feedback_cannot_be_coerced_into_metrics(rows):
    with pytest.raises(ValueError):
        compat.feedback_packet(rows)


def test_feedback_directory_shim_preserves_observations_and_checks_derived_metrics(tmp_path):
    packet = compat.feedback_packet([observation("a", True), observation("b")])
    file = tmp_path / "evaluation.json"
    file.write_text(json.dumps(packet), encoding="utf-8")
    files = compat.FixtureFiles(tmp_path)
    load = compat.compatibility_loader(lambda _: {"nested": "wrong shape"}, files)
    assert load(str(tmp_path)) == load(str(file)) == packet
    file.write_text(json.dumps({**packet, "success_rate": 1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree"):
        load(str(tmp_path))


def test_fixture_reads_cannot_escape_or_write(tmp_path):
    root = tmp_path / "feedback"
    root.mkdir()
    file = root / "evaluation.json"
    file.write_text("{}", encoding="utf-8")
    files = compat.FixtureFiles(root)
    with pytest.raises(ValueError, match="read-only"):
        files.open(file, "w")
    with pytest.raises(ValueError, match="outside"):
        files.os.path.exists(tmp_path / "elsewhere")
    assert file.read_text() == "{}"


def test_projection_refuses_top_level_execution_and_dynamic_calls(tmp_path):
    namespace = {"open": compat.FixtureFiles(tmp_path).open}
    for source in [b"raise RuntimeError('must not run')", b"def run():\n return eval('1')"]:
        with pytest.raises(ValueError):
            compat.projected_definitions(source, "rejected.py", dict(namespace))


def test_projected_body_preserves_requested_cap_without_enforcing_by_prompt(tmp_path):
    source = b"from absent import unavailable\nclass MetaAgent(AgentSystem):\n def forward(self):\n  return chat_with_agent(max_tool_calls=50)\n"
    prior = hashlib.sha256(source).digest()
    seen = []
    namespace = {"open": compat.FixtureFiles(tmp_path).open, "AgentSystem": object,
                 "chat_with_agent": lambda **kw: seen.append(kw)}
    projected = compat.projected_definitions(source, "fixture_projection.py", namespace)
    projected["MetaAgent"]().forward()
    assert seen == [{"max_tool_calls": 50}]
    assert hashlib.sha256(source).digest() == prior
