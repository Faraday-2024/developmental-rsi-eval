"""Exception semantics and development-only remediation, no model inference."""
import os
import pytest
from rsi_development_v2b.executor import validate, Unsupported, run_local, grade
from rsi_development_v2b.study import Development
from test_rsi_development_v2 import Double, data


def test_guarded_exception_preserves_valid_input_semantics():
    source='def f(x):\n if not x: raise ValueError("empty")\n return x[0]'
    assert run_local(source,"f",[[[3]],[[]]])==[{"ok":True,"value":3},{"ok":False,"error_type":"ValueError"}]


@pytest.mark.parametrize("source",[
    'def f(x): raise x',
    'def f(x): raise ValueError("x") from x',
    'def f(x): raise SystemExit()',
    'import os\ndef f(x): return os.environ',
    'def f(x): return x.__class__',
    'def f(x): return open("/tmp/private")',
])
def test_raise_support_does_not_enable_dynamic_exceptions_or_io(source):
    with pytest.raises((Unsupported,SyntaxError)):validate(source,"f")


@pytest.mark.skipif(os.name!="posix",reason="Linux resource-capped execution")
def test_one_runtime_error_does_not_discard_other_case_results():
    task={"entry_point":"f","atol":1e-9,"strong":[{"args":[1],"expected":1},{"args":[0],"expected":1}]}
    result=grade('def f(x): return 1/x',task,"strong")
    assert result["status"]=="WRONG_RUNTIME" and result["passed_tests"]==1 and result["total_tests"]==2
    assert result["error_type"]=="ZeroDivisionError"


def test_ordinary_runtime_mistake_is_not_platform_incompatibility(tmp_path):
    grader=lambda *args:{"status":"WRONG_RUNTIME","pass":False,"passed_tests":2,"total_tests":4,"error_type":"TypeError"}
    result=Development(data(),{},Double(),tmp_path,grader).run()
    assert result["model_calls"]>12
    assert "BASELINE_EXECUTION_INCOMPATIBLE" not in result["issues"]
    assert "EXECUTION_COMPATIBILITY_UNRESOLVED" not in result["issues"]


def test_platform_rejection_still_stops_proposals(tmp_path):
    result=Development(data(),{},Double(),tmp_path,lambda *args:{"status":"REJECTED","pass":False}).run()
    assert result["model_calls"]==12 and "BASELINE_EXECUTION_INCOMPATIBLE" in result["issues"]
