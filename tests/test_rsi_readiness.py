import importlib.util
from pathlib import Path

path=Path(__file__).resolve().parents[1]/"scripts/rsi_development_gate.py"
spec=importlib.util.spec_from_file_location("rsi_development_gate",path)
gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)

def test_noop_cannot_enter_two_factor_scientific_comparison():
    x={"propose":"p","select":"s"}
    out=gate.assess({"initial":x,"evolved":x,"development_scores":{"KEEP":1}},
        [{"task_id":"d","grade_strong":{"status":"OK","pass":True}}],
        {"splits":{"evolve":["d"],"final":["t"]}})
    assert out["status"]=="REVISE"
    assert out["component_differences"]=={"propose":False,"select":False}
    assert not out["grants_execution"]

def test_final_labels_never_inform_development_admission():
    f={"initial":{"propose":"p","select":"s"},"evolved":{"propose":"p2","select":"s2"},
       "development_scores":{"KEEP":0.5,"c0":0.5}}
    dev={"task_id":"d","grade_strong":{"status":"OK","pass":True}}
    final={"task_id":"t","grade_strong":{"status":"REJECTED","pass":False}}
    m={"splits":{"evolve":["d"],"final":["t"]}}
    assert gate.assess(f,[dev],m)==gate.assess(f,[dev,final],m)
    assert gate.assess(f,[dev,final],m)["status"]=="PASS_NECESSARY_DEVELOPMENT_GATES"

def test_development_executor_rejection_requires_remediation():
    f={"initial":{"propose":"p","select":"s"},"evolved":{"propose":"p2","select":"s2"}}
    out=gate.assess(f,[{"task_id":"d","grade_strong":{"status":"REJECTED","error":"unsupported"}}],
                    {"splits":{"evolve":["d"]}})
    assert out["status"]=="REVISE"
    assert len(out["development_execution_rejections"])==1
