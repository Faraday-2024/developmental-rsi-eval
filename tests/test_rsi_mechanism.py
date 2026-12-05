import json,os,time
from pathlib import Path
import pytest
from rsi_mechanism.core import (program,strict_json,choose,code_text,best,sha,require_disjoint,public_task,INITIAL_EDITOR)
from rsi_mechanism.sandbox import validate,Unsupported,run_local,equal,execute
from rsi_mechanism.journal import Journal
from rsi_mechanism.engine import Engine
from dev_eval.store import BudgetExceeded

def test_schemas_and_strict_json():
    with pytest.raises(ValueError): strict_json('{"selected":"c0","selected":"c1"}')
    with pytest.raises(ValueError): strict_json('{"x":NaN}')
    with pytest.raises(ValueError): program({"draft":"x","revise":"x","extra":"x"},"target")
    with pytest.raises(ValueError): choose('{"selected":"c8"}',{"KEEP","c0"})
    assert code_text("def f(x):\n return x")=="def f(x):\n return x"
    assert best({"KEEP":1,"c0":1,"c1":1})=="KEEP"
    assert best({"c0":1,"c1":1})=="c0"

@pytest.mark.parametrize("source",[
    "import os\ndef f(x): return os.environ",
    "def f(x): return x.__class__",
    "def f(x): return globals()",
    "def f(x): return open('/tmp/leak').read()",
    "def f(x): return '{0.__class__}'.format(x)",
    "@print\ndef f(x): return x",
    "def f(x=print('x')): return x",
    "def f(x): return (lambda: 2)()",
    "def f(x):\n try: return x\n except Exception: return 0",
    "class A: pass\ndef f(x): return A()"
])
def test_restricted_code_rejects_escape_routes(source):
    with pytest.raises((Unsupported,SyntaxError)): validate(source,"f")

def test_reference_and_mutants():
    assert run_local("from typing import List\ndef f(x: List[int]) -> int:\n return sum(x)","f",[[[1,2]],[[4]]])==[3,4]
    assert run_local("def f(x):\n x.append(9)\n return x","f",[[[1]],[[2]]])==[[1,9],[2,9]]
    assert not equal(True,1,0)
    assert equal([1,2.0],[1,2],1e-9)
    assert not equal(float("nan"),1,1e-9)

@pytest.mark.skipif(os.name!="posix",reason="Linux resource isolation")
def test_resource_bound_and_restricted_child():
    assert execute("def f(x): return x+1","f",[[1]])["values"]==[2]
    assert execute("def f(x):\n while True: pass","f",[[1]],timeout=0.2)["status"]=="TIMEOUT"

def test_data_and_public_projection():
    with pytest.raises(ValueError): require_disjoint({"a":["q"],"b":["q"]})
    t={"task_id":"q","prompt":"def f(x)","entry_point":"f","expected":"SECRET","plus_input":[1]}
    assert set(public_task(t))=={"task_id","prompt","entry_point"}

class Stub:
    def __init__(self): self.calls=[]
    def request(self,messages,tokens,temperature,seed,timeout):
        self.calls.append(messages)
        return {"text":"ok","input_tokens":2,"output_tokens":1}

def test_journal_caches_charges_and_fails_closed(tmp_path):
    backend=Stub();cfg={"binding":"x","budget":{"max_calls":1,"max_output_tokens":8}}
    j=Journal(tmp_path,cfg,backend,time.monotonic()+10)
    m=[{"role":"user","content":"x"}]
    j.call("r",m,4);j.call("r",m,4)
    assert len(backend.calls)==1
    with pytest.raises(BudgetExceeded): j.call("r",[{"role":"user","content":"y"}],4)
    j.state["calls"]["bad"]={"status":"RESERVED"};j.save()
    with pytest.raises(RuntimeError): Journal(tmp_path,cfg,backend,time.monotonic()+10)

def test_no_free_retry_or_budget_reset(tmp_path):
    class Failure:
        def request(self,*args): raise RuntimeError("disconnected")
    cfg={"binding":"x","budget":{"max_calls":3,"max_output_tokens":8}}
    j=Journal(tmp_path,cfg,Failure(),time.monotonic()+10)
    with pytest.raises(RuntimeError): j.call("x",[],4)
    assert len(j.state["calls"])==1
    assert next(iter(j.state["calls"].values()))["status"]=="ERROR"
    with pytest.raises(RuntimeError): Journal(tmp_path,cfg,Stub(),time.monotonic()+10)
    with pytest.raises(ValueError): Journal(tmp_path,{**cfg,"binding":"y"},Stub(),time.monotonic()+10)

def fixture():
    ids=["q"+str(i) for i in range(10)]
    return {"splits":{"evolve":ids[:2],"support":ids[2:4],"reference":ids[4:6],"final":ids[6:]},
            "tasks":{i:{"task_id":i,"prompt":"def f(x): # "+i,"entry_point":"f","atol":0,
                        "weak":[{"args":[1],"expected":"HIDDEN_"+i}],
                        "strong":[{"args":[2],"expected":"HIDDEN_"+i}]} for i in ids}}

class DoubleJournal:
    def __init__(self):
        self.state={"calls":{},"events":[]};self.payloads=[]
    def event(self,name,data): self.state["events"].append({"event":name,"data":data})
    def call(self,role,messages,tokens,temperature=0,nonce=""):
        self.payloads.append((role,messages))
        key=sha([role,messages,nonce])
        if role=="propose_editor": text=json.dumps({"propose":"new proposal rule","select":"new selection rule"})
        elif role=="propose_target":
            obj=json.loads(messages[-1]["content"])
            slot=obj["candidate_slot"]
            evolved=obj["instruction"]=="new proposal rule"
            text=json.dumps({"draft":("better" if evolved else "basic")+str(slot),"revise":"check"})
        elif role=="select":
            obj=json.loads(messages[-1]["content"])
            text=json.dumps({"selected":"c1" if obj["instruction"]=="new selection rule" else "c0"})
        else:
            text="def f(x): return 1" if "better1" in messages[-1]["content"] else "def f(x): return 0"
            if role=="task_revise" and "return 1" in messages[-1]["content"]: text="def f(x): return 1"
        self.state["calls"][key]={"status":"OK","result":{"text":text,"output_tokens":1,"input_tokens":1}}
        return text

def test_crossover_seals_all_decisions_before_hidden_audit(tmp_path):
    j=DoubleJournal()
    def grader(source,task,strength):
        if task["task_id"] in ["q4","q5","q6","q7","q8","q9"]:
            names=[e["event"] for e in j.state["events"]]
            assert "ALL_SELECTOR_DECISIONS_FROZEN" in names
        return {"pass":"return 1" in source,"status":"OK"}
    e=Engine(fixture(),{"study_id":"TEST_DOUBLE"},j,tmp_path,grader)
    result=e.run()
    assert result["phase"]=="FEASIBILITY_NOT_CONFIRMATORY"
    assert result["changed_editor"]
    assert set(result["cells"])=={"P0_S0","P0_S1","P1_S0","P1_S1"}
    assert result["cells"]["P1_S1"]>result["cells"]["P1_S0"]
    assert result["cells"]["P1_S0"]==result["cells"]["P0_S0"]
    for role,messages in j.payloads:
        encoded=json.dumps(messages)
        assert "HIDDEN_" not in encoded
        if role=="select":
            assert all(q not in encoded for q in ["q4","q5","q6","q7","q8","q9"])
            obj=json.loads(messages[-1]["content"])
            if obj["context"].startswith("probe"):
                assert not any(x in obj["context"] for x in ("P0","P1","S0","S1"))
    rows=json.loads((tmp_path/"cells.json").read_text())
    assert len(rows)==12
    assert (tmp_path/"sealed_selections.json").exists()
    assert j.state["events"][-1]["event"]=="COMPLETED"

def test_canonical_preparation_cannot_silently_change_pinned_asset(tmp_path):
    from rsi_mechanism.prepare import prepare,ASSET_SHA256
    assert len(ASSET_SHA256)==64 and all(c in "0123456789abcdef" for c in ASSET_SHA256)
    p=tmp_path/"cache/rsi-mechanism"
    p.mkdir(parents=True)
    (p/"HumanEvalPlus-Mini-v0.1.10.jsonl.gz").write_bytes(b"wrong asset")
    with pytest.raises(ValueError,match="hash mismatch"): prepare(tmp_path)

def test_budget_reservation_limits_output_before_backend_dispatch(tmp_path):
    b=Stub()
    j=Journal(tmp_path,{"binding":"x","budget":{"max_calls":4,"max_output_tokens":2}},b,time.monotonic()+10)
    with pytest.raises(BudgetExceeded): j.call("r",[],3)
    assert b.calls==[]
    assert j.state["calls"]=={}

def test_no_forced_fake_evolution_when_mutations_invalid(tmp_path):
    class Invalid(DoubleJournal):
        def call(self,role,*args,**kwargs):
            if role=="propose_editor": return '{"not_a_program":true}'
            return super().call(role,*args,**kwargs)
    e=Engine(fixture(),{"study_id":"TEST_DOUBLE"},Invalid(),tmp_path,
             lambda s,t,k:{"pass":False,"status":"OK"})
    frozen=e.evolve()
    assert not frozen["changed"]
    assert frozen["selected"]=="KEEP"
    assert frozen["evolved"]==INITIAL_EDITOR

def test_reference_choice_precedes_final_task_evaluation(tmp_path):
    j=DoubleJournal()
    def grader(source,task,strength):
        if task["task_id"] in ["q6","q7","q8","q9"]:
            assert "REFERENCE_CHOICES_FROZEN" in [e["event"] for e in j.state["events"]]
        return {"pass":False,"status":"OK"}
    e=Engine(fixture(),{"study_id":"TEST_DOUBLE"},j,tmp_path,grader)
    e.run()
    assert (tmp_path/"sealed_reference.json").exists()

def test_bindings_detect_model_and_source_changes_without_inference(tmp_path):
    from rsi_mechanism.run import load_binding,files_binding
    root=tmp_path
    for rel in ["src/rsi_mechanism","src/dev_eval","configs","manifests","cache/rsi-mechanism","model"]:
        (root/rel).mkdir(parents=True,exist_ok=True)
    for name in ["backend.py","supervision.py","common.py","store.py"]:
        (root/"src/dev_eval"/name).write_text("# pinned "+name)
    (root/"src/rsi_mechanism/core.py").write_text("# test double source")
    private=fixture()
    (root/"cache/rsi-mechanism/private_tasks-v1b.json").write_text(json.dumps(private))
    (root/"manifests/rsi-mechanism-v1b.json").write_text(json.dumps({"private_sha256":sha(private),"splits":private["splits"]}))
    model=root/"model/config.json";model.write_text("{}")
    st=model.stat()
    (root/"manifests/rsi-model-assets-v1.json").write_text(json.dumps({
        "model_revision":"fixed","files":[{"name":"config.json","size":st.st_size,"mtime_ns":st.st_mtime_ns}]}))
    (root/"configs/rsi-mechanism-feas-v1b.json").write_text(json.dumps({
        "model_path":str(root/"model"),"model_revision":"fixed","budget":{"wall_seconds":2,"max_calls":2,"max_output_tokens":16}}))
    _,_,binding=load_binding(root)
    (root/"src/dev_eval/backend.py").write_text("# changed source")
    assert sha(load_binding(root)[2])!=sha(binding)
    model.write_text("changed model")
    with pytest.raises(ValueError,match="model asset metadata changed"): load_binding(root)

def test_private_labels_tampering_invalidates_binding(tmp_path):
    from rsi_mechanism.run import load_binding
    root=tmp_path
    (root/"configs").mkdir();(root/"manifests").mkdir()
    (root/"cache/rsi-mechanism").mkdir(parents=True)
    (root/"configs/rsi-mechanism-feas-v1b.json").write_text("{}")
    (root/"manifests/rsi-mechanism-v1b.json").write_text(json.dumps({"private_sha256":"frozen"}))
    (root/"cache/rsi-mechanism/private_tasks-v1b.json").write_text(json.dumps({"changed":True}))
    with pytest.raises(ValueError,match="private task hash mismatch"): load_binding(root)

def test_proposer_schema_explicitly_targets_root_program(tmp_path):
    j=DoubleJournal()
    e=Engine(fixture(),{"study_id":"TEST_DOUBLE"},j,tmp_path,
             lambda s,t,k:{"pass":False,"status":"OK"})
    result=e.propose(INITIAL_EDITOR,INITIAL_EDITOR,"editor",0,["q0","q1"])
    assert result["valid"]
    role,messages=j.payloads[-1]
    assert 'REQUIRED ROOT KEYS: ["propose","select"]' in messages[0]["content"]
    assert "not the request wrapper" in messages[0]["content"]
    bad='{"candidate_slot":0,"current_program":{"propose":"x"}}'
    with pytest.raises(ValueError): program(strict_json(bad),"editor")

def test_reviewed_worst_case_fits_remaining_original_budget():
    from rsi_mechanism.engine import planned_max_calls
    cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/rsi-mechanism-feas-v1b.json").read_text())
    assert planned_max_calls(cfg)==203
    assert planned_max_calls(cfg)<=cfg["budget"]["max_calls"]
    assert cfg["budget"]["max_calls"]+sum(x["calls"] for x in cfg["prior_runs"].values())==256
    assert cfg["budget"]["max_output_tokens"]+sum(x["output_tokens"] for x in cfg["prior_runs"].values())==196608
