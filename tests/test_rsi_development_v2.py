"""TEST_DOUBLE records only: gates, information projection and bounded dispatch."""
import json
from pathlib import Path
from rsi_mechanism.core import INITIAL_EDITOR, INITIAL_TARGETS
from rsi_development.study import Development, limits
from rsi_development.run import CappedLease


def data():
    ids=[f"dev{i}" for i in range(6)]
    return {"splits":{"evolve":ids},"tasks":{i:{"task_id":i,"prompt":"def f(x): ...",
            "entry_point":"f","strong":[{"args":["PRIVATE_INPUT_SENTINEL"],"expected":"PRIVATE_GOLD_SENTINEL"}]} for i in ids}}


class Double:
    def __init__(self, no_op=False):
        self.state={"calls":{},"events":[]};self.payloads=[];self.no_op=no_op
    def event(self,event,payload): self.state["events"].append({"event":event,"payload":payload})
    def call(self,role,messages,tokens,temperature=0,nonce=""):
        self.payloads.append((role,messages)); user=messages[-1]["content"]
        if role=="propose_editor":
            obj=json.loads(user);lens=obj["mechanism_to_explore"]
            text=json.dumps(INITIAL_EDITOR if self.no_op else {"propose":"new propose "+lens,"select":"new select "+lens})
        elif role=="propose_target":
            obj=json.loads(user);text=json.dumps({"draft":"patched "+obj["instruction"][:100],"revise":"patched "+obj["instruction"][:100]})
        elif role=="select":
            obj=json.loads(user);text=json.dumps({"selected":"c1" if obj["instruction"].startswith("new select") else "KEEP"})
        else: text="def f(x): return "+("1" if "patched" in user else "0")
        self.state["calls"][str(len(self.state["calls"]))]={"status":"OK","result":{"text":text,"output_tokens":1}}
        return text


def grade(source,task,strength):
    return {"status":"OK","pass":False,"passed_tests":3 if "return 1" in source else 2,"total_tests":4}


def test_exact_worst_case_and_no_hidden_labels_or_final_split(tmp_path):
    journal=Double();result=Development(data(),{"study_id":"TEST_DOUBLE"},journal,tmp_path,grade).run()
    assert limits()=={"max_calls":91,"max_output_tokens":51328}
    assert result["model_calls"]<=91 and result["phase"]=="DEVELOPMENT_ONLY_NOT_RSI_EVIDENCE"
    assert not result["final_split_exists"] and not result["grants_formal_execution"]
    all_prompts=json.dumps(journal.payloads)
    assert "PRIVATE_GOLD_SENTINEL" not in all_prompts and "PRIVATE_INPUT_SENTINEL" not in all_prompts
    for role,messages in journal.payloads:
        if role in ("propose_editor","propose_target"):
            assert len(json.loads(messages[-1]["content"])["development_feedback"]["development_outcomes"])==6
        if role=="select":
            obj=json.loads(messages[-1]["content"])
            assert set(obj)=={"instruction","candidates","context"}
            assert all("editor" not in c for c in obj["candidates"])
    assert any(v["stable_selection_behavior_differs"] for v in result["components"].values())


def test_ceiling_stops_before_proposal_dispatch(tmp_path):
    journal=Double()
    full=lambda *args:{"status":"OK","pass":True,"passed_tests":4,"total_tests":4}
    result=Development(data(),{},journal,tmp_path,full).run()
    assert "BASELINE_DEVELOPMENT_CEILING" in result["issues"]
    assert len(journal.payloads)==12
    assert all(role.startswith("task_") for role,_ in journal.payloads)


def test_operational_failure_stops_without_rescoring_as_logic_error(tmp_path):
    journal=Double()
    rejected=lambda *args:{"status":"REJECTED","pass":False,"error":"AST restriction"}
    result=Development(data(),{},journal,tmp_path,rejected).run()
    assert "BASELINE_EXECUTION_INCOMPATIBLE" in result["issues"]
    assert result["baseline"]["development_outcomes"][0]["status"]=="REJECTED"
    assert len(journal.payloads)==12


def test_textual_noop_cannot_pass_intervention_gate(tmp_path):
    result=Development(data(),{},Double(no_op=True),tmp_path,grade).run()
    assert "NO_JOINT_OBSERVED_P_S_INTERVENTION" in result["issues"]
    assert all(not v["propose_text"] and not v["select_text"] for v in result["components"].values())


def test_identical_selector_behavior_cannot_pass_by_paraphrase(tmp_path):
    class Same(Double):
        def call(self,role,*args,**kwargs):
            value=super().call(role,*args,**kwargs)
            return '{"selected":"KEEP"}' if role=="select" else value
    result=Development(data(),{},Same(),tmp_path,grade).run()
    assert "NO_JOINT_OBSERVED_P_S_INTERVENTION" in result["issues"]


def test_revision_deadline_is_capped_without_resetting_shared_ledger(tmp_path):
    clock=[100.]
    lease=CappedLease(tmp_path/"budget.json",7200,"TEST_DOUBLE",clock=lambda:clock[0])
    assert lease.reserve()==1000
    clock[0]+=25
    state=lease.finish("COMPLETED")
    assert state["limit_seconds"]==7200 and state["spent_seconds"]==25


def test_length_contract_rejected_before_candidate_evaluation(tmp_path):
    class Long(Double):
        def call(self,role,*args,**kwargs):
            value=super().call(role,*args,**kwargs)
            return json.dumps({"propose":"x"*241,"select":"y"}) if role=="propose_editor" else value
    result=Development(data(),{},Long(),tmp_path,grade).run()
    assert not result["components"]
