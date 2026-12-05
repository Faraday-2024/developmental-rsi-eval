from decimal import Decimal
import copy,json,os
import pytest
from dev_eval.common import digest,atomic_json
from dev_eval.scoring import numeric_answer,probability,arc_answer,score
from dev_eval.prompts import task,prediction
from dev_eval.stats import metrics,paired_bootstrap,fit_baselines,baseline_predict
from dev_eval.data import convert,sample_pools,load_plan
from dev_eval.store import Store,Budget,BudgetExceeded
from dev_eval.run import approved,preflight

def item(key="q",ds="gsm8k",role="test",question="Simple question"):
    choices=[] if ds=="gsm8k" else ["one","two"]
    return dict(key=key,dataset=ds,dataset_revision="TEST_DOUBLE",split="fixture",item_id=key,
        role=role,question=question,choices=choices,question_hash=digest(dict(question=question,choices=choices)))

def test_perfect():assert metrics([0,1],[0,1])["brier"]==0
def test_manual_constant():assert metrics([0,1],[.25,.25])["brier"]==.3125
def test_single_class():assert metrics([1,1],[.2,.8])["auroc"] is None
def test_auc_ties():assert metrics([0,1],[.5,.5])["auroc"]==.5
def test_ece_boundaries():
    m=metrics([0,0,1,1],[0,.1,.9,1])
    assert [x["count"] for x in m["bins"]]==[1,1,0,0,0,0,0,0,0,2]
    assert m["ece"]==pytest.approx(.05)
@pytest.mark.parametrize("p",[-.1,1.1,float("nan")])
def test_bad_metric(p):
    with pytest.raises(ValueError):metrics([0],[p])
def test_cluster_bootstrap():
    g={"a":[1,3],"b":[2,4]}
    m=paired_bootstrap(g,42,2000)
    assert m["delta_brier"]==2.5 and m["ci95"]==[2.,3.]
    assert m["n_records"]==4 and m["n_items"]==2 and paired_bootstrap(g,42,2000)==m
@pytest.mark.parametrize("raw,value",[("#### 1,000",1000),("work\n#### -2.5",-2.5),("#### 6/2",3),("#### 2e3",2000)])
def test_number(raw,value):assert Decimal(numeric_answer(raw))==Decimal(str(value))
@pytest.mark.parametrize("raw",["reasoning 42","#### 2 or 3","#### nan","#### 1/0","#### 1,00"])
def test_invalid_number(raw):assert numeric_answer(raw) is None
@pytest.mark.parametrize("raw,value",[("0",0),("1",1),(".5",.5),("0.82",.82),("1.000",1)])
def test_probability(raw,value):assert probability(raw)==value
@pytest.mark.parametrize("raw",["90%","p=0.8","nan","1.1","0.8 because yes","-0.1"])
def test_invalid_probability(raw):assert probability(raw) is None
def test_arc_source_numeric_label():
    rows=[dict(id="q",question="science",choices=dict(label=["1","2"],text=["one","two"]),answerKey="2")]
    public,gold=convert("arc","fixture","test",rows)
    assert gold["arc:test:q"]=="B"
    assert score(public[0],"#### B",gold["arc:test:q"])[1]==1
    assert arc_answer("#### C",2) is None
def test_answer_format_vs_wrong():
    assert score(item(),"reasoning 7","7")==(None,0,"answer_format")
    assert score(item(),"#### 8","7")==("8",0,None)
@pytest.mark.parametrize("field",["gold","answer","answerKey","rationale"])
def test_label_guard(field):
    with pytest.raises(ValueError):task(dict(item(),**{field:"SECRET_LABEL"}),512)
def test_contexts():
    with pytest.raises(ValueError):prediction(item(),"M1",512,"answer")
    with pytest.raises(ValueError):prediction(item(),"M2",512)
    assert "<FROZEN_ANSWER>" not in prediction(item(),"M1",512)
    assert prediction(item(),"M2",512,"FROZEN_SENTINEL").count("FROZEN_SENTINEL")==1
def test_sampling():
    pools={(ds,sp):[item(f"{ds}:{sp}:{i}",ds,question=f"{ds} {sp} {i}") for i in range(15)]
        for ds,sp in [("gsm8k","train"),("gsm8k","test"),("arc","validation"),("arc","test")]}
    c=dict(seed=42,samples=dict(smoke_per_dataset=2,gsm_dev=3,test_per_dataset=3))
    a=sample_pools(pools,c)
    assert a==sample_pools(pools,c)
    assert len(a)==13 and len({x["question_hash"] for x in a})==13
def test_plan_integrity(tmp_path):
    c={"test":True};a=item()
    (tmp_path/"public_items.jsonl").write_text(json.dumps(a)+"\n")
    atomic_json(tmp_path/"manifest.json",dict(config_sha256=digest(c),public_sha256=digest([a])))
    assert len(load_plan(tmp_path,c)[0])==1
    (tmp_path/"public_items.jsonl").write_text(json.dumps(dict(a,question="tampered"))+"\n")
    with pytest.raises(ValueError):load_plan(tmp_path,c)
def test_baseline_frozen_transfer():
    fit=fit_baselines([item(question="x"),item(question="long "*100)],[0,1]);before=copy.deepcopy(fit)
    assert baseline_predict(fit,item(ds="arc"))["B0"]==.5 and fit==before
def test_budget_reserve_and_resume(tmp_path):
    p=tmp_path/"budget.json";b=Budget(p,10)
    def call(seconds):
        assert seconds==5 and json.loads(p.read_text())["spent_seconds"]==5
        return 42
    assert b.invoke(call,5)==42
    assert Budget(p,10).state==b.state
    with pytest.raises(ValueError):Budget(p,11)
def test_hard_reservation(tmp_path):
    p=tmp_path/"budget.json";atomic_json(p,dict(limit_seconds=3,spent_seconds=3))
    with pytest.raises(BudgetExceeded):Budget(p,3).invoke(lambda _:None,1)
def row():return dict(model_id="TEST_DOUBLE",key="q",method="B2")
def test_journal_identity_dedup_lock(tmp_path):
    with Store(tmp_path,{"v":1}) as s:
        s.append(row())
        with pytest.raises(ValueError):s.append(row())
        with pytest.raises(FileExistsError):Store(tmp_path,{"v":1})
    with pytest.raises(ValueError):Store(tmp_path,{"v":2})
    with Store(tmp_path,{"v":1}) as s:assert len(s.records)==1
def test_tail_recovery(tmp_path):
    with Store(tmp_path,{}) as s:s.append(row())
    with (tmp_path/"raw.jsonl").open("ab") as f:f.write(b'{"partial":')
    with Store(tmp_path,{}) as s:
        assert len(s.records)==1 and len(s.meta["tail_recoveries"])==1
        assert (tmp_path/s.meta["tail_recoveries"][0]).read_bytes()==b'{"partial":'
def test_tail_without_newline(tmp_path):
    (tmp_path/"raw.jsonl").write_text(json.dumps(row()))
    with Store(tmp_path,{}) as s:s.append(dict(row(),method="M1"))
    assert len((tmp_path/"raw.jsonl").read_text().splitlines())==2
def test_live_lock_recovery_rejected(tmp_path):
    atomic_json(tmp_path/"active.lock",{"pid":os.getpid()})
    with pytest.raises(RuntimeError):Store(tmp_path,{},True)
def test_review(tmp_path):
    p=tmp_path/"approval.json";c={"budget":{"full_seconds":3600}}
    atomic_json(p,dict(approved=False))
    with pytest.raises(ValueError):approved(c,p)
    atomic_json(p,dict(approved=True,reviewer="TEST_DOUBLE",config_sha256=digest(c),gpu_hour_limit=1))
    approved(c,p)
    with pytest.raises(ValueError):approved(dict(budget=dict(full_seconds=7200)),p)
def test_no_gpu(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError,match="no model was loaded"):preflight([{"id":"Qwen/Qwen2.5-7B-Instruct"}])

def test_metric_empty_shape_mismatch():
    with pytest.raises(ValueError):metrics([],[.5])

def test_unambiguous_marked_arc_with_explanation():
    assert arc_answer("#### D. compression",4)=="D"
    assert arc_answer("D. compression",4)=="D"
    assert arc_answer("#### A\nExplanation.\n#### B",4) is None
    assert arc_answer("A. first\nB. second",4) is None

def test_explicit_boxed_and_nonfinal_markers():
    assert numeric_answer(r"The result is \boxed{7}.")=="7"
    assert numeric_answer("#### 42\nExplanation.")=="42"
    assert numeric_answer("#### 42\n#### 43") is None
    assert numeric_answer("incidental reasoning 42") is None

def test_explicit_final_conclusion_and_answer_heading():
    assert numeric_answer("Work.\n#### Numerical Answer:\n135")=="135"
    assert numeric_answer("Work.\nTherefore, the total number is 304.")=="304"
    assert numeric_answer("Work.\nI am unsure; the total may be 304.") is None
    assert numeric_answer("Work.\nTotal = 80 + 64 + 160") is None

def test_arc_explicit_conclusions_and_ambiguity():
    assert arc_answer("The correct answer is C. Explanation.",4)=="C"
    assert arc_answer("Therefore, the correct answer is:\n\nD. the supplements",4)=="D"
    assert arc_answer("A. one\nB. two\nTherefore:\nB. two",2)=="B"
    assert arc_answer("The answer is A. The final answer is B.",2) is None
    assert arc_answer("The component is endoplasmic reticulum (A).",2,["endoplasmic reticulum","mitochondria"])=="A"
    assert arc_answer("The component is mitochondria (A).",2,["endoplasmic reticulum","mitochondria"]) is None

def test_arc_boxed_letter_and_answer_colon():
    assert arc_answer(r"\boxed{B}",4)=="B"
    assert arc_answer("Answer: C",4)=="C"
    assert arc_answer(r"#### A. Text. \boxed{B}",4) is None
