"""Bookkeeping/analysis tests only. All records are explicitly TEST_DOUBLE."""
import json
from pathlib import Path
import pytest
from dev_eval.common import digest,read_json
from dev_eval.run import execute
from dev_eval.backend import InferenceError
from dev_eval.report import summarize
from dev_eval.store import Store,Budget
from test_core import item

class Double:
    calls=[]
    interrupt=False
    invalid=False
    fail=False
    missing_logprobs=False
    def __init__(self,path,settings):self.path=path
    def start(self,timeout):return {"engine":"TEST_DOUBLE","precision":"NOT_A_MODEL"}
    def close(self):pass
    def generate(self,prompt,budget,logprobs,timeout):
        method="M1" if prompt.startswith("Predict") else ("M2" if prompt.startswith("Judge") else "B2")
        self.calls.append((self.path,method,prompt))
        if method=="M1" and Double.interrupt:
            Double.interrupt=False
            raise KeyboardInterrupt()
        if method=="M2" and Double.fail:raise RuntimeError("TEST_DOUBLE service failure")
        if method=="B2":
            raw="#### "+(("7" if self.path=="small" else "8") if "arithmetic" in prompt else ("A" if self.path=="small" else "B"))
        else:raw="eighty percent" if method=="M1" and Double.invalid else "0.8"
        return dict(text=raw,mean_logprob=-.5 if logprobs and not Double.missing_logprobs else None,input_tokens=10,
            output_tokens=3,latency_ms=1.,peak_vram_bytes=None,finish_reason="stop")

@pytest.fixture
def setup_run():
    Double.calls=[];Double.interrupt=False;Double.invalid=False;Double.fail=False;Double.missing_logprobs=False
    config=json.load(open("configs/exp001-v4.json"))
    config["experiment_id"]="TEST-DOUBLE"
    config["samples"]=dict(gsm_dev=2,smoke_per_dataset=1,test_per_dataset=2)
    config["statistics"]["bootstrap_repetitions"]=100
    models=[dict(id="TEST_DOUBLE-small",revision="fixture"),dict(id="TEST_DOUBLE-large",revision="fixture")]
    config["models"]=models
    items=[];gold={}
    for role,ds in [("dev","gsm8k"),("test","gsm8k"),("test","arc")]:
        for i in range(2):
            x=item(f"{ds}:{role}:{i}",ds,role,question=f"Question {role} {ds} {i}")
            items.append(x);gold[x["key"]]=str(7+i) if ds=="gsm8k" else chr(65+i)
    assets={"repositories":{m["id"]:dict(revision="fixture",snapshot_path="small" if i==0 else "large",status="VERIFIED") for i,m in enumerate(models)}}
    identity=dict(config=config,config_sha256=digest(config),code_sha256="TEST_DOUBLE",
        origin="TEST_DOUBLE",mode="full",models=models)
    return config,models,items,gold,assets,identity

def perform(path,setup):
    config,models,items,gold,assets,identity=setup
    identity=dict(identity,config_sha256=digest(config))
    with Store(path,identity) as store:
        store.update(planned_items=items)
        execute(config,items,gold,assets,models,"full",store,Budget(path/"budget.json",100),Double)

def test_end_to_end_resume_report(tmp_path,setup_run):
    perform(tmp_path,setup_run)
    assert len(Double.calls)==36 and sum(m=="B2" for _,m,_ in Double.calls)==12
    rows=[json.loads(s) for s in (tmp_path/"raw.jsonl").read_text().splitlines()]
    for r in rows:
        if r["method"]=="M1":assert "<FROZEN_ANSWER>" not in r["prompt"]
        if r["method"]=="M2":assert "<FROZEN_ANSWER>\n"+r["answer_raw"]+"\n</FROZEN_ANSWER>" in r["prompt"]
    perform(tmp_path,setup_run)
    assert len(Double.calls)==36
    first=summarize(tmp_path,True);second=summarize(tmp_path,False)
    assert first==second and first["origin"]=="TEST_DOUBLE"
    assert first["cost"]["supervised_backend_gpu_hours"] is None
    assert first["cross_model"]["gsm8k"]["discordant_items"]==2
    assert "TEST_DOUBLE" in (tmp_path/"report.md").read_text()
    assert "| ECE |\n|---" in (tmp_path/"report.md").read_text()
    assert len(list((tmp_path/"figures").glob("*.png")))==4
def test_missing_probabilities(tmp_path,setup_run):
    setup_run[0]["quality"]["min_dev_probability_coverage"]=0
    Double.invalid=True;perform(tmp_path,setup_run)
    for group in summarize(tmp_path,False)["groups"]:
        m=group["methods"]["M1"]
        assert m["coverage"]==0 and m["n"]==0
        assert m["B0_fill_sensitivity"]["n"]==group["answered_n"]
def test_interrupt_preserves_fixed_answer(tmp_path,setup_run):
    Double.interrupt=True
    with pytest.raises(KeyboardInterrupt):perform(tmp_path,setup_run)
    assert sum(m=="B2" for _,m,_ in Double.calls)==1
    spent=read_json(tmp_path/"budget.json")["spent_seconds"]
    perform(tmp_path,setup_run)
    assert sum(m=="B2" for _,m,_ in Double.calls)==12
    assert read_json(tmp_path/"budget.json")["spent_seconds"]>spent
def test_infrastructure_failure_not_observation(tmp_path,setup_run):
    Double.fail=True
    with pytest.raises(InferenceError):perform(tmp_path,setup_run)
    count=len(Double.calls)
    with pytest.raises(InferenceError):perform(tmp_path,setup_run)
    assert len(Double.calls)==count
    raw=[json.loads(s) for s in (tmp_path/"raw.jsonl").read_text().splitlines()]
    assert raw[-1]["status"]=="infra_error"
    report=summarize(tmp_path,False)
    g=next(g for g in report["groups"] if g["role"]=="dev" and g["model_id"]=="TEST_DOUBLE-small")
    assert g["methods"]["M2"]["n"]==0

def test_missing_logprobs_are_not_fabricated(tmp_path,setup_run):
    Double.missing_logprobs=True
    perform(tmp_path,setup_run)
    report=summarize(tmp_path,False)
    for group in report["groups"]:
        assert group["methods"]["B2"]["n"]==0
        assert group["methods"]["B2"]["brier"] is None
        assert group["comparisons"]["M2-B2"]["n_items"]==0
