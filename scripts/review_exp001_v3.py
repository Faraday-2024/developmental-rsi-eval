"""CPU-only review probes. Never starts a real model or creates approval files."""
from pathlib import Path
import collections,datetime,json,types,tempfile
from unittest.mock import patch
from dev_eval.common import read_json,atomic_json,digest,code_digest
from dev_eval.scoring import numeric_answer,arc_answer,score
from dev_eval.store import Store,Budget
from dev_eval.run import execute,approved

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/REVIEW-ONLY/exp001-v3-audit"
OUT.mkdir(parents=True,exist_ok=True)
def item(key,role="test",dataset="gsm8k"):
    q=key;choices=[] if dataset=="gsm8k" else ["one","two"]
    return dict(key=key,dataset=dataset,dataset_revision="REVIEW_TEST_DOUBLE",split="synthetic",
        item_id=key,role=role,question=q,choices=choices,question_hash=digest(dict(question=q,choices=choices)))
before=code_digest()
probes=[]
for name,ds,raw,gold in [
    ("negated_numeric","gsm8k","The answer is not 7.","7"),
    ("contradictory_numeric","gsm8k","#### 7\nThe final answer is 8.","7"),
    ("contradictory_option","arc","#### A\nThe final answer is B.","A"),
    ("refusal_with_echoed_options","arc","I cannot determine which option is correct. Therefore the choices are:\nA. one\nB. two","B")]:
    parsed,y,error=score(item(name,dataset=ds),raw,gold)
    probes.append(dict(case=name,input=raw,synthetic_gold=gold,expected_parsed=None,
        actual_parsed=parsed,actual_correctness=y,error=error,accepted_as_correct=(y==1)))
with tempfile.TemporaryDirectory(dir=OUT) as temporary:
    work=Path(temporary)
    config=read_json(ROOT/"configs/exp001-v3-formal3h.json")
    config["experiment_id"]="REVIEW_TEST_DOUBLE"
    config["samples"]=dict(gsm_dev=2,smoke_per_dataset=1,test_per_dataset=1)
    models=[dict(id="REVIEW_TEST_DOUBLE",revision="fixture")]
    config["models"]=models
    items=[item("REVIEW_DEV_0","dev"),item("REVIEW_DEV_1","dev"),item("REVIEW_TEST_0","test")]
    assets={"repositories":{"REVIEW_TEST_DOUBLE":dict(status="VERIFIED",revision="fixture",snapshot_path="NEVER_LOAD_A_MODEL")}}
    events=[]
    class Double:
        def __init__(self,*args):pass
        def start(self,*args):return dict(engine="REVIEW_TEST_DOUBLE")
        def close(self):pass
        def generate(self,prompt,cap,logprobs,timeout):
            if "REVIEW_TEST_0" in prompt:
                events.append(dict(baselines_present=(work/"run/baselines.json").exists()))
            return dict(text="#### 7" if logprobs else "0.5",mean_logprob=-.1 if logprobs else None,
                input_tokens=1,output_tokens=1,latency_ms=1.,peak_vram_bytes=None,finish_reason="stop")
    identity=dict(origin="TEST_DOUBLE",config_sha256=digest(config))
    with Store(work/"run",identity) as store:
        execute(config,items,{x["key"]:"7" for x in items},assets,models,"full",store,Budget(work/"run/budget.json",30),Double)
    phase=dict(test_calls=len(events),test_generation_before_baselines_frozen=any(not x["baselines_present"] for x in events),
        baselines_present_after_entire_run=(work/"run/baselines.json").exists())
    clock=[0.]
    with patch("dev_eval.store.time.monotonic",side_effect=lambda:clock[0]):
        budget=Budget(work/"wall-budget.json",10800)
        def one_second(limit):
            clock[0]+=1
            return True
        budget.invoke(one_second,120)
        clock[0]+=14400
        accepted=budget.invoke(one_second,120)
        time_proof=dict(virtual_elapsed_seconds=clock[0],charged_backend_seconds=budget.state["spent_seconds"],
            configured_limit_seconds=10800,second_call_admitted_after_wall_limit=accepted)
    formal=read_json(ROOT/"configs/exp001-v3-formal3h.json")
    wrong_review=dict(approved=True,reviewer="SYNTHETIC_MOCK_NOT_REAL_APPROVAL",config_sha256=digest(formal),
        gpu_hour_limit=3,code_sha256="WRONG_CODE_HASH",public_sha256="WRONG_DATA_HASH",review_status="FAIL")
    with patch("dev_eval.run.read_json",return_value=wrong_review):
        approved(formal,"MOCK_ONLY_NO_FILE")
    approval=dict(mock_only=True,real_approval_file_created=False,
        invalid_code_and_data_hashes_and_failed_review_were_accepted=True)
assert before==code_digest()
result=dict(scope="CPU_ONLY_REVIEW_TEST_DOUBLES_NO_REAL_MODEL_EXECUTION",
    reviewed_code_sha256=before,reviewed_config_sha256=digest(read_json(ROOT/"configs/exp001-v3-formal3h.json")),
    checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    scoring_counterexamples=probes,baseline_phase_proof=phase,budget_wall_proof=time_proof,
    approval_binding_proof=approval,production_code_modified=False,formal_model_generations=0)
atomic_json(OUT/"audit_evidence.json",result)
print(json.dumps(result,indent=2))
