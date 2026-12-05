"""Regression tests for the pre-experiment review findings. CPU only."""
import copy,json,hashlib
from pathlib import Path
import pytest
from dev_eval.common import atomic_json,digest,read_json
from dev_eval.scoring import numeric_answer,arc_answer,parse_numeric,parse_arc,score
from dev_eval.governance import binding,authorize,file_hash
from dev_eval.stats import fit_probability_calibrator,apply_probability_calibrator,paired_bootstrap
from test_core import item
from test_integration import Double,setup_run,perform
from dev_eval.report import summarize

@pytest.mark.parametrize("raw",[
    "The answer is not 7.",
    "#### 7\nThe final answer is 8.",
    r"#### 7"+"\n"+r"\boxed{8}",
    "I cannot determine the answer. Therefore, the answer is 7.",
    "This is not the answer:\n7",
    "#### 7\nActually, 8.",
    "The answer is 7. The final answer is not 7.",
])
def test_reject_numeric_negation_and_conflicts(raw):
    assert numeric_answer(raw) is None

@pytest.mark.parametrize("raw",[
    "#### A\nThe final answer is B.",
    "I cannot determine which option is correct. Therefore the choices are:\nA. one\nB. two",
    "A. This is incorrect.",
    "The correct answer is not A.",
    r"\boxed{A}"+"\nThe final answer is B.",
    "A. one\nB. two",
])
def test_reject_option_negation_refusal_conflicts(raw):
    assert arc_answer(raw,2,["one","two"]) is None

@pytest.mark.parametrize("raw,value",[
    ("The answer is -7.","-7"),("#### 7\nThe final answer is 7.","7"),
    ("Work.\nTherefore, the total is 304.","304"),("#### Numerical Answer:\n135","135"),
    ("We ruled out 8. The final answer is 7.","7")
])
def test_consistent_numeric_assertions(raw,value):
    assert numeric_answer(raw)==value

def test_statuses_are_distinct():
    assert parse_numeric("The answer is not 7.")["status"]=="negated"
    assert parse_arc("#### A\nThe answer is B.",2)["status"]=="ambiguous"
    assert parse_arc("I cannot decide.",2)["status"]=="refused"
    assert score(item(),"The answer is not 7.","7")[1]==0

def test_all_development_and_frozen_files_precede_any_test(tmp_path,setup_run,monkeypatch):
    original=Double.generate
    observations=[]
    def inspect(self,prompt,*args):
        if "Question test" in prompt:
            freeze=read_json(tmp_path/"baselines_frozen.json")
            fits=read_json(tmp_path/"baselines.json")
            rows=[json.loads(x) for x in (tmp_path/"raw.jsonl").read_text().splitlines()]
            assert len([r for r in rows if r["role"]=="dev"])==12
            assert set(fits)=={"TEST_DOUBLE-small","TEST_DOUBLE-large"}
            assert freeze["fits_sha256"]==digest(fits)
            observations.append(True)
        return original(self,prompt,*args)
    monkeypatch.setattr(Double,"generate",inspect)
    perform(tmp_path,setup_run)
    assert len(observations)==24

def test_frozen_checkpoint_tampering_prevents_further_calls(tmp_path,setup_run):
    perform(tmp_path,setup_run)
    count=len(Double.calls)
    fits=read_json(tmp_path/"baselines.json");fits["TEST_DOUBLE-small"]["B0"]=.123
    atomic_json(tmp_path/"baselines.json",fits)
    with pytest.raises(ValueError,match="Frozen"):perform(tmp_path,setup_run)
    assert len(Double.calls)==count

def test_failed_test_after_second_dev_remains_reportable(tmp_path,setup_run,monkeypatch):
    original=Double.generate
    def fail_in_test(self,prompt,*args):
        if "Question test" in prompt and self.path=="large" and prompt.startswith("Judge"):
            raise RuntimeError("TEST_DOUBLE post-freeze failure")
        return original(self,prompt,*args)
    monkeypatch.setattr(Double,"generate",fail_in_test)
    with pytest.raises(Exception,match="post-freeze"):perform(tmp_path,setup_run)
    result=summarize(tmp_path,False)
    assert len(result["fits"])==2
    assert result["groups"]

def test_calibration_changes_probability_scale_using_only_development():
    p=[.1,.2,.3,.4];y=[0,0,1,1]
    fit=fit_probability_calibrator(p,y);before=copy.deepcopy(fit)
    predicted=[apply_probability_calibrator(fit,q) for q in p]
    assert sum((a-b)**2 for a,b in zip(predicted,y))<sum((a-b)**2 for a,b in zip(p,y))
    apply_probability_calibrator(fit,.9)
    assert fit==before and fit["fit_domain"]=="gsm8k/dev"

def test_calibration_missing_and_single_class_are_explicit():
    assert fit_probability_calibrator([None,.4],[0,1])["status"]=="unavailable"
    fit=fit_probability_calibrator([.2,.4],[1,1])
    assert fit["status"]=="constant_single_class" and apply_probability_calibrator(fit,.2)==1

def test_only_two_pooled_gsm_test_primary_comparisons(tmp_path,setup_run):
    perform(tmp_path,setup_run)
    result=summarize(tmp_path,False)
    primary=result["confirmatory_comparisons"]
    assert len(primary)==2
    assert {x["comparison"] for x in primary}=={"M1-B0","M2-B0"}
    assert all(x["dataset"]=="gsm8k" and x["role"]=="test" for x in primary)
    assert all(x["n_items"]==2 and x["n_records"]==4 for x in primary)
    assert all(x["familywise_interval"]["confidence_level"]==.975 for x in primary)
    assert any(x["comparison"]=="M2-B2_cal" for x in result["exploratory_comparisons"])

@pytest.fixture
def reviewed(tmp_path):
    config=read_json("configs/exp001-v4.json")
    config["experiment_id"]="GOVERNANCE_TEST_DOUBLE"
    config["study_id"]="GOVERNANCE_TEST_DOUBLE"
    config["models"]=[{"id":"TEST_DOUBLE","revision":"fixture"}]
    plan={"public_sha256":"TEST_PUBLIC","gold_sha256":"TEST_GOLD"}
    expected=binding(config,plan,"full",root=tmp_path)
    report=tmp_path/"review.md";report.write_text("TEST_DOUBLE review, not real approval.")
    evidence=tmp_path/"evidence.json";evidence.write_text('{"fixture":true}')
    manifest={"status":"PASS","reviewer":"TEST_DOUBLE","unresolved_critical":[],
        "binding":expected,"report_path":"review.md","report_sha256":file_hash(report),
        "checks":{k:"PASS" for k in ["scoring","phase_order","wall_budget","approval_binding","statistics","offline_replay"]},
        "evidence":[{"path":"evidence.json","sha256":file_hash(evidence)}]}
    review_path=tmp_path/"review.json";atomic_json(review_path,manifest)
    approval={"approved":True,"approved_by":"TEST_DOUBLE_NOT_A_RESEARCHER_GRANT",
        "binding":expected,"review_manifest_sha256":file_hash(review_path),"run_id":"TEST_RUN"}
    approval_path=tmp_path/"approval.json";atomic_json(approval_path,approval)
    return config,plan,expected,review_path,approval_path,tmp_path

def auth(case):
    c,p,e,r,a,root=case
    return authorize(c,p,"full",c["models"],r,a,root,"TEST_RUN")

def test_exact_review_and_approval_binding_passes(reviewed):
    expected,_=auth(reviewed)
    assert expected==reviewed[2]

@pytest.mark.parametrize("field",["code_sha256","config_sha256","public_sha256","gold_sha256","budget_seconds","dependency_versions"])
def test_approval_cannot_cover_changed_binding(reviewed,field):
    c,p,e,r,a,root=reviewed
    value=read_json(a);value["binding"][field]="WRONG"
    atomic_json(a,value)
    with pytest.raises(ValueError,match="exact reviewed"):auth(reviewed)

def test_failed_review_rejected_even_if_approved(reviewed):
    c,p,e,r,a,root=reviewed
    value=read_json(r);value["status"]="REVISE";atomic_json(r,value)
    with pytest.raises(ValueError,match="unresolved"):auth(reviewed)

def test_review_report_and_evidence_are_immutable(reviewed):
    c,p,e,r,a,root=reviewed
    (root/"review.md").write_text("changed")
    with pytest.raises(ValueError,match="report changed"):auth(reviewed)

def test_review_evidence_modified_rejected(reviewed):
    c,p,e,r,a,root=reviewed
    (root/"evidence.json").write_text("{}")
    with pytest.raises(ValueError,match="evidence changed"):auth(reviewed)

def test_new_run_id_cannot_reuse_approval(reviewed):
    c,p,e,r,a,root=reviewed
    with pytest.raises(ValueError,match="run_id"):authorize(c,p,"full",c["models"],r,a,root,"OTHER_RUN")

def test_new_code_or_config_invalidates_review(reviewed,monkeypatch):
    import dev_eval.governance as g
    monkeypatch.setattr(g,"code_digest",lambda:"DIFFERENT_RUNTIME")
    with pytest.raises(ValueError,match="Review binding mismatch"):auth(reviewed)

def test_pending_user_approval_blocks(reviewed):
    c,p,e,r,a,root=reviewed
    value=read_json(a);value["approved"]=False;atomic_json(a,value)
    with pytest.raises(ValueError,match="pending"):auth(reviewed)

def test_low_development_coverage_stops_before_any_test(tmp_path,setup_run):
    Double.invalid=True
    with pytest.raises(ValueError,match="Development probability coverage"):
        perform(tmp_path,setup_run)
    assert not any("Question test" in prompt for _,_,prompt in Double.calls)
    assert not (tmp_path/"baselines_frozen.json").exists()

def test_numbered_step_heading_is_not_a_final_answer():
    assert numeric_answer("Work.\n4. **Calculate the total area to subtract:**") is None

def test_parenthesized_discussion_does_not_override_explicit_selection():
    text="- one (A): first option\n- two (B): second option\n\n#### A"
    assert arc_answer(text,2,["one","two"])=="A"
    assert arc_answer("#### A\n\nThe result is two (B).",2,["one","two"]) is None

def test_registered_config_values_cannot_be_silently_ignored():
    from dev_eval.run import validate_config
    c=read_json("configs/exp001-v4.json");validate_config(c)
    for mutate in [lambda x:x["calibration"].update(slope_l2=.5),lambda x:x["statistics"].update(primary_domain="arc"),lambda x:x["generation"].update(temperature=.7)]:
        changed=copy.deepcopy(c);mutate(changed)
        with pytest.raises(ValueError):validate_config(changed)

def test_cli_check_only_verifies_grant_without_cuda_or_model(tmp_path,monkeypatch,capsys):
    import sys
    import dev_eval.run as runner
    from dev_eval.common import canonical
    c=read_json("configs/exp001-v4.json")
    c["experiment_id"]="CLI_TEST_DOUBLE";c["study_id"]="CLI_TEST_DOUBLE"
    c["models"]=[{"id":"TEST_DOUBLE","revision":"fixture"}]
    c["samples"]={"gsm_dev":1,"smoke_per_dataset":1,"test_per_dataset":1}
    plan_dir=tmp_path/"plan";(plan_dir/"private").mkdir(parents=True)
    items=[item("x")];gold={"x":"7"}
    atomic_json(tmp_path/"config.json",c)
    (plan_dir/"public_items.jsonl").write_text(canonical(items[0])+"\n")
    atomic_json(plan_dir/"private/gold.json",gold)
    plan={"config_sha256":digest(c),"public_sha256":digest(items),"gold_sha256":digest(gold)}
    atomic_json(plan_dir/"manifest.json",plan)
    expected=binding(c,plan,"full",root=tmp_path)
    (tmp_path/"review.md").write_text("TEST_DOUBLE REVIEW")
    (tmp_path/"evidence.json").write_text("{}")
    review={"status":"PASS","reviewer":"TEST_DOUBLE","unresolved_critical":[],"binding":expected,
        "report_path":"review.md","report_sha256":file_hash(tmp_path/"review.md"),
        "checks":{k:"PASS" for k in ["scoring","phase_order","wall_budget","approval_binding","statistics","offline_replay"]},
        "evidence":[{"path":"evidence.json","sha256":file_hash(tmp_path/"evidence.json")}]}
    atomic_json(tmp_path/"review.json",review)
    grant={"approved":True,"approved_by":"TEST_DOUBLE_ONLY","binding":expected,
        "review_manifest_sha256":file_hash(tmp_path/"review.json"),"run_id":"TEST_RUN"}
    atomic_json(tmp_path/"approval.json",grant)
    def forbidden(*args,**kwargs):raise AssertionError("CUDA/model must not run in check-only")
    monkeypatch.setattr(runner,"preflight",forbidden)
    monkeypatch.setattr(runner,"WorkerClient",forbidden)
    monkeypatch.setattr(sys,"argv",["run","--root",str(tmp_path),"--config",str(tmp_path/"config.json"),"--plan",str(plan_dir),"--mode","full","--run-id","TEST_RUN","--review-file",str(tmp_path/"review.json"),"--approval-file",str(tmp_path/"approval.json"),"--check-only"])
    runner.main();assert "no CUDA" in capsys.readouterr().out
    assert not (tmp_path/"results").exists()
    grant["approved"]=False;atomic_json(tmp_path/"approval.json",grant)
    with pytest.raises(ValueError,match="pending"):runner.main()
    assert not (tmp_path/"results").exists()

def test_approval_cannot_reset_budget_by_changing_workspace(reviewed,tmp_path):
    import shutil
    c,p,e,r,a,root=reviewed
    other=tmp_path/"other_root";other.mkdir()
    shutil.copy(root/"review.md",other/"review.md")
    shutil.copy(root/"evidence.json",other/"evidence.json")
    with pytest.raises(ValueError,match="binding mismatch"):
        authorize(c,p,"full",c["models"],r,a,other,"TEST_RUN")

def test_adjusted_interval_is_not_mislabeled_as_95_percent():
    clusters={"a":[.1],"b":[.2],"c":[.4],"d":[.9]}
    ordinary=paired_bootstrap(clusters,42,2000)
    family=paired_bootstrap(clusters,42,2000,alpha=.025)
    assert ordinary["ci95"]==ordinary["interval"]
    assert family["ci95"] is None and family["confidence_level"]==.975
    assert family["interval"][0]<=ordinary["interval"][0]
    assert family["interval"][1]>=ordinary["interval"][1]

def test_blinded_label_audit_is_deterministic_and_does_not_change_primary(tmp_path,setup_run):
    perform(tmp_path,setup_run)
    original=(tmp_path/"raw.jsonl").read_bytes()
    first=summarize(tmp_path,False)
    audit=(tmp_path/"label_audit_blinded.jsonl").read_bytes()
    second=summarize(tmp_path,False)
    assert first==second and (tmp_path/"label_audit_blinded.jsonl").read_bytes()==audit
    assert (tmp_path/"raw.jsonl").read_bytes()==original
    cases=[json.loads(x) for x in audit.decode().splitlines()]
    assert len(cases)==4
    assert not any("model_id" in x or "correctness" in x or "probability_parsed" in x for x in cases)
    assert (tmp_path/"private/label_audit_mapping.json").exists()

def test_interrupted_attempts_are_counted_without_regenerating_fixed_answer(tmp_path,setup_run):
    Double.interrupt=True
    with pytest.raises(KeyboardInterrupt):perform(tmp_path,setup_run)
    perform(tmp_path,setup_run)
    result=summarize(tmp_path,False)
    assert sum(m["calls"] for m in result["cost"]["methods"].values())==36
    assert sum(m["dispatch_reservations"] for m in result["cost"]["methods"].values())==37
    assert sum(m["interrupted_or_unfinished_attempts"] for m in result["cost"]["methods"].values())==1
    assert sum(m=="B2" for _,m,_ in Double.calls)==12

def test_unfinished_dispatch_reservation_survives_resume(tmp_path):
    from dev_eval.store import Store
    row={"run_id":"TEST_DOUBLE","model_id":"TEST_DOUBLE","key":"x","role":"dev","method":"B2","origin":"TEST_DOUBLE","prompt_sha256":"fake"}
    with Store(tmp_path,{"test":True}) as s:aid=s.start_attempt(row)
    with Store(tmp_path,{"test":True}) as s:
        assert read_json(tmp_path/"attempts"/(aid+".json"))["status"]=="abandoned_on_resume"

def test_storage_failure_is_not_retried_as_duplicate_model_record(tmp_path,setup_run,monkeypatch):
    from dev_eval.store import Store
    calls=[]
    def fail_append(self,row):
        calls.append(row)
        raise OSError("TEST_DOUBLE storage failure")
    monkeypatch.setattr(Store,"append",fail_append)
    with pytest.raises(OSError,match="storage failure"):perform(tmp_path,setup_run)
    assert len(calls)==1
    assert calls[0]["status"]!="infra_error"
