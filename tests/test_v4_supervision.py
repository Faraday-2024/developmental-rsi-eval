"""Real CPU subprocess tests for whole-run deadlines and orphan cleanup. No model."""
import multiprocessing as mp,os,signal,subprocess,time
from pathlib import Path
import pytest
from dev_eval.common import read_json
from dev_eval.store import BudgetExceeded
from dev_eval.supervision import WallBudget,supervised,arm_parent_death

def _live(pid):
    try:
        state=Path(f"/proc/{pid}/stat").read_text().split()[2]
        return state!="Z"
    except FileNotFoundError:return False

def _wait(path,seconds=8):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        if Path(path).exists():return int(Path(path).read_text())
        time.sleep(.02)
    raise AssertionError("CPU child did not start")

def _short(payload,deadline):
    time.sleep(.05)
    Path(payload["out"]).write_text("done")

def _armed_worker(path,parent):
    arm_parent_death(parent)
    Path(path).write_text(str(os.getpid()))
    time.sleep(30)

def _hang_with_worker(payload,deadline):
    Path(payload["runner"]).write_text(str(os.getpid()))
    context=mp.get_context("spawn")
    worker=context.Process(target=_armed_worker,args=(payload["worker"],os.getpid()))
    worker.start()
    time.sleep(30)

def _outer(payload):
    lease=WallBudget(payload["ledger"],20,"PARENT_DEATH_TEST")
    supervised(_hang_with_worker,payload,lease)

def test_wall_budget_accounts_waits_between_operations(tmp_path):
    now=[0.]
    lease=WallBudget(tmp_path/"wall.json",10800,"CLOCK_TEST",clock=lambda:now[0])
    lease.reserve()
    now[0]=14402
    with pytest.raises(BudgetExceeded):lease.ensure_time()
    lease.finish("BUDGET_STOP")
    assert read_json(tmp_path/"wall.json")["spent_seconds"]==14402

def test_resume_and_new_run_cannot_reset_study_budget(tmp_path):
    now=[0.]
    path=tmp_path/"wall.json"
    first=WallBudget(path,10,"SAME_STUDY",clock=lambda:now[0]);first.reserve()
    now[0]=4;first.finish("INTERRUPTED")
    second=WallBudget(path,10,"SAME_STUDY",clock=lambda:now[0])
    assert second.remaining==6
    second.reserve();now[0]=7;second.finish("COMPLETED")
    assert read_json(path)["spent_seconds"]==7
    with pytest.raises(ValueError):WallBudget(path,11,"SAME_STUDY")

def test_hard_crash_reservation_is_not_refunded(tmp_path):
    path=tmp_path/"wall.json"
    first=WallBudget(path,10,"CRASH_TEST");first.reserve()
    first.close()  # Simulate lost supervisor, leaving the durable reservation.
    assert read_json(path)["spent_seconds"]==10
    with pytest.raises(BudgetExceeded):WallBudget(path,10,"CRASH_TEST")

def test_normal_cpu_process_finishes_and_refunds_lease(tmp_path):
    lease=WallBudget(tmp_path/"wall.json",5,"NORMAL")
    supervised(_short,{"out":str(tmp_path/"result")},lease)
    state=read_json(tmp_path/"wall.json")
    assert (tmp_path/"result").read_text()=="done"
    assert 0<state["spent_seconds"]<5 and state["sessions"][-1]["outcome"]=="COMPLETED"

def test_timeout_terminates_entire_cpu_worker_group(tmp_path):
    payload={k:str(tmp_path/k) for k in ["runner","worker"]}
    lease=WallBudget(tmp_path/"wall.json",2,"TIMEOUT")
    started=time.monotonic()
    with pytest.raises(BudgetExceeded):supervised(_hang_with_worker,payload,lease)
    assert time.monotonic()-started<5
    for key in ["runner","worker"]:
        pid=_wait(payload[key])
        until=time.monotonic()+2
        while _live(pid) and time.monotonic()<until:time.sleep(.02)
        assert not _live(pid)
    assert read_json(tmp_path/"wall.json")["sessions"][-1]["outcome"]=="BUDGET_STOP"

def test_supervisor_death_kills_runner_and_armed_worker(tmp_path):
    payload={k:str(tmp_path/k) for k in ["runner","worker","ledger"]}
    context=mp.get_context("spawn")
    outer=context.Process(target=_outer,args=(payload,))
    outer.start()
    runner=worker=None
    try:
        runner=_wait(payload["runner"])
        worker=_wait(payload["worker"])
        os.kill(outer.pid,signal.SIGKILL)
        outer.join(2)
        until=time.monotonic()+3
        while (_live(runner) or _live(worker)) and time.monotonic()<until:time.sleep(.02)
        assert not _live(runner) and not _live(worker)
        assert read_json(payload["ledger"])["spent_seconds"]==20
        with pytest.raises(BudgetExceeded):
            WallBudget(payload["ledger"],20,"PARENT_DEATH_TEST",recover_lock=True)
    finally:
        if outer.is_alive():outer.kill();outer.join(2)
        for pid in [runner,worker]:
            if pid and _live(pid):
                os.kill(pid,signal.SIGKILL)

def test_actual_worker_entry_fails_before_model_load_without_visible_cuda(monkeypatch):
    from dev_eval.backend import WorkerClient,InferenceError
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    client=WorkerClient("TEST_PATH_MUST_NEVER_LOAD_WEIGHTS",{"seed":42,"max_context_tokens":4096})
    try:
        with pytest.raises(InferenceError,match="CUDA GPU unavailable"):
            client.start(15)
    finally:client.close()
    assert not client.process.is_alive()
