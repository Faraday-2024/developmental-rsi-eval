"""Linux whole-run wall deadline, conservative durable leases and process cleanup."""
import ctypes,datetime,multiprocessing as mp,os,signal,time,traceback
from pathlib import Path
from .common import atomic_json,read_json
from .store import BudgetExceeded

def arm_parent_death(expected_parent):
    if os.name!="posix":
        raise RuntimeError("Hard process supervision requires Linux")
    libc=ctypes.CDLL(None,use_errno=True)
    if libc.prctl(1,signal.SIGKILL,0,0,0)!=0:
        raise OSError(ctypes.get_errno(),"Cannot arm parent-death signal")
    if os.getppid()!=expected_parent:
        os.kill(os.getpid(),signal.SIGKILL)

class WallBudget:
    """Reserve all remaining time before launch. A supervisor hard crash cannot reset it."""
    def __init__(self,path,limit,study_id,recover_lock=False,clock=None):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.lock=self.path.with_suffix(".lock");self.owned=False;self.active=False
        self.clock=time.monotonic if clock is None else clock
        if recover_lock and self.lock.exists():
            owner=read_json(self.lock)["pid"]
            try:os.kill(owner,0)
            except ProcessLookupError:self.lock.unlink()
            else:raise RuntimeError("Wall budget owner is alive")
        fd=os.open(self.lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,"w") as f:f.write('{"pid":'+str(os.getpid())+'}')
        self.owned=True
        try:
            self.state=read_json(self.path) if self.path.exists() else dict(study_id=study_id,limit_seconds=limit,spent_seconds=0.,sessions=[])
            if self.state["study_id"]!=study_id or self.state["limit_seconds"]!=limit:
                raise ValueError("Cannot change or reset the cumulative study wall budget")
            self.prior=self.state["spent_seconds"]
            self.remaining=limit-self.prior
            if self.remaining<=0:
                raise BudgetExceeded("Cumulative whole-run wall budget exhausted")
            atomic_json(self.path,self.state)
        except BaseException:
            self.close();raise
    def reserve(self):
        if self.active:raise RuntimeError("Lease already active")
        self.started=self.clock();self.active=True
        self.state["spent_seconds"]=self.state["limit_seconds"]
        self.state["active_lease"]=dict(supervisor_pid=os.getpid(),prior_spent_seconds=self.prior,
            reserved_seconds=self.remaining,started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        atomic_json(self.path,self.state)
        self.deadline=self.started+self.remaining
        return self.deadline
    def ensure_time(self):
        if not self.active or self.clock()>=self.deadline:
            raise BudgetExceeded("Whole-run wall deadline exhausted")
        return self.deadline-self.clock()
    def finish(self,outcome):
        if self.active:
            elapsed=max(0.,self.clock()-self.started)
            self.state["spent_seconds"]=self.prior+elapsed
            self.state["sessions"].append(dict(elapsed_seconds=elapsed,outcome=outcome))
            self.state.pop("active_lease",None)
            atomic_json(self.path,self.state)
            self.active=False
        self.close()
        return self.state
    def close(self):
        if self.owned:
            if self.lock.exists():self.lock.unlink()
            self.owned=False

def _entry(connection,target,payload,deadline,parent):
    os.setsid()
    arm_parent_death(parent)
    connection.send(dict(state="READY"))
    try:
        target(payload,deadline)
        connection.send(dict(state="DONE",ok=True))
    except BaseException as exc:
        connection.send(dict(state="DONE",ok=False,error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
    finally:
        connection.close()

def _kill_group(process,ready):
    if process.pid is None:return
    try:
        if ready or (process.is_alive() and os.getpgid(process.pid)==process.pid):
            os.killpg(process.pid,signal.SIGKILL)
        elif process.is_alive():
            process.kill()
    except ProcessLookupError:pass
    process.join(2)

def supervised(target,payload,lease):
    if os.name!="posix":raise RuntimeError("Whole-run supervisor requires Linux")
    deadline=lease.reserve()
    context=mp.get_context("spawn")
    parent,child=context.Pipe(duplex=False)
    process=context.Process(target=_entry,args=(child,target,payload,deadline,os.getpid()))
    ready=False;outcome="FAILED";result=None
    try:
        process.start();lease.runner_pid=process.pid;child.close()
        while True:
            remaining=deadline-time.monotonic()
            if remaining<=0:
                outcome="BUDGET_STOP"
                raise BudgetExceeded("Whole-run wall deadline reached")
            if parent.poll(min(.1,remaining)):
                try:message=parent.recv()
                except EOFError:break
                if message["state"]=="READY":
                    ready=True
                else:
                    result=message
                    outcome="COMPLETED" if message["ok"] else ("BUDGET_STOP" if message.get("error_type")=="BudgetExceeded" else "FAILED")
                    break
            elif not process.is_alive():
                break
        if result is None:
            raise RuntimeError("Experiment subprocess exited without a result")
        if not result["ok"]:
            if result.get("error_type")=="BudgetExceeded":raise BudgetExceeded(result["error"])
            raise RuntimeError(result["error_type"]+": "+result["error"])
        return result
    except KeyboardInterrupt:
        outcome="INTERRUPTED";raise
    finally:
        _kill_group(process,ready)
        parent.close()
        lease.finish(outcome)
