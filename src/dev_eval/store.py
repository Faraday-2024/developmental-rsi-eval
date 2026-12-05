import json, os, time, uuid
from pathlib import Path
from .common import atomic_json, canonical, read_json

class Store:
    def __init__(self, path, identity, recover_lock=False):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = self.path/"active.lock"
        self.owned = False
        if recover_lock and self.lock.exists():
            pid = read_json(self.lock)["pid"]
            try:
                os.kill(pid,0)
            except ProcessLookupError:
                self.lock.unlink()
            else:
                raise RuntimeError("Lock owner still alive")
        fd = os.open(self.lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600)
        self.owned = True
        with os.fdopen(fd,"w") as f:
            f.write(json.dumps({"pid":os.getpid()}))
        try:
            self.meta_path = self.path/"run.json"
            self.meta = read_json(self.meta_path) if self.meta_path.exists() else {"identity":identity,"status":"RUNNING"}
            if self.meta["identity"] != identity:
                raise ValueError("Resume identity mismatch (code/config/manifest/mode)")
            atomic_json(self.meta_path,self.meta)
            self.raw = self.path/"raw.jsonl"
            self.records = {}
            self._read()
            self._recover_attempts()
        except BaseException:
            self.close()
            raise
    def _read(self):
        if not self.raw.exists():
            return
        data = self.raw.read_bytes()
        lines = data.splitlines(keepends=True)
        valid = 0
        for index,line in enumerate(lines):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if index != len(lines)-1:
                    raise ValueError("Corrupt non-tail journal record")
                backup = self.path/f"recovered-tail-{time.time_ns()}.bin"
                backup.write_bytes(line)
                with self.raw.open("r+b") as f:
                    f.truncate(valid)
                self.meta.setdefault("tail_recoveries",[]).append(backup.name)
                atomic_json(self.meta_path,self.meta)
                break
            key = self.key(row)
            if key in self.records:
                raise ValueError("Duplicate journal record")
            self.records[key] = row
            valid += len(line)
        # A complete JSON record without the newline can be safely retained.
        if self.raw.stat().st_size and not self.raw.read_bytes().endswith(b"\n"):
            with self.raw.open("ab") as f:
                f.write(b"\n")
    def _recover_attempts(self):
        completed={r.get("attempt_id"):r for r in self.records.values() if r.get("attempt_id")}
        for path in (self.path/"attempts").glob("*.json"):
            event=read_json(path)
            if event["status"]=="reserved":
                row=completed.get(event["attempt_id"])
                event.update(status="completed_recovered" if row else "abandoned_on_resume")
                atomic_json(path,event)
    def start_attempt(self,row):
        attempt_id=uuid.uuid4().hex
        event={k:row[k] for k in ["run_id","model_id","key","role","method","origin","prompt_sha256"]}
        event.update(attempt_id=attempt_id,status="reserved",started_unix=time.time(),input_tokens=None,output_tokens=None)
        atomic_json(self.path/"attempts"/(attempt_id+".json"),event)
        return attempt_id
    def finish_attempt(self,attempt_id,status,row=None):
        path=self.path/"attempts"/(attempt_id+".json")
        event=read_json(path);event.update(status=status)
        if row:
            for key in ["input_tokens","output_tokens","latency_ms","error_type"]:event[key]=row.get(key)
        atomic_json(path,event)
    @staticmethod
    def key(row):
        return row["model_id"],row["key"],row["method"]
    def append(self,row):
        key = self.key(row)
        if key in self.records:
            raise ValueError("Duplicate inference record")
        with self.raw.open("a",encoding="utf-8") as f:
            f.write(canonical(row)+"\n")
            f.flush()
            os.fsync(f.fileno())
        self.records[key] = row
    def update(self, **values):
        self.meta.update(values)
        atomic_json(self.meta_path,self.meta)
    def close(self):
        if self.owned:
            if self.lock.exists():
                self.lock.unlink()
            self.owned = False
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.close()

class BudgetExceeded(RuntimeError):
    pass

class Budget:
    """Charge a timeout reservation before calls; refund unused time on normal unwind.
    A hard crash keeps the reservation charged. Resume never resets spent time."""
    def __init__(self, path, limit, deadline=None):
        self.deadline = deadline
        self.path = Path(path)
        self.state = read_json(path) if self.path.exists() else {"limit_seconds":limit,"spent_seconds":0.}
        if self.state["limit_seconds"] != limit:
            raise ValueError("Cannot change budget during resume")
        atomic_json(self.path,self.state)
    def invoke(self, operation, timeout):
        old = self.state["spent_seconds"]
        available = self.state["limit_seconds"]-old
        if self.deadline is not None:
            available = min(available, self.deadline-time.monotonic())
        if available <= 0:
            raise BudgetExceeded("Cumulative backend budget exhausted")
        reserved = min(timeout,available)
        self.state["spent_seconds"] = old+reserved
        atomic_json(self.path,self.state)
        started = time.monotonic()
        try:
            return operation(reserved)
        finally:
            self.state["spent_seconds"] = old+time.monotonic()-started
            atomic_json(self.path,self.state)
