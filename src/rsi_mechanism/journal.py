"""Fail-closed durable call accounting and provenance; no uncharged retries."""
import json,time
from pathlib import Path
from .core import sha,write_json
from dev_eval.store import BudgetExceeded

class Journal:
    def __init__(self,path,config,backend,deadline):
        self.path=Path(path);self.path.mkdir(parents=True,exist_ok=True)
        self.config=config;self.backend=backend;self.deadline=deadline
        self.state_path=self.path/"journal.json"
        self.state=json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "binding":config["binding"],"calls":{},"events":[]}
        if self.state["binding"]!=config["binding"]: raise ValueError("run binding changed")
        if any(c["status"]!="OK" for c in self.state["calls"].values()):
            raise RuntimeError("Unresolved/interrupted call exists; no silent dispatch retry")
        self.save()
    def save(self): write_json(self.state_path,self.state)
    def event(self,name,data):
        self.state["events"].append({"event":name,"data":data,"time":time.time()});self.save()
    def call(self,role,messages,output_tokens,temperature=0.0,nonce=""):
        key=sha({"role":role,"messages":messages,"output_tokens":output_tokens,"temperature":temperature,"nonce":nonce})
        if key in self.state["calls"]: return self.state["calls"][key]["result"]["text"]
        remaining=self.deadline-time.monotonic()
        if remaining<=0: raise BudgetExceeded("cumulative wall deadline")
        calls=list(self.state["calls"].values())
        if len(calls)>=self.config["budget"]["max_calls"]: raise BudgetExceeded("model call cap")
        committed=sum(c.get("result",{}).get("output_tokens",c["reserved_output_tokens"]) for c in calls)
        if committed+output_tokens>self.config["budget"]["max_output_tokens"]: raise BudgetExceeded("output token cap")
        reservation={"status":"RESERVED","role":role,"messages":messages,
            "reserved_output_tokens":output_tokens,"temperature":temperature,"seed":int(key[:8],16)%2147483647}
        self.state["calls"][key]=reservation;self.save()
        try:
            result=self.backend.request(messages,output_tokens,temperature,reservation["seed"],min(remaining,150))
            if result["output_tokens"]>output_tokens: raise RuntimeError("backend exceeded token reservation")
            reservation.update(status="OK",result=result);self.save()
            return result["text"]
        except BaseException as exc:
            reservation.update(status="ERROR",error_type=type(exc).__name__,error=str(exc));self.save();raise
