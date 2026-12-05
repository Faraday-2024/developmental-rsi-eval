"""Durable reservations, exact preflight token counting and a non-resettable deadline."""
import json
import time
from pathlib import Path
from dev_eval.store import BudgetExceeded
from rsi_mechanism.core import sha, write_json


class Ledger:
    def __init__(self, out, config, backend, count_tokens, clock=time.time):
        self.path = Path(out) / "ledger.json"
        self.config, self.backend, self.count_tokens, self.clock = config, backend, count_tokens, clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {
            "binding": config["binding"], "deadline_unix": clock() + config["budget"]["wall_seconds"],
            "calls": {}, "events": []}
        if self.state["binding"] != config["binding"]:
            raise ValueError("code/config/data binding changed")
        if any(c["status"] != "OK" for c in self.state["calls"].values()):
            raise RuntimeError("interrupted/failed dispatch: no automatic retry")
        self.save()

    def save(self):
        write_json(self.path, self.state)

    def event(self, name, data):
        self.state["events"].append({"name": name, "data": data, "time": self.clock(),
                                     "calls_before_event": len(self.state["calls"])})
        self.save()

    def call(self, role, messages, nonce):
        b = self.config["budget"]
        key = sha({"role": role, "messages": messages, "nonce": nonce})
        if key in self.state["calls"]:
            if self.state["calls"][key]["status"] != "OK":
                raise RuntimeError("failed dispatch: no automatic retry")
            return self.state["calls"][key]["result"]["text"]
        remaining = self.state["deadline_unix"] - self.clock()
        if remaining <= 0:
            raise BudgetExceeded("persisted wall deadline")
        input_tokens = self.count_tokens(messages)
        if type(input_tokens) is not int or not 0 < input_tokens <= b["input_tokens_per_call"]:
            raise BudgetExceeded("input/context preflight; no truncation or dispatch")
        calls = list(self.state["calls"].values())
        if len(calls) >= b["max_calls"]:
            raise BudgetExceeded("call cap")
        if sum(c["input_tokens"] for c in calls) + input_tokens > b["max_input_tokens"]:
            raise BudgetExceeded("input token cap")
        output = b["output_tokens_per_call"]
        spent_output = sum(c.get("result", {}).get("output_tokens", c["reserved_output_tokens"]) for c in calls)
        if spent_output + output > b["max_output_tokens"]:
            raise BudgetExceeded("output token cap")
        remaining = self.state["deadline_unix"] - self.clock()
        if remaining <= 0:
            raise BudgetExceeded("wall deadline expired during preflight")
        row = {"status": "RESERVED", "role": role, "messages": messages, "nonce": nonce,
               "input_tokens": input_tokens, "reserved_output_tokens": output,
               "seed": int(key[:8], 16) % 2147483647}
        self.state["calls"][key] = row
        self.save()
        try:
            result = self.backend.request(messages, output, 0.7, row["seed"], min(remaining, 150))
            if (type(result["output_tokens"]) is not int or not 0 <= result["output_tokens"] <= output
                    or type(result["input_tokens"]) is not int or result["input_tokens"] != input_tokens
                    or not isinstance(result["text"], str)):
                raise RuntimeError("backend/tokenizer violated reservation")
            if result.get("finish_reason") != "stop":
                raise RuntimeError("length-truncated or unknown generation finish")
            row.update(status="OK", result=result)
            self.save()
            return result["text"]
        except BaseException as exc:
            row.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
            self.save()
            raise
