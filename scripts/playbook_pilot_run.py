"""One bounded real-model pilot; reuse the frozen experiment without retries."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    config_path = Path(sys.argv[1]).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.parent.parent
    control = Path(cfg["run_dir"])
    control.mkdir(parents=True, exist_ok=False)
    write(control / "config.json", cfg)
    status = {"origin": "REAL_MODEL_PILOT", "status": "PREFLIGHT",
              "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()}
    started = time.monotonic()
    try:
        for name, expected in cfg["code_sha256"].items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError("Code mismatch: " + name)
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True).strip()
        if cfg["gpu_uuid"] not in gpu or os.uname().nodename != cfg["hostname"]:
            raise RuntimeError("Instance/GPU mismatch")
        status["gpu"] = gpu
        env = dict(os.environ, PYTHONPATH=str(root / "src"),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        sys.path.insert(0, str(root / "src"))
        from experience_playbook.dataset import prepare_tasks
        data = prepare_tasks(stage1_size=10, stage2_size=15)
        if data["identity"] != cfg["data_identity"] or data["splits"] != cfg["splits"]:
            raise RuntimeError("Fixed data/split mismatch")
        weights = Path(cfg["model_path"])
        status["weight_sha256"] = {}
        for name, size in cfg["weight_sizes"].items():
            p = weights / name
            if p.stat().st_size != size:
                raise RuntimeError("Weight size mismatch: " + name)
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    h.update(chunk)
            status["weight_sha256"][name] = h.hexdigest()
        stop_check = subprocess.run(
            ["timeout", "--kill-after=1s", "0.05s", sys.executable, "-c", "import time;time.sleep(2)"])
        if stop_check.returncode != 124:
            raise RuntimeError("External deadline check failed")
        status["timeout_self_check_returncode"] = stop_check.returncode
        deadline = dt.datetime.fromisoformat(cfg["whole_turn_deadline_utc"])
        remaining = int((deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()) - 5
        if remaining <= 0:
            raise RuntimeError("Whole-turn deadline exhausted before model load")
        status.update(status="RUNNING", remaining_seconds=remaining)
        write(control / "status.json", status)
        command = ["timeout", "--signal=TERM", "--kill-after=5s", str(remaining) + "s",
                   sys.executable, "-m", "experience_playbook.experiment",
                   "--mode", "smoke", "--stage1", "10", "--stage2", "15",
                   "--max-turns", "3", "--model-path", cfg["model_path"],
                   "--out-dir", str(control / "episodes")]
        with (control / "process.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
        status["exit_code"] = result.returncode
        status["status"] = ("COMPLETED" if result.returncode == 0 else
                            "TIME_LIMIT" if result.returncode in (124, 137) else "FAILED")
    except BaseException as exc:
        status.update(status="FAILED", error_type=type(exc).__name__, error=str(exc))
    finally:
        status["controller_wall_seconds"] = time.monotonic() - started
        status["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        write(control / "status.json", status)
    return 0 if status["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
