"""Finite, resumable preparation only. Never loads weights or runs inference."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "cache/huggingface"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import datetime, fnmatch, hashlib, json, shutil, sys, time, traceback
from huggingface_hub import HfApi, snapshot_download

SPECS = [
    ("dataset", "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
     ["main/*.parquet", "README.md", "LICENSE", ".gitattributes"]),
    ("dataset", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
     ["ARC-Challenge/*.parquet", "README.md", "LICENSE", ".gitattributes"]),
    ("model", "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
     ["*.safetensors", "*.json", "*.txt", "*.model", "LICENSE", "README.md"]),
    ("model", "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28",
     ["*.safetensors", "*.json", "*.txt", "*.model", "LICENSE", "README.md"]),
]
STATE = ROOT / "manifests/preparation.json"
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(data):
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(STATE)
def log(*parts):
    print(now(), *parts, flush=True)
def digest_file(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        if algorithm == "sha1":
            h.update(("blob " + str(path.stat().st_size) + "\0").encode())
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()
def main():
    state = json.loads(STATE.read_text()) if STATE.exists() else {
        "created_at": now(), "scope": "PREPARATION_ONLY_NO_MODEL_EXECUTION", "repositories": {}}
    if state.get("error"):
        state.setdefault("attempt_history", []).append({"failed_at": state.get("failed_at"), "error": state.pop("error"), "error_type": state.pop("error_type", None)})
        state.pop("failed_at", None)
    state.update(status="RUNNING", started_at=now(), pid=os.getpid(), endpoint=os.environ["HF_ENDPOINT"])
    save(state)
    api = HfApi()
    import re
    for _, repo, revision, _ in SPECS:
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Invalid commit hash: " + repo)
    try:
        for kind, repo, rev, patterns in SPECS:
            entry = state["repositories"].setdefault(repo, {})
            if entry.get("status") == "VERIFIED" and all(Path(f["path"]).exists() for f in entry["files"]):
                log("SKIP_ALREADY_VERIFIED", repo)
                continue
            info = api.repo_info(repo_id=repo, repo_type=kind, revision=rev, files_metadata=True)
            if info.sha != rev:
                raise ValueError("Revision mismatch: " + repo)
            files = [f for f in info.siblings if any(fnmatch.fnmatch(f.rfilename, p) for p in patterns)]
            log("BEGIN", repo, rev, "files", len(files), "bytes", sum(f.size or 0 for f in files))
            entry.update(status="DOWNLOADING", revision=rev, kind=kind, allow_patterns=patterns)
            save(state)
            snapshot = None
            for attempt in range(3):
                try:
                    snapshot = Path(snapshot_download(repo_id=repo, repo_type=kind, revision=rev,
                        allow_patterns=patterns, max_workers=2))
                    break
                except Exception as e:
                    log("DOWNLOAD_ATTEMPT_FAILED", repo, attempt + 1, type(e).__name__, str(e)[:500])
                    if attempt == 2:
                        raise
                    time.sleep(5 * (attempt + 1))
            entry.update(status="VERIFYING", snapshot_path=str(snapshot))
            save(state)
            verified = []
            for file in files:
                path = snapshot / file.rfilename
                if not path.is_file() or path.stat().st_size != file.size:
                    raise ValueError("Missing or wrong-size file: " + str(path))
                algorithm = "sha256" if file.lfs else "sha1"
                expected = file.lfs.sha256 if file.lfs else file.blob_id
                actual = digest_file(path, algorithm)
                if actual != expected:
                    raise ValueError("Hash mismatch: " + str(path))
                verified.append({"name": file.rfilename, "path": str(path),
                    "bytes": path.stat().st_size, "algorithm": algorithm, "hash": actual})
                log("VERIFIED_FILE", repo, file.rfilename, path.stat().st_size)
            if kind == "model":
                from safetensors import safe_open
                from transformers import AutoConfig, AutoTokenizer
                config = AutoConfig.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
                tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True, trust_remote_code=False)
                chat = tokenizer.apply_chat_template([{"role": "user", "content": "Preparation check."}],
                    tokenize=True, add_generation_prompt=True)
                tensors = 0
                for path in snapshot.glob("*.safetensors"):
                    with safe_open(str(path), framework="pt", device="cpu") as handle:
                        tensors += len(handle.keys())
                entry["offline_check"] = {"model_type": config.model_type, "chat_template_tokens": len(chat),
                    "tensor_headers": tensors, "weights_loaded": False, "inference_executed": False}
            else:
                import pyarrow.parquet as pq
                splits = {}
                for path in snapshot.rglob("*.parquet"):
                    metadata = pq.read_metadata(path)
                    splits[path.parent.name + "/" + path.name] = {"rows": metadata.num_rows,
                        "columns": pq.read_schema(path).names}
                entry["offline_check"] = {"splits": splits}
            entry.update(status="VERIFIED", verified_at=now(), files=verified)
            save(state)
            log("REPO_COMPLETE", repo, str(snapshot))
        state.update(status="READY_FOR_GPU", completed_at=now(),
            disk_free_bytes=shutil.disk_usage(ROOT).free, gpu_runs=0)
        save(state)
        log("PREPARATION_COMPLETE", STATE)
    except Exception as e:
        state.update(status="FAILED", failed_at=now(), error_type=type(e).__name__, error=str(e)[:1000])
        save(state)
        traceback.print_exc()
        raise
if __name__ == "__main__":
    main()
