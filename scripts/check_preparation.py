"""Offline preparation check; no weights are loaded and no model runs."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "cache/huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import datetime, json
import torch
from transformers import AutoConfig, AutoTokenizer, Qwen2ForCausalLM
from datasets import load_dataset

state = json.loads((ROOT / "manifests/preparation.json").read_text())
if state["status"] != "READY_FOR_GPU":
    raise SystemExit("Preparation incomplete: " + state["status"])
expected_revisions = {
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
}
expected_weights = {
    "Qwen/Qwen2.5-1.5B-Instruct": {
        "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"},
    "Qwen/Qwen2.5-7B-Instruct": {
        "model-00001-of-00004.safetensors": "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7",
        "model-00002-of-00004.safetensors": "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185",
        "model-00003-of-00004.safetensors": "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",
        "model-00004-of-00004.safetensors": "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd"},
}
report = {"checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "gpu_available": torch.cuda.is_available(), "torch": torch.__version__,
    "torch_cuda_build": torch.version.cuda, "model_execution_count": 0,
    "scope": "OFFLINE_ASSET_AND_IMPORT_CHECK_ONLY", "datasets": {}, "models": {}}
for repo, entry in state["repositories"].items():
    if entry["revision"] != expected_revisions[repo]:
        raise ValueError("Upstream revision mismatch: " + repo)
    snapshot = Path(entry["snapshot_path"])
    if entry["kind"] == "model":
        for f in entry["files"]:
            if f["name"].endswith(".safetensors") and expected_weights[repo][f["name"]] != f["hash"]:
                raise ValueError("Upstream weight digest mismatch")
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
        ids = tok.apply_chat_template([{"role": "user", "content": "Offline preparation check."}],
            tokenize=True, add_generation_prompt=True)
        report["models"][repo] = {"revision": entry["revision"], "path": str(snapshot),
            "model_type": config.model_type, "chat_template_token_count": len(ids),
            "upstream_weight_hashes_match": True, "weights_loaded": False}
    else:
        group = "main" if repo == "openai/gsm8k" else "ARC-Challenge"
        splits = ["train", "test"] if group == "main" else ["train", "validation", "test"]
        data = load_dataset("parquet", data_files={s: sorted(str(p) for p in (snapshot / group).glob(s+"-*.parquet")) for s in splits},
            cache_dir=str(ROOT / "cache/datasets"))
        counts = {s: len(data[s]) for s in splits}
        expected = {"train": 7473, "test": 1319} if group == "main" else {"train": 1119, "validation": 299, "test": 1172}
        if counts != expected:
            raise ValueError("Unexpected split counts: " + str(counts))
        report["datasets"][repo] = {"revision": entry["revision"], "counts": counts, "columns": data["train"].column_names}
report["status"] = "PASS"
(ROOT / "manifests/offline_check.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
