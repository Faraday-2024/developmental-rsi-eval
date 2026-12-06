"""Model backends: local Qwen2.5 CUDA inference and deterministic MockBackend for CPU tests."""
import json
import re
import time
from pathlib import Path

DEFAULT_MODEL_7B = "/root/rivermind-data/developmental-rsi-eval/cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
DEFAULT_MODEL_1_5B = "/root/rivermind-data/developmental-rsi-eval/cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


class LocalQwenBackend:
    def __init__(self, model_path: str = DEFAULT_MODEL_7B, max_context_tokens: int = 4096):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU detected; switch instance to GPU mode or use --mock for CPU dry-run.")
        self.model_path = str(model_path)
        self.max_context_tokens = max_context_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        )
        self.model.eval()
        self.model.requires_grad_(False)
        self.gpu_name = torch.cuda.get_device_name(0)
        self.is_mock = False

    def generate(self, messages: list[dict], max_new_tokens: int = 1024, temperature: float = 0.0, seed: int = 42) -> dict:
        import torch

        torch.manual_seed(seed)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        in_len = int(inputs.input_ids.shape[1])
        if in_len + max_new_tokens > self.max_context_tokens:
            raise ValueError(f"context overflow: {in_len} + {max_new_tokens} > {self.max_context_tokens}")

        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        gen_kwargs = {
            "do_sample": temperature > 0.0,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
            "pad_token_id": self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs.update(temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(temperature=None, top_p=None, top_k=None)

        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)

        out_ids = out[0, in_len:].tolist()
        latency_ms = (time.monotonic() - t0) * 1000.0
        peak_vram = int(torch.cuda.max_memory_allocated())
        decoded = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        eos = self.model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, list) else [eos])
        return {
            "text": decoded,
            "input_tokens": in_len,
            "output_tokens": len(out_ids),
            "finish_reason": "stop" if out_ids and out_ids[-1] in stops else "length",
            "latency_ms": round(latency_ms, 2),
            "peak_vram_bytes": peak_vram,
        }


class MockBackend:
    """Deterministic CPU-only backend for unit tests & pipeline verification (NOT real model evidence)."""

    def __init__(self, canonical_by_entry: dict[str, str]):
        self.canonical_by_entry = canonical_by_entry
        self.gpu_name = "MOCK_CPU_ONLY"
        self.is_mock = True
        self.calls = 0

    def generate(self, messages: list[dict], max_new_tokens: int = 1024, temperature: float = 0.0, seed: int = 42) -> dict:
        self.calls += 1
        user_msg = messages[-1]["content"]
        sys_msg = messages[0]["content"] if len(messages) > 1 else ""

        if "Extract 1 to 2 generalizable" in sys_msg or "Extract 1 to 2 generalizable" in user_msg:
            text = json.dumps([
                {
                    "when": "handling numeric or sequence inputs",
                    "rule": "Explicitly guard empty inputs, single-element lists, and zero/negative boundary cases before iterating.",
                    "anti_pattern": "Assuming non-empty input or positive bounds without checking.",
                }
            ])
        elif "consolidate" in sys_msg.lower() or "merge redundant rules" in user_msg.lower():
            text = json.dumps([
                {
                    "when": "handling sequences or strings",
                    "rule": "Check empty inputs, singletons, and off-by-one slice endpoints before returning.",
                    "anti_pattern": "Indexing [0] or [-1] without checking length first.",
                },
                {
                    "when": "comparing floats or numeric thresholds",
                    "rule": "Verify strict (<) vs non-strict (<=) inequalities and negative or zero values.",
                    "anti_pattern": "Using wrong inequality direction or forgetting abs() on differences.",
                },
            ])
        else:
            m = re.search(r"def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", user_msg)
            entry = m.group(1) if m else ""
            canon = self.canonical_by_entry.get(entry, f"def {entry}(*args):\n    return None\n")
            is_repair = "Execution feedback from your previous attempt" in user_msg
            has_playbook = "Learned Problem-Solving & Verification Checklist" in sys_msg or "Learned Problem-Solving & Verification Checklist" in user_msg
            if is_repair or has_playbook:
                text = f"```python\n{canon}\n```"
            else:
                # Deliberately fail turn 0 when no playbook is present to exercise repair & comparison
                text = f"```python\ndef {entry}(*args, **kwargs):\n    return None\n```"

        return {
            "text": text,
            "input_tokens": len(user_msg) // 4,
            "output_tokens": len(text) // 4,
            "finish_reason": "stop",
            "latency_ms": 1.0,
            "peak_vram_bytes": 0,
        }