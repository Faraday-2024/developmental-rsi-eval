"""Only the SimPhys helpers from the original VLM runner. Requires external physground."""
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from physground.inference import _apply_chat_template, build_messages, model_input_device  # noqa: E402
from physground.media import resolve_content  # noqa: E402
from physground.modeling import DEFAULT_LORA_EXCLUDE, attach_lora, load_base_model, load_processor  # noqa: E402

# The training and probe modules import these helpers from this module.
__all__ = ["DEFAULT_LORA_EXCLUDE", "attach_lora", "load_base_model", "load_processor",
           "MODEL_DEFAULT", "model_input_device", "sha256_file", "sha256_obj",
           "append_jsonl_fsync", "atomic_json", "paired_stats", "exact_mcnemar_p",
           "encode_multimodal_prompt", "append_completion_to_inputs", "compute_vlm_completion_logprobs",
           "vlm_sft_kl_step", "generate_vlm_greedy"]

MODEL_DEFAULT = os.environ.get("SIMPHYS_MODEL_DIR", "Qwen/Qwen3.5-9B")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def append_jsonl_fsync(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    with path.open("ab") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_stats(a: list[bool], b: list[bool], seed: int = 42) -> dict:
    assert len(a) == len(b)
    gained = sum(1 for x, y in zip(a, b) if x and not y)
    lost = sum(1 for x, y in zip(a, b) if y and not x)
    diffs = [int(x) - int(y) for x, y in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "gained": 0, "lost": 0, "exact_mcnemar_p": 1.0, "mean_diff": 0.0, "ci95": [0.0, 0.0]}
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(3000))
    return {
        "n": n,
        "gained": gained,
        "lost": lost,
        "exact_mcnemar_p": exact_mcnemar_p(gained, lost),
        "mean_diff": round(sum(diffs) / n, 4),
        "ci95": [round(means[int(0.025 * len(means))], 4), round(means[int(0.975 * len(means))], 4)],
    }


def encode_multimodal_prompt(processor, content: list[dict], system_prompt: str, media_root: Path | None, num_frames: int = 8) -> tuple[dict, int]:
    root = media_root if media_root is not None else Path("/")
    resolved = resolve_content(content, media_root=root, default_num_frames=num_frames)
    messages = build_messages(resolved, system_prompt)
    inputs = _apply_chat_template(processor, messages, num_frames)
    prompt_len = int(inputs["input_ids"].shape[-1])
    return inputs, prompt_len


def append_completion_to_inputs(prompt_inputs: dict, comp_ids: list[int], device: torch.device) -> dict:
    full = {}
    c_tensor = torch.tensor([comp_ids], dtype=torch.long, device=device)
    for k, v in prompt_inputs.items():
        if not isinstance(v, torch.Tensor):
            full[k] = v
            continue
        t = v.to(device)
        if k == "input_ids":
            full[k] = torch.cat([t, c_tensor], dim=1)
        elif k == "attention_mask":
            full[k] = torch.cat([t, torch.ones_like(c_tensor)], dim=1)
        elif k == "mm_token_type_ids":
            full[k] = torch.cat([t, torch.zeros_like(c_tensor, dtype=t.dtype)], dim=1)
        else:
            full[k] = t
    return full


def compute_vlm_completion_logprobs(model, full_inputs: dict, prompt_len: int) -> torch.Tensor:
    logits = model(**full_inputs, use_cache=False).logits[0]
    shift_logits = logits[prompt_len - 1 : -1].float()
    shift_labels = full_inputs["input_ids"][0, prompt_len:]
    return F.log_softmax(shift_logits, dim=-1).gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)


def vlm_sft_kl_step(model, processor, optimizer, prompt_inputs: dict, prompt_len: int, target_text: str, beta_kl: float = 0.04) -> dict:
    tok = processor.tokenizer
    eos = tok.eos_token or ""
    comp_ids = tok(target_text + eos, add_special_tokens=False).input_ids
    if not comp_ids:
        comp_ids = [tok.eos_token_id]
    device = model_input_device(model)
    full_inputs = append_completion_to_inputs(prompt_inputs, comp_ids, device)

    model.train()
    pol_lp = compute_vlm_completion_logprobs(model, full_inputs, prompt_len)
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        ref_lp = compute_vlm_completion_logprobs(model, full_inputs, prompt_len)
    model.train()

    nll = -pol_lp.mean()
    log_r = ref_lp - pol_lp
    kl = (torch.exp(log_r.clamp(-10.0, 10.0)) - log_r - 1.0).mean()
    loss = nll + beta_kl * kl

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    return {
        "updated": True,
        "nll": round(float(nll.item()), 5),
        "kl": round(float(kl.item()), 5),
        "loss": round(float(loss.item()), 5),
        "prompt_tokens": prompt_len,
        "completion_tokens": len(comp_ids),
    }


def generate_vlm_greedy(model, processor, content: list[dict], system_prompt: str, media_root: Path | None, num_frames: int = 8, max_new_tokens: int = 128, seed: int = 42) -> dict:
    pinp, plen = encode_multimodal_prompt(processor, content, system_prompt, media_root, num_frames=num_frames)
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    device = model_input_device(model)
    gen_inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in pinp.items()}
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    with torch.inference_mode():
        out = model.generate(
            **gen_inputs,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad_id,
        )
    out_ids = out[0, plen:].tolist()
    return {
        "text": tok.decode(out_ids, skip_special_tokens=True),
        "prompt_token_ids": pinp["input_ids"][0].tolist(),
        "completion_token_ids": out_ids,
        "input_tokens": plen,
        "output_tokens": len(out_ids),
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }
