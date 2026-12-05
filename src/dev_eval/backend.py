import multiprocessing as mp, time, os
from .supervision import arm_parent_death
from .common import digest
from .prompts import SYSTEM_TASK,SYSTEM_PROBABILITY

DECODING = {"do_sample":False,"num_beams":1,"repetition_penalty":1.0,
    "no_repeat_ngram_size":0,"min_new_tokens":0,"temperature":None,"top_p":None,"top_k":None}

class InferenceError(RuntimeError):
    pass

def _worker(connection, model_path, settings, parent_pid):
    arm_parent_death(parent_pid)
    try:
        import torch, transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU unavailable; no CPU model execution is enabled")
        torch.manual_seed(settings["seed"])
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
            trust_remote_code=False, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            device_map={"":"cuda:0"}, attn_implementation="sdpa")
        model.eval()
        model.requires_grad_(False)
        connection.send({"ready":True,"torch":torch.__version__,"transformers":transformers.__version__,
            "cuda_build":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
            "precision":str(next(model.parameters()).dtype),"engine":"transformers/sdpa",
            "system_prompts_sha256":digest([SYSTEM_TASK,SYSTEM_PROBABILITY]),"decoding":DECODING,"eos_token_id":model.generation_config.eos_token_id,
            "chat_template_sha256":digest(tokenizer.chat_template)})
        while True:
            request = connection.recv()
            if request is None:
                break
            started = time.monotonic()
            try:
                text = tokenizer.apply_chat_template([{"role":"system","content":SYSTEM_TASK if request["logprobs"] else SYSTEM_PROBABILITY},{"role":"user","content":request["prompt"]}],
                    tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
                n_input = inputs.input_ids.shape[1]
                if n_input+request["max_new_tokens"] > settings["max_context_tokens"]:
                    raise ValueError("context_overflow")
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    output = model.generate(**inputs, **DECODING, max_new_tokens=request["max_new_tokens"],
                        use_cache=True, return_dict_in_generate=True, output_scores=request["logprobs"],
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
                generated = output.sequences[0,n_input:]
                ids = generated.tolist()
                eos = model.generation_config.eos_token_id
                eos = set(eos if isinstance(eos,list) else [eos])
                selected = []
                if request["logprobs"]:
                    for token, logits in zip(ids,output.scores):
                        if token not in eos:
                            selected.append(float(logits[0].float().log_softmax(-1)[token].item()))
                result = {"text":tokenizer.decode(ids,skip_special_tokens=True),
                    "input_tokens":int(n_input),"output_tokens":len(ids),
                    "latency_ms":1000*(time.monotonic()-started),
                    "finish_reason":"stop" if ids and ids[-1] in eos else "length",
                    "mean_logprob":sum(selected)/len(selected) if selected else None,
                    "peak_vram_bytes":torch.cuda.max_memory_allocated()}
                connection.send(result)
                del output, inputs, generated
            except BaseException as exc:
                connection.send({"error":str(exc),"error_type":type(exc).__name__})
                break
    except BaseException as exc:
        try:
            connection.send({"error":str(exc),"error_type":type(exc).__name__})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()

class WorkerClient:
    def __init__(self, model_path, settings):
        context = mp.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_worker,args=(child,model_path,settings,os.getpid()),daemon=True)
        self.child = child
    def _receive(self, timeout):
        if not self.connection.poll(timeout):
            self.close(force=True)
            raise InferenceError("backend_timeout")
        try:
            result = self.connection.recv()
        except (EOFError,OSError) as exc:
            raise InferenceError("worker_disconnected") from exc
        if "error" in result:
            raise InferenceError(result.get("error_type","error")+": "+result["error"])
        return result
    def start(self, timeout):
        self.process.start()
        self.child.close()
        return self._receive(timeout)
    def generate(self, prompt, max_new_tokens, logprobs, timeout):
        self.connection.send({"prompt":prompt,"max_new_tokens":max_new_tokens,"logprobs":logprobs})
        return self._receive(timeout)
    def close(self, force=False):
        if self.process.pid is None:
            return
        if self.process.is_alive() and not force:
            try:
                self.connection.send(None)
            except (BrokenPipeError,OSError):
                pass
            self.process.join(1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(1)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(1)
        self.connection.close()
