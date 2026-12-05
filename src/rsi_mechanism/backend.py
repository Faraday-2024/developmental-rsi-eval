"""Local fixed-weight generation with a separate supervised model process."""
import multiprocessing as mp, os, time
from dev_eval.backend import WorkerClient, InferenceError
from dev_eval.supervision import arm_parent_death

def _worker(conn,model_path,settings,parent):
    arm_parent_death(parent)
    try:
        import torch,transformers
        from transformers import AutoModelForCausalLM,AutoTokenizer
        if not torch.cuda.is_available(): raise RuntimeError("No CUDA GPU; CPU inference disabled")
        torch.set_num_threads(4)
        tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,trust_remote_code=False,
            torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,device_map={"":"cuda:0"},attn_implementation="sdpa")
        model.eval();model.requires_grad_(False)
        conn.send({"ready":True,"torch":torch.__version__,"transformers":transformers.__version__,
            "gpu":torch.cuda.get_device_name(0),"precision":str(next(model.parameters()).dtype)})
        while True:
            request=conn.recv()
            if request is None: break
            try:
                torch.manual_seed(request["seed"])
                text=tokenizer.apply_chat_template(request["messages"],tokenize=False,add_generation_prompt=True)
                inputs=tokenizer(text,return_tensors="pt",add_special_tokens=False).to("cuda:0")
                n=inputs.input_ids.shape[1]
                if n+request["max_new_tokens"]>settings["max_context_tokens"]: raise ValueError("context_overflow")
                torch.cuda.reset_peak_memory_stats();started=time.monotonic()
                temperature=request["temperature"]
                kwargs={"do_sample":temperature>0,"num_beams":1,"repetition_penalty":1.0,
                        "max_new_tokens":request["max_new_tokens"],"use_cache":True,
                        "pad_token_id":tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id}
                if temperature>0: kwargs.update(temperature=temperature,top_p=0.95,top_k=0)
                else: kwargs.update(temperature=None,top_p=None,top_k=None)
                with torch.inference_mode(): output=model.generate(**inputs,**kwargs)
                ids=output[0,n:].tolist()
                eos=model.generation_config.eos_token_id
                stops=set(eos if isinstance(eos,list) else [eos])
                conn.send({"text":tokenizer.decode(ids,skip_special_tokens=True),"input_tokens":n,
                    "output_tokens":len(ids),"finish_reason":"stop" if ids and ids[-1] in stops else "length",
                    "latency_ms":1000*(time.monotonic()-started),"peak_vram_bytes":torch.cuda.max_memory_allocated()})
                del inputs,output
            except BaseException as exc:
                conn.send({"error":str(exc),"error_type":type(exc).__name__});break
    except BaseException as exc:
        try: conn.send({"error":str(exc),"error_type":type(exc).__name__})
        except (BrokenPipeError,OSError): pass
    finally: conn.close()

class LocalBackend(WorkerClient):
    def __init__(self,model_path,settings):
        ctx=mp.get_context("spawn")
        self.connection,self.child=ctx.Pipe()
        self.process=ctx.Process(target=_worker,args=(self.child,model_path,settings,os.getpid()),daemon=True)
    def request(self,messages,max_new_tokens,temperature,seed,timeout):
        self.connection.send(dict(messages=messages,max_new_tokens=max_new_tokens,temperature=temperature,seed=seed))
        return self._receive(timeout)
