"""Protocol regressions with deterministic doubles; no model downloads or GPU."""
import ast
import contextlib
import gc
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'src' if (HERE/'src').exists() else HERE.parent
IO=SOURCE/'cycle2_io.py'
if not IO.exists():
    IO=SOURCE.parent/'drsi_physvlm_bridge/runtime.py'
PACKAGE='_cycle2_protocol_fixture'
pkg=types.ModuleType(PACKAGE); pkg.__path__=[str(SOURCE)]
sys.modules[PACKAGE]=pkg

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

io=load_module(PACKAGE+'.cycle2_io',IO)
audit=load_module(PACKAGE+'.cycle2_safety',SOURCE/'cycle2_safety.py')

class Vector(list):
    def tolist(self): return list(self)

class Matrix:
    def __init__(self,values): self.values=values
    def __getitem__(self,key):
        if isinstance(key,tuple): return Vector(self.values[key[0]][key[1]])
        return Vector(self.values[key])
    @property
    def shape(self): return (len(self.values),len(self.values[0]))

class Inputs(dict):
    def __init__(self,ids):
        super().__init__(input_ids=Matrix([ids])); self.input_ids=self['input_ids']
    def to(self,device): return self

class Tokenizer:
    pad_token_id=0
    eos_token_id=99
    @classmethod
    def from_pretrained(cls,*args,**kwargs): return cls()
    def apply_chat_template(self,*args,**kwargs): return 'fixture prompt'
    def __call__(self,*args,**kwargs): return Inputs([10,11])
    def decode(self,ids,**kwargs): return '#### 7'

class Model:
    last_generation=None
    @classmethod
    def from_pretrained(cls,*args,**kwargs): return cls()
    def eval(self): return self
    def requires_grad_(self,value): return self
    def generate(self,**kwargs):
        Model.last_generation=kwargs
        return Matrix([[10,11,20,21]])

def runner_namespace():
    names={'evaluate_all_models','generate_pinned_greedy','parse_gsm8k_answer','gsm8k_match','run_locked','main'}
    tree=ast.parse((SOURCE/'cycle2_track_a_confirm.py').read_text(encoding='utf-8'))
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    import re
    namespace={'Path':Path,'audit':audit,'json':json,'re':re,'math':__import__('math'),
        'argparse':__import__('argparse'),'__file__':str(SOURCE/'cycle2_track_a_confirm.py'),
        'gc':gc,'time':time,'DEFAULT_MODEL_1_5B':'fixture-not-a-real-model','GSM8K_TEST_PARQUET':'fixture.parquet',
        'GSM8K_SYSTEM':'fixture','AutoTokenizer':Tokenizer,'AutoModelForCausalLM':Model,
        'torch':types.SimpleNamespace(manual_seed=lambda s:None,inference_mode=contextlib.nullcontext,
                bfloat16='fixture',cuda=types.SimpleNamespace(empty_cache=lambda:None)),
        '_append_jsonl':audit.append_bound,'_load_jsonl_index':audit.load_bound,
        'make_mbpp_draft_msgs':lambda task:[{'role':'user','content':task['prompt']}],
        'make_he_draft_msgs':lambda task:[{'role':'user','content':task['prompt']}],
        'make_deanchored_diag_msgs':lambda *a:[],
    }
    exec(compile(ast.Module(body=selected,type_ignores=[]),'actual_runner_functions','exec'),namespace)
    return namespace

class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        audit.RUN_FINGERPRINT=None
        audit.bind_run(self.root,{'scorer':audit.SCORER_VERSION,'fixture':1})
    def tearDown(self): self.temp.cleanup()

    def test_large_integers_are_exact_and_never_overflow(self):
        huge=10**400
        self.assertTrue(audit.strict_equal(huge,huge,1e-9))
        self.assertFalse(audit.strict_equal(huge+1,huge,1e-9))
        self.assertFalse(audit.strict_equal(1000000001,1000000000,1e-9))
        self.assertFalse(audit.strict_equal(huge,1.0,1e-9))
    def test_recursive_numbers_types_and_nonfinite_values(self):
        self.assertTrue(audit.strict_equal({'a':[1,0.1+0.2]},{'a':[1,0.3]},1e-9))
        self.assertFalse(audit.strict_equal({'a':[1000000001]},{'a':[1000000000]},1e-9))
        self.assertFalse(audit.strict_equal(True,1,1e-9))
        self.assertFalse(audit.strict_equal(1,True,1e-9))
        self.assertFalse(audit.strict_equal(float('nan'),float('nan'),1e-9))
        self.assertFalse(audit.strict_equal(float('inf'),float('inf'),1e-9))
    def test_old_output_directory_is_rejected_without_modification(self):
        old=self.root/'legacy'; old.mkdir(); raw=b'{"old":true}\n'
        (old/'eval_code_episodes.jsonl').write_bytes(raw)
        with self.assertRaises(ValueError): audit.bind_run(old,{'fixture':1})
        self.assertEqual((old/'eval_code_episodes.jsonl').read_bytes(),raw)
        self.assertFalse((old/'run_manifest.json').exists())
    def test_changed_scorer_or_parameters_reject_resume(self):
        before=(self.root/'run_manifest.json').read_bytes()
        with self.assertRaises(ValueError): audit.bind_run(self.root,{'scorer':'different','fixture':1})
        self.assertEqual((self.root/'run_manifest.json').read_bytes(),before)
    def test_duplicate_or_foreign_rows_reject_resume(self):
        path=self.root/'journal.jsonl'
        audit.append_bound(path,{'id':1}); audit.append_bound(path,{'id':1})
        with self.assertRaises(ValueError): audit.load_bound(path,lambda r:r['id'])
        path2=self.root/'foreign.jsonl'
        io.append_journal(path2,{'id':1,'run_fingerprint':'foreign'})
        with self.assertRaises(ValueError): audit.load_bound(path2,lambda r:r['id'])
    def test_interrupted_tail_preserved_before_recovery(self):
        path=self.root/'journal.jsonl'; audit.append_bound(path,{'id':1})
        with path.open('ab') as stream: stream.write(b'{"id":')
        done=audit.load_bound(path,lambda r:r['id'])
        self.assertEqual(list(done),[1])
        backups=list(self.root.glob('journal.jsonl.interrupted-*'))
        self.assertEqual(len(backups),1); self.assertEqual(backups[0].read_bytes(),b'{"id":')
    def test_partial_training_is_preserved_and_not_restarted(self):
        arm=self.root/'arm'; arm.mkdir()
        (arm/'grpo_steps.jsonl').write_text('original bytes')
        with self.assertRaises(ValueError): audit.reject_partial_training(arm)
        self.assertEqual((arm/'grpo_steps.jsonl').read_text(),'original bytes')
    def test_completed_training_reuse_requires_bound_unchanged_weights(self):
        arm=self.root/'arm'; adapter=arm/'lora_adapter'; adapter.mkdir(parents=True)
        (adapter/'adapter_config.json').write_text('{}')
        weights=adapter/'adapter_model.safetensors'; weights.write_bytes(b'fixture')
        io.atomic_json(adapter/'train_stats.json',{'run_fingerprint':audit.RUN_FINGERPRINT,
            'adapter_safetensors_sha256':io.sha256_file(weights)})
        self.assertIsInstance(audit.reject_partial_training(arm),dict)
        weights.write_bytes(b'changed')
        with self.assertRaises(ValueError): audit.reject_partial_training(arm)
    def test_generation_token_ids_and_pinned_decoding_are_preserved(self):
        namespace=runner_namespace()
        response=namespace['generate_pinned_greedy'](Model(),Tokenizer(),[{'role':'user','content':'x'}])
        self.assertEqual(response['prompt_token_ids'],[10,11])
        self.assertEqual(response['completion_token_ids'],[20,21])
        self.assertEqual(response['text'],'#### 7')
        self.assertEqual(Model.last_generation['repetition_penalty'],1.0)
        self.assertIs(Model.last_generation['do_sample'],False)
    def test_completed_training_cannot_be_relabelled_as_another_seed(self):
        arm=self.root/'arm'; adapter=arm/'lora_adapter'; adapter.mkdir(parents=True)
        (adapter/'adapter_config.json').write_text('{}')
        weights=adapter/'adapter_model.safetensors'; weights.write_bytes(b'fixture')
        io.atomic_json(adapter/'train_stats.json',{'run_fingerprint':audit.RUN_FINGERPRINT,
            'adapter_safetensors_sha256':io.sha256_file(weights),'arm':'draft_only','seed':42})
        with self.assertRaises(ValueError): audit.reject_partial_training(arm,expected={'arm':'draft_only','seed':43})
    def test_changed_generation_request_cannot_reuse_cached_answer(self):
        path=self.root/'generations.jsonl'; done={}
        response={'text':'fixture','prompt_token_ids':[1],'completion_token_ids':[2],
                  'input_tokens':1,'output_tokens':1}
        generate=lambda *a,**k:response
        audit.generate_or_replay(path,done,('task',),None,None,[],generate,max_new_tokens=10,seed=42)
        with self.assertRaises(ValueError):
            audit.generate_or_replay(path,done,('task',),None,None,[{'role':'user','content':'changed'}],generate,max_new_tokens=10,seed=42)
    def test_raw_generation_survives_grading_error_and_is_not_regenerated(self):
        namespace=runner_namespace(); calls=[]; failed=[False]
        original_generate=namespace['generate_pinned_greedy']
        def generate(*args,**kwargs):
            calls.append(1); return original_generate(*args,**kwargs)
        def grade(*args):
            if not failed[0]:
                failed[0]=True; raise RuntimeError('fixture scoring interruption')
            return {'pass':True,'status':'OK','source':'fixture'}
        namespace.update(generate_pinned_greedy=generate,grade_mbpp=grade,grade_solution=grade)
        mbpp={'splits':{'eval':['Mbpp/a']},'tasks':{'Mbpp/a':{'prompt':'mbpp'}}}
        he={'splits':{'stage2':['HE/a']},'tasks':{'HE/a':{'prompt':'he'},'HE/b':{'prompt':'heblind'}}}
        gsm=[{'task_id':'gsm8k_1','question':'math','gold':'7'}]
        args=(self.root,[('base_1.5b',None)],mbpp,he,['HE/b'],gsm)
        with self.assertRaises(RuntimeError): namespace['evaluate_all_models'](*args)
        generations=audit.load_bound(self.root/'eval_generations.jsonl',lambda r:tuple(r['key']))
        self.assertEqual(len(generations),1)
        self.assertEqual(next(iter(generations.values()))['response']['text'],'#### 7')
        report=namespace['evaluate_all_models'](*args)
        self.assertEqual(len(calls),4,'Interrupted generation must be replayed, not sampled again')
        self.assertEqual(report['per_model']['base_1.5b']['combined_241']['n'],3)
        episodes=audit.load_bound(self.root/'eval_code_episodes.jsonl',lambda r:(r['model'],r['suite'],r['task_id']))
        self.assertTrue(all(r['turns'][0]['generation']['completion_token_ids']==[20,21] for r in episodes.values()))
        math_rows=audit.load_bound(self.root/'eval_gsm8k_records.jsonl',lambda r:(r['model'],r['task_id']))
        self.assertEqual(next(iter(math_rows.values()))['raw'],'#### 7')
        again=namespace['evaluate_all_models'](*args)
        self.assertEqual(len(calls),4)
        self.assertEqual(again,report)
    def test_preflight_never_opens_model_or_builds_training_pool(self):
        ns=runner_namespace()
        def forbidden(*args,**kwargs): raise AssertionError('Preflight attempted model execution')
        class BannedModel:
            from_pretrained=staticmethod(forbidden)
        ns.update(AutoTokenizer=BannedModel,AutoModelForCausalLM=BannedModel,
            build_pinned_train_pool=forbidden,train_matched_arm=forbidden,evaluate_all_models=forbidden,
            _sha256_obj=io.digest,transformers=types.SimpleNamespace(__version__='fixture'),
            peft=types.SimpleNamespace(__version__='fixture'),
            load_gsm8k_eval_slice=lambda **kw:[{'task_id':f'gsm8k_{i}'} for i in range(100)])
        ns['torch'].__version__='fixture'
        out=self.root/'preflight'; out.mkdir()
        model=self.root/'model'; model.mkdir()
        (model/'config.json').write_text('{}'); (model/'weights.bin').write_bytes(b'fixture')
        mbpp=self.root/'mbpp.json'; he=self.root/'he.json'; gsm=self.root/'gsm.parquet'
        io.atomic_json(mbpp,{'splits':{'eval':[f'Mbpp/{i}' for i in range(120)]},
            'tasks':{f'Mbpp/{i}':{} for i in range(121)}})
        io.atomic_json(he,{'splits':{'stage1':[f'HE/{i}' for i in range(40)],
            'stage2':[f'HE/{i}' for i in range(40,100)]},'tasks':{f'HE/{i}':{} for i in range(161)}})
        gsm.write_bytes(b'fixture')
        args=types.SimpleNamespace(out_dir=out,stage='preflight',model_path=model,gsm_parquet=gsm,
            mbpp_cache=mbpp,he_cache=he,checkpoint_root=None,max_steps=240,group_size=6,lr=4e-5,beta_kl=0.04,smoke=False)
        ns['run_locked'](args)
        self.assertEqual(json.loads((out/'preflight.json').read_text())['status'],'PASS_FILES_ONLY_NO_MODEL_CALLS')
        self.assertFalse((out/'cycle2_rep1_pool.json').exists())
        self.assertFalse(list(out.glob('*generations.jsonl')))
    def test_cli_defaults_to_preflight(self):
        ns=runner_namespace(); seen=[]; ns['run_locked']=lambda args:seen.append(args.stage)
        old=sys.argv
        try:
            sys.argv=['cycle2','--out-dir',str(self.root/'default')]
            ns['main']()
        finally: sys.argv=old
        self.assertEqual(seen,['preflight'])

if __name__=='__main__': unittest.main(verbosity=2)
