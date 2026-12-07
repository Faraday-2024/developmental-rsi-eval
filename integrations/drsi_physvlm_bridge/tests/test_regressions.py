"""Model-free regressions. Integration tests use the actual pinned upstream modules.

Set PHYSEVOLVE_DIR to the clean pinned checkout. Missing upstream/media dependencies
are reported as SKIP, never as successful integration validation.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from drsi_physvlm_bridge import runtime as rt
from drsi_physvlm_bridge import vlm_anchoring_probe as probe
from drsi_physvlm_bridge import vlm_deanchored_kl_grpo as train


class FilesAndData(unittest.TestCase):
    def test_manifest_rejects_change_and_legacy_output(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'manifest.json'
            rt.claim_manifest(p, {'model':'a'})
            with self.assertRaises(ValueError): rt.claim_manifest(p, {'model':'b'})
            journal=Path(td)/'old.jsonl';journal.write_text('{"answer":"A"}\n')
            with self.assertRaises(ValueError): rt.claim_manifest(Path(td)/'legacy.json',{},journal=journal)

    def test_parallel_manifest_creation(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'manifest.json'
            with ThreadPoolExecutor(max_workers=4) as pool:
                identities=list(pool.map(lambda _:rt.claim_manifest(path,{'same':True}),range(4)))
            self.assertEqual(len(set(identities)),1)
            self.assertEqual(json.loads(path.read_text())['config'],{'same':True})

    def test_journal_tail_preserved_and_repaired(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'run.jsonl';p.write_bytes(b'{"ok":1}\n{"partial":')
            self.assertEqual(rt.read_journal(p,repair_tail=True),[{'ok':1}])
            self.assertEqual(next(Path(td).glob('*.interrupted-*')).read_bytes(),b'{"partial":')
            rt.append_journal(p,{'ok':2})
            self.assertEqual(len(rt.read_journal(p)),2)
            p.write_text('{"ok":1}')
            rt.read_journal(p,repair_tail=True);rt.append_journal(p,{'ok':2})
            self.assertEqual(len(rt.read_journal(p)),2)
            p.write_text('bad\n{"ok":1}\n')
            with self.assertRaises(ValueError):rt.read_journal(p,repair_tail=True)

    def test_single_writer_lock(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'writer.lock'
            with rt.file_lock(p):
                with self.assertRaises(RuntimeError):
                    with rt.file_lock(p):pass

    def test_model_content_changes_identity(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'model';root.mkdir()
            (root/'config.json').write_text('{"model_type":"qwen3_vl"}')
            weights=root/'model.safetensors';weights.write_bytes(b'fixture-only')
            before=rt.model_identity(root,Path(td)/'cache')
            with patch.object(rt,'sha256_file',side_effect=AssertionError('cache not reused')):
                self.assertEqual(rt.model_identity(root,Path(td)/'cache'),before)
            weights.write_bytes(b'replaced-fixture-weights')
            self.assertNotEqual(rt.model_identity(root,Path(td)/'cache'),before)

    def test_split_guard_requires_covered_manifest(self):
        rows=[{'benchmark':'causalphys','sample_id':'train1','video_id':'scene1'}]
        with self.assertRaises(ValueError): train._assert_zero_eval_overlap(rows,None)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'eval.jsonl'
            p.write_text(json.dumps({'benchmark':'causalphys','sample_id':'test1','video_id':'scene2'})+'\n')
            self.assertEqual(train._assert_zero_eval_overlap(rows,p),1)
            for row in [{'benchmark':'causalphys','sample_id':'train1','video_id':'scene2'},
                        {'benchmark':'causalphys','sample_id':'test1','video_id':'scene1'}]:
                p.write_text(json.dumps(row)+'\n')
                with self.assertRaises(ValueError):train._assert_zero_eval_overlap(rows,p)
            p.write_text('[]')
            with self.assertRaises(ValueError):train._assert_zero_eval_overlap(rows,p)

    def test_training_never_deletes_previous_log(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td);old=path/'grpo_steps.jsonl';old.write_text('original evidence\n')
            args=argparse.Namespace(out_dir=path,preflight_only=True)
            with patch.object(train,'_preflight_training',return_value=([],{'versions':{}})):
                with self.assertRaises(ValueError):train.train_vlm_kl_grpo(args)
            self.assertEqual(old.read_text(),'original evidence\n')


class ActualUpstream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=os.environ.get('PHYSEVOLVE_DIR')
        if not root:raise unittest.SkipTest('PHYSEVOLVE_DIR missing: real upstream integration NOT tested')
        sys.path.insert(0,str(Path(root).resolve()))
        try:
            import cv2
            import numpy as np
            from PIL import Image
            import evaluation.common.causalphys as cp
            import evaluation.contphy.evaluator as ct
            import evaluation.physbench.data_loader as pb
        except ImportError as exc:raise unittest.SkipTest(f'Real upstream/media dependency missing: {exc}')
        cls.cv2,cls.np,cls.Image,cls.cp,cls.ct,cls.pb=cv2,np,Image,cp,ct,pb

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.images=[]
        for i,color in enumerate([(255,0,0),(0,255,0),(0,0,255),(255,255,0)]):
            p=self.root/f'choice{i}.png';self.Image.new('RGB',(32,32),color).save(p);self.images.append(p)
        self.video=self.root/'clip.mp4'
        writer=self.cv2.VideoWriter(str(self.video),self.cv2.VideoWriter_fourcc(*'mp4v'),4.0,(32,32))
        if not writer.isOpened():self.skipTest('MP4 encoder unavailable: real video decoding NOT tested')
        for i in range(8):writer.write(self.np.full((32,32,3),i*20,dtype=self.np.uint8))
        writer.release()

    def adapter(self,bench,item):
        module={'causalphys':self.cp,'contphy':self.ct,'physbench':self.pb}[bench]
        with patch.object(module,{'causalphys':'load_causalphys_corpus','contphy':'load_contphy_corpus','physbench':'load_items'}[bench],
                          return_value=[item] if bench=='physbench' else types.SimpleNamespace(items=(item,))):
            answers=self.root/'answers';answers.mkdir(exist_ok=True)
            (answers/'test_answer.json').write_text(json.dumps([{'idx':0,'answer':'A'}]))
            return probe._load_benchmark_adapter(bench,self.root,split='test',n_samples=1,seed=42,
                                                  n_video_frames=None,answers_dir=answers)

    def test_causalphys_actual_image_and_video_builders(self):
        for kind,paths in [('video',(self.video,)),('images',(self.images[0],self.images[1]))]:
            item=types.SimpleNamespace(idx=0,sample_key='cp/0',category='Intervention',subcategory='fixture',
                question='Which option? A. one B. two C. three D. four',gold_answer='A',media_kind=kind,media_paths=paths)
            adapter=self.adapter('causalphys',item)
            for key in ['make_turn0_content','make_base_content']:
                content=adapter[key](item)
                self.assertEqual(content[-1]['type'],'text')
                self.assertIn(content[0]['type'],{'video','image'})

    def phys_item(self):
        # resolve_visual_paths follows the real dataset's video/ and image/ layout.
        (self.root/'video').mkdir(exist_ok=True);(self.root/'image').mkdir(exist_ok=True)
        import shutil
        shutil.copyfile(self.video,self.root/'video'/self.video.name)
        for p in self.images:shutil.copyfile(p,self.root/'image'/p.name)
        return types.SimpleNamespace(idx=0,question='Watch <video>. A. <image> B. <image> C. <image> D. <image>. Choose.',
            file_names=tuple([self.video.name]+[p.name for p in self.images]))

    def test_physbench_actual_mixed_media_order(self):
        item=self.phys_item();adapter=self.adapter('physbench',item)
        content=adapter['make_turn0_content'](item)
        self.assertEqual([c['type'] for c in content if c['type']!='text'],['video','image','image','image','image'])
        self.assertEqual(content[1]['video'].shape[0],8)
        self.assertEqual(adapter['default_max_tokens'],2048)

    def test_contphy_actual_video_metadata_and_guard(self):
        item=types.SimpleNamespace(idx=0,sample_key='ct/0',domain='cloth',qtype='fixture',question='Will it move?',
            gold_answer='A',answer_type='single_choice',video_path=self.video)
        adapter=self.adapter('contphy',item);content=adapter['make_turn0_content'](item)
        frames,metadata=content[0]['video']
        self.assertEqual(frames.shape[0],10);self.assertEqual(metadata['fps'],2.0)
        self.assertNotIn('do_sample_frames',metadata)
        with self.assertRaises(RuntimeError):adapter['packing_guard']({'prompt_token_count':211},family='qwen')

    def test_physbench_selection_matches_official_runner(self):
        from scripts.eval.run_physbench_official_eval import _select_items
        items=[types.SimpleNamespace(idx=i,file_names=(),question='Fixture')for i in range(9)]
        answers=self.root/'answers';answers.mkdir()
        (answers/'test_answer.json').write_text(json.dumps([{'idx':i,'answer':'A','task_type':str(i//3)}for i in range(9)]))
        with patch.object(self.pb,'load_items',return_value=items):
            expected=_select_items(dataset_path=self.root,answers_dir=answers,split='test',n_samples=2,seed=7,stratify=True)
            actual=probe._load_benchmark_adapter('physbench',self.root,split='test',n_samples=2,seed=7,n_video_frames=8,answers_dir=answers)
        self.assertEqual([x.idx for x in actual['items']],[x.idx for x in expected])

    def test_reward_uses_official_parser(self):
        from evaluation.physbench.qwen_official_adapter import parse_physbench_mc_answer
        for raw in ['<answer>A B</answer>','<answer>A</answer> Correction <answer>B</answer>']:
            reward,info=train.compute_physics_reward(raw,'B','single_choice',benchmark='physbench')
            self.assertEqual(info['answer'],parse_physbench_mc_answer(raw));self.assertEqual(reward,0.0)
        self.assertEqual(train.compute_physics_reward('<answer>C</answer>','C','single_choice',benchmark='causalphys')[0],1)

    def test_training_preserves_video_and_option_images(self):
        item=self.phys_item()
        row={'benchmark':'physbench','sample_id':'train/0','media_files':[str(self.root/'video'/self.video.name)]+[str(self.root/'image'/p.name) for p in self.images]}
        content=train._training_content(row,item.question,8)
        self.assertEqual([c['type'] for c in content if c['type']!='text'],['video','image','image','image','image'])

    def test_complete_training_preflight_without_torch(self):
        item=self.phys_item()
        model=self.root/'model';model.mkdir()
        (model/'config.json').write_text('{"model_type":"qwen3_vl"}')
        (model/'model.safetensors').write_bytes(b'fixture-not-model-weights')
        data=self.root/'train.jsonl'
        data.write_text(json.dumps({'benchmark':'physbench','sample_id':'train1','video_id':'scene1',
            'question':item.question,'gold_answer':'A','answer_type':'single_choice',
            'media_files':['video/'+self.video.name]+['image/'+p.name for p in self.images]})+'\n')
        exclusions=self.root/'excluded.jsonl'
        exclusions.write_text(json.dumps({'benchmark':'physbench','sample_id':'test1','video_id':'heldout_scene'})+'\n')
        out=self.root/'training_out';out.mkdir();(out/'train.log').touch()
        args=['--physevolve-checkout',os.environ['PHYSEVOLVE_DIR'],'--model-path',str(model),
              '--train-jsonl',str(data),'--eval-exclude-ids',str(exclusions),'--out-dir',str(out),'--preflight-only']
        with patch.object(train,'add_upstream',return_value=Path(os.environ['PHYSEVOLVE_DIR'])):
            self.assertEqual(train.main(args),0)
            self.assertEqual(train.main(args),0)
        report=json.loads((out/'preflight.json').read_text())
        self.assertEqual(report['eval_overlap_status'],'CHECKED')
        self.assertFalse((out/'training_started.json').exists())

    def test_probe_resume_and_changed_inputs(self):
        class Backend:
            calls=0
            def generate_multimodal_with_metadata(self,content,**kwargs):
                self.calls+=1
                text=content[-1]['text']
                answer='B' if 'Self-Review' in text or text=='fixture question' else 'A'
                return types.SimpleNamespace(text=f'<rationale>fixture</rationale><answer>{answer}</answer>',metadata={'prompt_token_count':400})
        items=[{'id':'item1','gold':'A'}]
        adapter={'get_id':lambda x:x['id'],'get_group':lambda x:'fixture','get_gold':lambda x:x['gold'],
                 'get_answer_type':lambda x:'single_choice','make_turn0_content':lambda x:[{'type':'text','text':'fixture question'}],
                 'make_base_content':lambda x:[{'type':'text','text':'fixture question'}],'parsers':{}}
        backend=Backend();journal=self.root/'probe.jsonl';identity={'model':'test-double','data':'fixed'}
        kwargs=dict(items=items,adapter=adapter,backend=backend,benchmark='causalphys',family='qwen',
                    out_jsonl=journal,max_new_tokens=32,turn0_max_tokens=32,run_identity=identity)
        rows=probe.run_probe_loop(**kwargs);self.assertEqual(backend.calls,5)
        with journal.open('ab')as f:f.write(b'{"partial":')
        self.assertEqual(probe.run_probe_loop(**kwargs),rows);self.assertEqual(backend.calls,5)
        with self.assertRaises(ValueError):probe.run_probe_loop(**{**kwargs,'run_identity':{'model':'other'}})
        with self.assertRaises(ValueError):probe.run_probe_loop(**{**kwargs,'items':[{'id':'item1','gold':'B'}]})

    def test_incomplete_or_duplicate_summary_rejected(self):
        row={'sample_id':'x','stage':'turn0','correct':False,'parsed':True,'group':'g'}
        with self.assertRaises(ValueError):probe.summarize_probe_records([row],'causalphys','fixture')
        with self.assertRaises(ValueError):probe.summarize_probe_records([row,row],'causalphys','fixture')

    def test_merge_rejects_missing_foreign_and_changed_shards(self):
        out=self.root/'merge';out.mkdir();model=self.root/'model';model.mkdir()
        config={'benchmark':'causalphys','model':{'path':str(model.resolve())},'model_tag':'fixture',
                'num_shards':2,'items':[{'id':'0'},{'id':'1'}]}
        protocol=rt.claim_manifest(out/'protocol.json',config)
        args=argparse.Namespace(out_dir=out,benchmark='causalphys',model_path=model)
        for index in range(2):
            identity={'protocol':protocol,'shard_index':index,'ids':[str(index)]}
            path=out/f'shard_{index:02d}_of_02.jsonl'
            fingerprint=rt.claim_manifest(path.with_suffix('.manifest.json'),identity)
            rt.append_journal(path,{'run_fingerprint':fingerprint,'sample_id':str(index),'stage':'turn0',
                'correct':True,'parsed':True,'group':'fixture','gold':'A','answer':'A'})
            rt.atomic_json(path.with_suffix('.complete.json'),{'fingerprint':fingerprint,'rows':1,'journal_sha256':rt.sha256_file(path)})
        self.assertEqual(probe._merge_results(args)['turn0']['n_total'],2)
        foreign=out/'shard_00_of_01.jsonl';foreign.write_text('')
        with self.assertRaises(ValueError):probe._merge_results(args)
        foreign.unlink()
        (out/'shard_00_of_02.jsonl').write_text('{"changed":true}\n')
        with self.assertRaises(ValueError):probe._merge_results(args)

    def test_official_eval_forwards_limits_and_binds_weights(self):
        from drsi_physvlm_bridge import official_eval
        model=self.root/'model';model.mkdir()
        (model/'config.json').write_text('{"model_type":"qwen3_vl"}')
        weights=model/'model.safetensors';weights.write_bytes(b'test-double')
        item=types.SimpleNamespace(idx=0,sample_key='cp/0',category='Intervention',question='Choose A B C D',
                                   gold_answer='A',media_paths=(self.images[0],))
        adapter={'items':[item],'get_id':lambda x:x.sample_key,'get_gold':lambda x:x.gold_answer,
                 'get_answer_type':lambda x:'single_choice','get_group':lambda x:x.category,
                 'make_turn0_content':lambda x:[]}
        upstream=Path(os.environ['PHYSEVOLVE_DIR'])
        argv=['--benchmark','causalphys','--physevolve-checkout',str(upstream),'--dataset-dir',str(self.root),
              '--model-path',str(model),'--out-dir',str(self.root/'eval'),'--n-samples','1','--seed','7']
        with patch.object(official_eval,'add_upstream',return_value=upstream),\
             patch.object(official_eval,'_load_benchmark_adapter',return_value=adapter),\
             patch.object(official_eval.subprocess,'run',return_value=types.SimpleNamespace(returncode=0))as run:
            self.assertEqual(official_eval.main(argv),0)
            cmd=run.call_args.args[0]
            self.assertEqual(cmd[cmd.index('--n-samples')+1],'1')
            self.assertEqual(cmd[cmd.index('--seed')+1],'7')
            weights.write_bytes(b'new-weight-content')
            with self.assertRaises(ValueError):official_eval.main(argv)
            self.assertEqual(run.call_count,1)


if __name__=='__main__':unittest.main()
