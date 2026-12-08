"""CPU audit of the captured completed cells, not new model evaluation."""
import ast
import argparse
from collections import Counter,defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys

parser=argparse.ArgumentParser()
parser.add_argument('--snapshot',type=Path,required=True,help='Private frozen capture, not the public projection')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
ROOT=args.snapshot
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def rows(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
capture=read(ROOT/'CAPTURE_MANIFEST.json')
for name,meta in capture['files'].items():assert sha(ROOT/name)==meta['sha256']
spec=importlib.util.spec_from_file_location('_audit_spectrum_dgp',ROOT/'bsm_dgp/dgp.py')
dgp=importlib.util.module_from_spec(spec);sys.modules[spec.name]=dgp;spec.loader.exec_module(dgp)
names={'_interval_bounds','_normalize_intervals','_complement_intervals','_intersect_intervals','_measure',
 'build_gt_available_from_tx','build_official_gt_available','score_bsm_report','parse_transmitters_json',
 'generate_synthetic_world','parse_gsm8k_answer','gsm8k_match'}
tree=ast.parse((ROOT/'drsi_7b_dev_curriculum.py').read_text(encoding='utf-8'))
namespace={'math':math,'random':random,'json':json,'re':re,'ChannelDef':dgp.ChannelDef,'SpectrumDGP':dgp.SpectrumDGP}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'captured_cpu_functions','exec'),namespace)
worlds={seed:namespace['generate_synthetic_world'](seed,width,n_stages=3,scans_per_stage=10) for seed,width in [(9001,150.),(9002,180.),(9003,200.)]}
official_meta=read(ROOT/'bsm_official/mixed_grid_lifecycle_metadata.json')
official_gt,official_band=namespace['build_official_gt_available'](official_meta)

def independent_iou(transmitters,gt,band):
    occupied=[]
    for tx in transmitters:
        try:cf,bw=float(tx['center_freq']),float(tx['bandwidth'])
        except (KeyError,TypeError,ValueError):continue
        if math.isfinite(cf) and math.isfinite(bw) and bw>0:
            occupied.append((max(0,cf-bw/2),min(band,cf+bw/2)))
    edges=sorted({0.,float(band)}|{edge for pair in gt+occupied for edge in pair if 0<=edge<=band})
    overlap=union=0.
    for lo,hi in zip(edges,edges[1:]):
        mid=(lo+hi)/2
        true_free=any(a<=mid<b for a,b in gt)
        pred_free=not any(a<=mid<b for a,b in occupied)
        overlap+=(hi-lo)*(true_free and pred_free)
        union+=(hi-lo)*(true_free or pred_free)
    return overlap/union if union else 1.

records=[];math_records=[];manifest_checks={}
for directory in ['results/drsi_7b_dev_curriculum_v1','results/drsi_7b_dev_curriculum_v1_priority_eval']:
    manifest=read(ROOT/directory/'run_manifest.json');config=manifest['config'];fp=manifest['fingerprint']
    assert digest(config)==fp
    if 'core_script_sha256' in config:
        assert sha(ROOT/'eval_priority_dev7b.py')==config['script_sha256']
        assert sha(ROOT/'drsi_7b_dev_curriculum.py')==config['core_script_sha256']
    else:assert sha(ROOT/'drsi_7b_dev_curriculum.py')==config['script_sha256']
    assert sha(ROOT/'bsm_official/mixed_grid_lifecycle.jsonl')==config['official_corpus_sha256']
    rs=rows(ROOT/directory/'eval_records.jsonl');ms=rows(ROOT/directory/'eval_gsm8k_records.jsonl')
    assert all(r['run_fingerprint']==fp for r in rs+ms)
    assert len({(r['model'],r['suite'],r['condition'],r['step_idx']) for r in rs})==len(rs)
    records.extend(rs);math_records.extend(ms)
    manifest_checks[directory]={'fingerprint':fp,'rf_rows':len(rs),'math_rows':len(ms),'code_and_official_data_hashes_verified':True}
assert len({(r['model'],r['suite'],r['condition'],r['step_idx']) for r in records})==len(records)
independent_rounding_ties=0
for row in records:
    if row['suite']=='official_bsm90':gt,band=official_gt,official_band
    else:
        world=worlds[int(row['suite'].split('w')[-1])];gt,band=world['gt_avail'],world['band_width']
    tx,ok=namespace['parse_transmitters_json'](row['raw'])
    assert ok==row['parsed_ok'] and len(tx)==row['n_reported_tx']
    score=independent_iou(tx,gt,band) if ok else 0.
    assert abs(score-row['iou'])<=0.000050001,(row['model'],row['suite'],row['condition'],row['step_idx'],score,row['iou'])
    project_score=namespace['score_bsm_report'](tx,gt,band) if ok else 0.
    assert project_score==row['iou']
    independent_rounding_ties+=round(score,4)!=row['iou']
    assert row['at_cap']==(row['output_tokens']>=1536)
for row in math_records:
    pred=namespace['parse_gsm8k_answer'](row['raw'])
    assert pred==row['pred'] and namespace['gsm8k_match'](pred,row['gold'])==row['correct']

groups=defaultdict(list)
for row in records:
    domain='official_bsm90' if row['suite']=='official_bsm90' else 'synthetic_worlds_90'
    groups[(row['model'],domain,row['condition'])].append(row)
table=[]
for (model,domain,condition),rs in sorted(groups.items()):
    valid=[r for r in rs if r['parsed_ok']]
    table.append({'model':model,'domain':domain,'condition':condition,'n':len(rs),'expected':90,'complete':len(rs)==90,
        'mean_iou':statistics.mean(r['iou'] for r in rs),'parsed':len(valid),'at_cap':sum(r['at_cap'] for r in rs),
        'parsed_only_mean_iou':statistics.mean(r['iou'] for r in valid) if valid else None,
        'stage_means':{str(stage):statistics.mean(r['iou'] for r in rs if r['stage_idx']==stage) for stage in sorted({r['stage_idx'] for r in rs})}})
def paired(model_a,model_b,domain,condition):
    aa={(r['suite'],r['step_idx']):r for r in groups[(model_a,domain,condition)]}
    bb={(r['suite'],r['step_idx']):r for r in groups[(model_b,domain,condition)]}
    keys=sorted(aa.keys()&bb.keys());valid=[k for k in keys if aa[k]['parsed_ok'] and bb[k]['parsed_ok']]
    return {'n_matched':len(keys),'mean_diff':statistics.mean(aa[k]['iou']-bb[k]['iou'] for k in keys),
        'both_valid_n':len(valid),'both_valid_mean_diff':statistics.mean(aa[k]['iou']-bb[k]['iou'] for k in valid) if valid else None,
        'both_valid_note':'Post-output diagnostic subset, not an unbiased isolated causal effect of formatting.',
        'per_world_or_suite_diff':{suite:statistics.mean(aa[k]['iou']-bb[k]['iou'] for k in keys if k[0]==suite) for suite in sorted({k[0] for k in keys})}}
comparisons={}
for domain in ('official_bsm90','synthetic_worlds_90'):
    for condition in ('icl_raw','anchored_corrupted_prev_map'):
        comparisons[f'dev_vs_base/{domain}/{condition}']=paired('dev_curriculum_7b','base_7b',domain,condition)
for condition in ('icl_raw','anchored_corrupted_prev_map','deanchored_evidence_map'):
    comparisons[f'dev_vs_direct/official_bsm90/{condition}']=paired('dev_curriculum_7b','direct_icl_rl','official_bsm90',condition)
comparisons['dev_vs_direct/partial_synthetic_icl_raw']=paired('dev_curriculum_7b','direct_icl_rl','synthetic_worlds_90','icl_raw')
for domain in ('official_bsm90','synthetic_worlds_90'):
    for condition in ('icl_raw','anchored_corrupted_prev_map','deanchored_evidence_map'):
        if groups[('stateless_only',domain,condition)] and groups[('dev_curriculum_7b',domain,condition)]:
            comparisons[f'dev_vs_stateless/{domain}/{condition}']=paired('dev_curriculum_7b','stateless_only',domain,condition)

train_worlds={1000+i:namespace['generate_synthetic_world'](1000+i,[132.,144.,156.,180.,192.,204.][i%6]) for i in range(40)}
training={};candidate_count=0
for arm in ('direct_icl_rl','stateless_only','dev_curriculum_7b'):
    rs=rows(ROOT/'results/drsi_7b_dev_curriculum_v1'/arm/'train_steps.jsonl')
    assert len(rs)==180 and [r['step'] for r in rs]==list(range(1,181))
    stats=read(ROOT/'results/drsi_7b_dev_curriculum_v1'/arm/'lora_adapter/train_stats.json')
    assert sum(r['updated'] for r in rs)==stats['effective_updates']
    total_tokens=0;ncand=0
    for row in rs:
        world=train_worlds[row['world_seed']];band=world['band_width'];gt=world['gt_avail']
        if row['stage_tag']=='stateless_grpo':
            active=set(world['scans'][row['scan_idx']]['active_channel_ids'])
            gt=namespace['build_gt_available_from_tx']([c for c in world['channels'] if c['id'] in active],band)
        if 'candidates' in row:
            assert len(row['candidates'])==4
            rewards=[]
            for cand in row['candidates']:
                tx,ok=namespace['parse_transmitters_json'](cand['raw'])
                independent=independent_iou(tx,gt,band) if ok else 0.
                score=namespace['score_bsm_report'](tx,gt,band) if ok else 0.
                reward=max(0.,score-(0.05 if len(tx)>20 else 0.)) if ok else 0.
                assert abs(independent-cand['iou'])<=0.000050001
                assert abs(score-cand['iou'])<1e-8 and abs(round(reward,4)-cand['reward'])<1e-8
                assert len(cand['completion_token_ids'])==cand['out_tokens']
                rewards.append(reward);ncand+=1
            assert abs(statistics.mean(rewards)-row['mean_r'])<=0.000050001
            assert sum(c['out_tokens'] for c in row['candidates'])==row['total_comp_tokens']
            total_tokens+=row['total_comp_tokens']
        else:total_tokens+=row['completion_tokens']
    assert total_tokens==stats['total_completion_tokens']
    candidate_count+=ncand
    training[arm]={'steps':180,'effective_updates':stats['effective_updates'],'tokens':total_tokens,'grpo_candidates':ncand,
        'sft_steps':sum('candidates' not in r for r in rs),'sft_target_raw_saved':False,'stage_tags':dict(Counter(r['stage_tag'] for r in rs)),
        'train_seconds':stats['train_seconds'],'seed':stats['seed']}
math_summary={m:{'n':len([r for r in math_records if r['model']==m]),'correct':sum(r['correct'] for r in math_records if r['model']==m)} for m in sorted({r['model'] for r in math_records})}
out={'captured_utc':capture['captured_utc'],'status':'PASS_CAPTURED_SCORES_AND_REWARD_ARITHMETIC','snapshot_manifest_files':len(capture['files']),
    'rf_records_verified':len(records),'math_records_verified':len(math_records),'training_candidates_verified':candidate_count,
    'independent_interval_partition_rounding_ties':independent_rounding_ties,
    'manifests':manifest_checks,'table':table,'comparisons':comparisons,'training':training,'math':math_summary,
    'training_world_seeds_disjoint_from_three_test_seeds':not bool(set(train_worlds)&set(worlds)),
    'one_test_bandwidth_present_in_training':180.,
    'scientific_limits':['One training seed; no across-seed replication.',
    'Curriculum, supervised labels, prompt/data mix, actual updates and training RNG differ across arms; stage ordering or prerequisites are not isolated.',
    'Only final adapters were saved; no intermediate ability evaluation or checkpoints demonstrate gradual acquisition.',
    'Official raw-history condition still collapses; 3 synthetic worlds are the complete new-world test set, not90 independent environments.',
    'Synthetic worlds use the same generator as training; new seeds/layouts are not broad cross-domain transfer.',
    ('The stateless-training control is complete in this snapshot.' if sum(r['model']=='stateless_only' for r in records)==450 else 'The stateless-training control remains incomplete in this snapshot.')+' Direct RL lacks full synthetic and math evaluation after the original queue was stopped.',
    'Priority runner overwrites its manifest and does not reload journals on restart; do not restart into the same directory.',
    'LoRA initialization is not explicitly torch-seeded in train_arm; seed42 is not a complete reproducibility guarantee.',
    'GRPO candidate texts and IDs are present, but SFT target texts/IDs and training prompts are not in step journals.']}
args.output.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'status':out['status'],'rf':len(records),'math':len(math_records),'training_candidates':candidate_count,'table':table,'comparisons':comparisons,'math_summary':math_summary},indent=2))
