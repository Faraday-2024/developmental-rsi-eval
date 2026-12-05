from pathlib import Path
from collections import defaultdict
import json, numpy as np
from dev_eval.common import atomic_json,read_json,read_jsonl,digest
models={}
domains=defaultdict(dict)
overhead=0.
hashes=set()
for run in ['smoke-1p5b-v3','smoke-7b-v3']:
    path=Path('results/EXP-001')/run
    meta=read_json(path/'run.json')
    assert meta['status']=='COMPLETED' and meta['identity']['origin']=='REAL_MODEL'
    hashes.add(meta['identity']['code_sha256'])
    rows=read_jsonl(path/'raw.jsonl')
    assert len(rows)==120 and all(r['status'] not in ['infra_error','format_error'] for r in rows)
    model=meta['identity']['models'][0]['id']
    budget=read_json(path/'budget.json')['spent_seconds']
    times=defaultdict(float)
    for r in rows:
        times[(r['dataset'],r['key'])]+=r['latency_ms']/1000
    load=max(0.,budget-sum(times.values()))
    overhead+=load
    projection=load
    for ds,n in [('gsm8k',500),('arc',300)]:
        values={key[1]:seconds for key,seconds in times.items() if key[0]==ds}
        assert len(values)==20
        domains[ds][model]=values
        projection+=n*np.mean(list(values.values()))
    summary=read_json(path/'summary.json')
    groups=[]
    for g in summary['groups']:
        groups.append(dict(dataset=g['dataset'],n=g['answered_n'],accuracy=g['accuracy'],
            M1_coverage=g['methods']['M1']['coverage'],M2_coverage=g['methods']['M2']['coverage'],
            M1_brier=g['methods']['M1']['brier'],M2_brier=g['methods']['M2']['brier'],B2_brier=g['methods']['B2']['brier']))
    models[model]=dict(run_dir=str(path),smoke_backend_seconds=budget,
        projected_full_backend_seconds=float(projection),
        peak_pytorch_allocated_gib=summary['cost']['peak_vram_bytes']/1024**3,groups=groups)
assert len(hashes)==1
rng=np.random.default_rng(42)
boot=np.full(2000,overhead)
for ds,n in [('gsm8k',500),('arc',300)]:
    keys=sorted(next(iter(domains[ds].values())))
    assert all(set(x)==set(keys) for x in domains[ds].values())
    values=np.array([sum(x[k] for x in domains[ds].values()) for k in keys])
    indexes=rng.integers(0,len(keys),size=(2000,len(keys)))
    boot+=n*values[indexes].mean(axis=1)
point=sum(m['projected_full_backend_seconds'] for m in models.values())/3600
result=dict(scope='REAL_SMOKE_RESOURCE_ESTIMATE_NOT_FORMAL_SCIENCE',models=models,
    projected_full_backend_hours=point,
    question_variation_ci95_hours=[float(x)/3600 for x in np.quantile(boot,[.025,.975])],
    planning_hours_with_50_percent_margin=1.5*point,
    configured_hard_cap_hours=3,formal_config_sha256=digest(read_json('configs/exp001-v3-formal3h.json')),expected_full_generation_calls=4800,
    full_item_model_pairs=1600,formal_model_generations_so_far=0,api_cost=0,
    caveat='Backend timing includes startup; excludes offline reports and billing idle time. CI reflects question variation, not a future speed guarantee.')
atomic_json('manifests/smoke_cost_estimate_v3.json',result)
print(json.dumps(result,indent=2))
