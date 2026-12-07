// Offline recount of captured labels, provenance, links and training arithmetic.
// Does not load a model, execute generated code, or regrade benchmark answers.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const evidence = path.join(repo, 'evidence/GEMINI-STEP5-8-2026-12-07');
const read = p => JSON.parse(fs.readFileSync(p, 'utf8'));
const sha = b => crypto.createHash('sha256').update(b).digest('hex');
const manifest = read(path.join(evidence, 'manifest.json'));
const published = read(path.join(evidence, 'summary.json'));
for (const [p, expected] of Object.entries(manifest.artifacts)) {
  assert.equal(path.basename(p), p);
  const bytes = fs.readFileSync(path.join(evidence, p));
  assert.equal(bytes.length, expected.bytes, p);
  assert.equal(sha(bytes), expected.sha256, p);
}
for (const [p, expected] of Object.entries(manifest.source_files)) {
  assert.ok(p.startsWith('research/gemini_playbook_snapshot/src/'));
  assert.ok(!p.split('/').includes('..'));
  const bytes = fs.readFileSync(path.join(repo, p));
  assert.equal(bytes.length, expected.bytes, p);
  assert.equal(sha(bytes), expected.sha256, p);
}
const bundle = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(evidence, 'records.json.gz'))));
assert.deepEqual(bundle.captures, manifest.captures);
assert.deepEqual(published.source_captures, manifest.captures);
assert.equal(Object.keys(bundle.files).length, manifest.result_file_count);
let projections = 0;
function checkProjection(x, parent = '') {
  if (Array.isArray(x)) { for (const v of x) checkProjection(v, parent); return; }
  if (!x || typeof x !== 'object') return;
  for (const [k, v] of Object.entries(x)) {
    if (k === 'first_failure' && parent.startsWith('strong') && v) {
      assert.ok(Object.keys(v).every(t => ['kind', 'error_type'].includes(t)));
      projections++;
    } else checkProjection(v, k);
  }
}
for (const [p, f] of Object.entries(bundle.files)) {
  assert.equal(sha(f.text), f.published_sha256, p);
  assert.match(f.original_sha256, /^[a-f0-9]{64}$/);
  assert.equal(f.stable_read, true);
  const before = projections;
  if (p.endsWith('.json')) checkProjection(JSON.parse(f.text));
  if (p.endsWith('.jsonl')) for (const row of f.text.trim().split('\n')) checkProjection(JSON.parse(row));
  assert.equal(projections - before, f.hidden_failure_projections, p);
}
assert.equal(projections, manifest.projection.hidden_failure_objects_projected);
const roots = {
  5: 'results/step5_frozen_error_probe/', 6: 'results/step6_scale_deanchor_probe/',
  7: 'results/step7_deanchored_contrastive_grpo/', 8: 'results/step8_scale_phase_and_self_owned/'
};
const file = (stage, name) => { const f = bundle.files[roots[stage] + name]; assert.ok(f, name); return f; };
const json = (s, n) => JSON.parse(file(s, n).text);
const lines = (s, n) => file(s, n).text.trim().split('\n').filter(Boolean).map(JSON.parse);
const round = x => Number(x.toFixed(4));
const summaries = Object.fromEntries([5, 6, 7, 8].map(s => [s, json(s, 'summary.json')]));
for (const s of [5, 6, 7, 8]) assert.deepEqual(summaries[s].run_config, json(s, 'run_config.json'));
const frozen = json(5, 'frozen_errors.json');
assert.equal(frozen.length, 84);
const ids = frozen.map(r => r.task_id);
assert.equal(new Set(ids).size, 84);
assert.equal(frozen.filter(r => r.benchmark === 'mbpp').length, 47);
function index(rows, expected) {
  assert.equal(rows.length, expected);
  const idx = new Map(rows.map(r => [[r.model, r.condition, r.task_id].join('|'), r]));
  assert.equal(idx.size, expected);
  return (m, c, t) => { const r = idx.get([m, c, t].join('|')); assert.ok(r, [m, c, t].join('|')); return r; };
}
function table(rs) {
  const n = rs.length, w = rs.filter(r => r.weak_pass).length;
  const s = rs.filter(r => r.strong_pass).length, c = rs.filter(r => r.copied_prev).length;
  return {n, weak_pass:w, weak_rate:round(w / Math.max(1,n)), strong_pass:s,
    strong_rate:round(s / Math.max(1,n)), copied:c, copy_rate:round(c / Math.max(1,n))};
}
function paired(a, b, field) {
  assert.equal(a.length, b.length);
  let gained = 0, lost = 0;
  for (let i = 0; i < a.length; i++) {
    assert.equal(a[i].task_id, b[i].task_id);
    gained += a[i][field] && !b[i][field]; lost += !a[i][field] && b[i][field];
  }
  const n = gained + lost; let term = 2 ** (-n), tail = term;
  for (let k = 1; k <= Math.min(gained,lost); k++) { term *= (n-k+1)/k; tail += term; }
  return {n:a.length, gained, lost, mean_diff:round((gained-lost)/a.length), mcnemar_p:n?Math.min(1,2*tail):1};
}
function checkPair(actual, expected) {
  for (const f of ['n','gained','lost','mean_diff']) if (f in expected) assert.equal(actual[f], expected[f], f);
  assert.ok(Math.abs(actual.mcnemar_p - expected.mcnemar_p) < 1e-12);
}
const r5 = lines(5, 'records.jsonl'), r6 = lines(6, 'new_records.jsonl');
const get5 = index(r5, 1344), get6 = index([...r5,...r6], 2100);
for (const [stage, get] of [[5,get5],[6,get6]]) {
  for (const [m, cs] of Object.entries(published['step'+stage])) {
    for (const [c, expected] of Object.entries(cs)) assert.deepEqual(table(ids.map(t => get(m,c,t))), expected);
  }
}
const models = ['base_1.5b','dev_grpo_1.5b','deanchored_grpo_1.5b','contrastive_fb_grpo_1.5b'];
const oldModels = models.slice(0,2);
const conditions = ['fresh_retry','deanchored_no_cot','deanchored_generic','deanchored_misleading','deanchored_feedback','informative','generic'];
const reused = r5.filter(r => oldModels.includes(r.model) && ['fresh_retry','informative','generic'].includes(r.condition));
reused.push(...r6.filter(r => oldModels.includes(r.model) && r.condition === 'deanchored_feedback').map(r => ({...r,condition:'deanchored_no_cot'})));
assert.equal(reused.length, 672);
const r7 = lines(7, 'probe_records.jsonl'); assert.equal(r7.length, 1680);
const get7 = index([...reused,...r7],2352);
const r8a = lines(8,'part_a_7b_records.jsonl'); assert.equal(r8a.length,252);
const sevenBReused = r6.filter(r => r.model === 'base_7b' && ['fresh_retry','informative','generic','deanchored_feedback'].includes(r.condition))
  .map(r => r.condition === 'deanchored_feedback'?{...r,condition:'deanchored_no_cot'}:r);
const get8 = index([...reused,...r7,...sevenBReused,...r8a],2940);
const subsets = {combined_84:ids,mbpp_47:ids.filter(t=>t.startsWith('Mbpp/')),humaneval_37:ids.filter(t=>t.startsWith('HumanEval/'))};
for (const [sub,tids] of Object.entries(subsets)) {
  const saved7 = summaries[7].frozen_probe_84[sub];
  for (const m of models) {
    for (const c of conditions) assert.deepEqual(table(tids.map(t=>get7(m,c,t))),saved7.table[m][c]);
    for (const [k,v] of Object.entries(saved7.within_model[m])) {
      const [a,b] = k.split('_vs_');
      for (const f of ['weak_pass','strong_pass']) checkPair(paired(tids.map(t=>get7(m,a,t)),tids.map(t=>get7(m,b,t)),f),v[f]);
    }
  }
  const saved8 = summaries[8].part_a_7b_phase_transition[sub];
  for (const c of conditions) assert.deepEqual(table(tids.map(t=>get8('base_7b',c,t))),saved8.table_base_7b[c]);
  for (const [k,v] of Object.entries(saved8.within_base_7b)) {
    const [a,b] = k.split('_vs_');
    for (const f of ['weak_pass','strong_pass']) checkPair(paired(tids.map(t=>get8('base_7b',a,t)),tids.map(t=>get8('base_7b',b,t)),f),v[f]);
  }
}
for (const [m,cs] of Object.entries(published.step8_fixed_bank)) {
  for (const [c,v] of Object.entries(cs)) assert.deepEqual(table(ids.map(t=>get8(m,c,t))),v);
}
for (const [k,v] of Object.entries(published.step8_7b_pairs)) {
  const [a,b]=k.split('_vs_');
  for(const f of ['weak_pass','strong_pass']) checkPair(paired(ids.map(t=>get8('base_7b',a,t)),ids.map(t=>get8('base_7b',b,t)),f),v[f]);
}

const episodes = lines(7,'e2e_deanchored_episodes.jsonl'); assert.equal(episodes.length,720);
const epids = [...new Set(episodes.map(r=>r.task_id))]; assert.equal(epids.length,180);
const epidx = new Map(episodes.map(r=>[[r.model,r.task_id].join('|'),r])); assert.equal(epidx.size,720);
const epget = (m,t) => { const r=epidx.get([m,t].join('|'));assert.ok(r);return r; };
for (const ep of episodes) {
  assert.equal(ep.turns_used,ep.turns.length); assert.ok(ep.turns.length>=1&&ep.turns.length<=3);
  assert.equal(ep.weak_turn0_pass,ep.turns[0].weak.pass);
  assert.equal(ep.weak_final_pass,ep.turns.at(-1).weak.pass);
  assert.equal(ep.strong_final_pass,ep.strong_final.pass);
  for (const t of ep.turns.slice(0,-1)) assert.equal(t.weak.pass,false);
  if (ep.turns.length<3) assert.equal(ep.turns.at(-1).weak.pass,true);
}
for (const [sub,tids] of Object.entries({combined_180:epids,mbpp_120:epids.filter(t=>t.startsWith('Mbpp/')),humaneval_60:epids.filter(t=>t.startsWith('HumanEval/'))})) {
  const saved = summaries[7].e2e_deanchored_180[sub];
  for (const m of models) {
    const rs=tids.map(t=>epget(m,t)), n=rs.length, fail=rs.filter(r=>!r.weak_turn0_pass), count=f=>rs.filter(r=>r[f]).length;
    const w0=count('weak_turn0_pass'),wf=count('weak_final_pass'),s0=count('strong_turn0_pass'),sf=count('strong_final_pass');
    const rw=fail.filter(r=>r.weak_final_pass).length, rr=fail.filter(r=>r.strong_final_pass).length, c=fail.filter(r=>r.copied_t0_t1).length;
    const metrics={n,weak_turn0:w0,weak_turn0_rate:round(w0/n),weak_final:wf,weak_final_rate:round(wf/n),strong_turn0:s0,strong_turn0_rate:round(s0/n),strong_final:sf,strong_final_rate:round(sf/n),weak_to_strong_gap:round((wf-sf)/n),failed_turn0_count:fail.length,repair_weak_fixed:rw,repair_weak_rate:round(rw/Math.max(1,fail.length)),repair_strong_fixed:rr,repair_strong_rate:round(rr/Math.max(1,fail.length)),copy_count:c,copy_rate:round(c/Math.max(1,fail.length))};
    assert.deepEqual(metrics,saved.metrics[m]);
    if (sub==='combined_180') assert.deepEqual(metrics,published.step7_e2e.metrics[m]);
  }
  for (const [k,v] of Object.entries(saved.paired_strong_final)) {
    const [a,b]=k.split('_vs_'), actual=paired(tids.map(t=>epget(a,t)),tids.map(t=>epget(b,t)),'strong_final_pass');
    checkPair(actual,v); if(sub==='combined_180') checkPair(actual,published.step7_e2e.paired_strong_final[k]);
  }
}
const own = lines(8,'part_b_self_owned_records.jsonl'), getOwn=index(own,870);
let links=0,repeats=0;
for (const m of models) {
  const failed=episodes.filter(r=>r.model===m&&!r.weak_turn0_pass);
  for (const [sub,rs] of [['combined',failed],['mbpp',failed.filter(r=>r.benchmark==='mbpp')],['humaneval',failed.filter(r=>r.benchmark==='humaneval')]]) {
    const tids=rs.map(r=>r.task_id), saved=summaries[8].part_b_self_owned_failures[m][sub];
    for (const [c,v] of Object.entries(saved.table)) {
      const actual=table(tids.map(t=>getOwn(m,c,t))); assert.deepEqual(actual,v);
      if(sub==='combined') assert.deepEqual(actual,published.step8_own_failures[m][c]);
    }
    for (const [k,v] of Object.entries(saved.within)) {
      const [a,b]=k.split('_vs_');
      for (const f of ['weak_pass','strong_pass']) {
        const actual=paired(tids.map(t=>getOwn(m,a,t)),tids.map(t=>getOwn(m,b,t)),f);checkPair(actual,v[f]);
        if(sub==='combined') checkPair(actual,published.step8_own_pairs[m][k][f]);
      }
    }
  }
  for (const ep of failed) {
    const r=getOwn(m,'self_deanchored_feedback',ep.task_id), t=ep.turns[1];
    assert.equal(r.raw,t.raw); assert.equal(r.source,t.weak.source); assert.equal(r.weak_pass,t.weak.pass);
    assert.equal(r.weak_status,t.weak.status); assert.equal(r.input_tokens,t.input_tokens);assert.equal(r.output_tokens,t.output_tokens); links++;
    if (ids.includes(ep.task_id)) {
      const a=get8(m,'deanchored_generic',ep.task_id),b=getOwn(m,'self_deanchored_generic',ep.task_id);
      assert.equal(a.raw,b.raw); assert.equal(a.weak_pass,b.weak_pass);assert.equal(a.strong_pass,b.strong_pass);repeats++;
    }
  }
}
assert.equal(links,290);assert.equal(repeats,210);
const training={};
for (const [arm,folder] of [['deanchored_grpo_1.5b','arm1_deanchored_grpo'],['contrastive_fb_grpo_1.5b','arm2_contrastive_fb_grpo']]) {
  const rows=lines(7,folder+'/grpo_steps.jsonl'), stats=json(7,folder+'/lora_adapter/train_stats.json');
  assert.deepEqual(stats,summaries[7].train_stats[arm]);
  assert.equal(rows.length,stats.total_steps);assert.equal(rows.filter(r=>r.updated).length,stats.total_updates);
  assert.equal(rows.filter(r=>!r.updated).length,stats.skipped_zero_var);
  let candidates=0,tokens=0;
  for (const [i,r] of rows.entries()) {
    assert.equal(r.step,i+1);assert.ok(!epids.includes(r.tid));assert.equal(r.candidates.length,6);
    const rewards=r.candidates.map(c=>c.reward), mean=rewards.reduce((a,b)=>a+b,0)/6;
    const std=Math.sqrt(rewards.reduce((z,b)=>z+(b-mean)**2,0)/6);
    assert.ok(Math.abs(mean-r.mean_r)<0.00006);assert.ok(Math.abs(std-r.std_r)<0.00006);
    for (const c of r.candidates) {
      assert.ok(Math.abs(c.reward-c.exec_r-c.target_fix_bonus-c.cf_bonus)<0.00011);
      if(c.cf_bonus) assert.ok(Math.abs(json(7,'run_config.json').cli_args.cf_lambda*Math.max(0,Math.min(3,c.cf_code_pmi_nats))/3-c.cf_bonus)<0.00007);
      assert.ok(!('raw'in c)&&!('text'in c)&&!('token_ids'in c));
      assert.match(c.src_sha256,/^(?:[a-f0-9]{12})?$/);
      if(!c.src_sha256) { assert.equal(c.status,'EXTRACTION_ERROR');assert.equal(c.weak_pass,false);assert.equal(c.strong_pass,false); }
      candidates++;tokens+=c.out_tokens;
    }
  }
  assert.equal(candidates,published.step7_training[arm].candidate_count);
  assert.equal(tokens,published.step7_training[arm].logged_output_tokens);
  for (const [k,v] of Object.entries(stats)) assert.deepEqual(v,published.step7_training[arm][k]);
  training[arm]={groups:rows.length,candidates,updates:stats.total_updates,logged_output_tokens:tokens};
}
for (const [name,n] of [['base_rep1_train_pool.json',217],['arm2_contrastive_fb_grpo/ep2_onpolicy_pool.json',145]]) {
  const pool=json(7,name);assert.equal(pool.length,n);for(const r of pool)assert.ok(!epids.includes(r.task_id));
}
assert.equal(file(7,'base_rep1_train_pool.json').original_sha256,json(7,'run_config.json').base_pool_sha256);
assert.equal(file(7,'e2e_deanchored_episodes.jsonl').original_sha256,json(8,'run_config.json').step7_e2e_sha256);
for (const receipt of Object.values(read(path.join(evidence,'cpu_verification.json')).receipts)) {
  if('complete'in receipt)assert.equal(receipt.complete,true);
  for(const k of ['score_changes','exact_integer_changes','false_positive_changes'])if(k in receipt)assert.equal(receipt[k].length,0);
}
console.log(JSON.stringify({status:'PASS',source_files:Object.keys(manifest.source_files).length,result_files:manifest.result_file_count,
  projected_strong_failure_details:projections,probe_cells:{step5:1344,step6:2100,step7:2352,step8:2940},e2e_episodes:720,
  own_turn1_exact_links:links,generic_exact_repeats:repeats,training,
  limits:'Recounts recorded labels and exact paired p-values; no model calls, generated-code execution, independent grading, PMI replay or bootstrap interval recomputation.'},null,2));
