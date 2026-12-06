// Analysis only: hash and stored-label checks. Never imports model code or executes generated code.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const dir = path.join(root, 'evidence/GEMINI-2026-12-07');
const sha = x => crypto.createHash('sha256').update(x).digest('hex');
const read = f => JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
const manifest = read('manifest.json');
for (const [name, info] of Object.entries(manifest.artifacts)) {
  const bytes = fs.readFileSync(path.join(dir, name));
  assert.equal(sha(bytes), info.sha256, name+' hash');
  assert.equal(bytes.length, info.bytes, name+' size');
}
for (const [name, info] of Object.entries(manifest.source_files)) {
  const bytes = fs.readFileSync(path.join(root, name));
  assert.equal(sha(bytes), info.sha256, name+' source hash');
  assert.equal(bytes.length, info.bytes, name+' source size');
}
const records = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(dir, 'records.json.gz'))));
const summary = read('summary.json');
const metadata = read('runtime_metadata.json');
const review = read('review.json');
assert.equal(records.captured_utc, manifest.source_capture_utc);
assert.equal(Object.keys(records.files).length, manifest.result_file_count);
let projected = 0;
function checkProjection(x, parent='') {
  if (Array.isArray(x)) return x.forEach(y => checkProjection(y,parent));
  if (!x || typeof x !== 'object') return;
  for (const [k,v] of Object.entries(x)) {
    if (k==='first_failure' && parent.startsWith('strong') && v) {
      assert.ok(Object.keys(v).every(y => ['kind','error_type'].includes(y)), 'hidden strong-test detail');
      projected++;
    } else checkProjection(v,k);
  }
}
function parse(name) {
  const text = records.files[name].text;
  return name.endsWith('.jsonl') ? text.split('\n').filter(Boolean).map(l=>JSON.parse(l)) : JSON.parse(text);
}
for (const [name, file] of Object.entries(records.files)) {
  assert.ok(name.startsWith('results/'));
  assert.equal(sha(file.text),file.published_sha256,name+' result hash');
  assert.ok(file.stable_read);
  assert.match(file.original_sha256,/^[a-f0-9]{64}$/);
  if (/\.jsonl?$/.test(name)) checkProjection(parse(name));
}
assert.equal(projected,manifest.projection.hidden_failure_objects_projected);
const arms = ['base_1.5b_diag','draft_only_grpo_1.5b','repair_only_grpo_1.5b','dev_grpo_1.5b'];
const rows = Object.fromEntries(arms.map(a=>[a,[]]));
const files = [
  'results/step3_kl_grpo_1.5b/eval_mbpp_episodes.jsonl',
  'results/step3_kl_grpo_1.5b/eval_he_episodes.jsonl',
  'results/step4_draft_only_1.5b/eval_mbpp_episodes.jsonl',
  'results/step4_draft_only_1.5b/eval_he_episodes.jsonl',
  'results/step4_repair_only_1.5b/eval_mbpp_episodes.jsonl',
  'results/step4_repair_only_1.5b/eval_he_episodes.jsonl',
];
for (const f of files) for (const r of parse(f)) { assert.ok(rows[r.arm]); rows[r.arm].push(r); }
const sum = (rs, fn) => rs.reduce((s,r)=>s+Number(fn(r)),0);
const table = {};
for (const arm of arms) {
  const rs=rows[arm];
  const ids=new Set(rs.map(r=>r.task_id));
  assert.equal(rs.length,180,arm+' count'); assert.equal(ids.size,180,arm+' unique IDs');
  assert.equal(rs.filter(r=>r.task_id.startsWith('Mbpp/')).length,120);
  assert.equal(rs.filter(r=>r.task_id.startsWith('HumanEval/')).length,60);
  for (const r of rs) {
    for (const k of ['strong_turn0_pass','strong_final_pass','weak_turn0_pass','weak_final_pass','copied_t0_t1']) assert.equal(typeof r[k],'boolean');
    assert.equal(r.turns.length,r.turns_used); assert.ok(r.turns_used>=1&&r.turns_used<=3);
    assert.equal(r.strong_final.pass,r.strong_final_pass);
  }
  const failed=rs.filter(r=>!r.weak_turn0_pass);
  table[arm]={n:rs.length,unique:ids.size,first:sum(rs,r=>r.strong_turn0_pass),final:sum(rs,r=>r.strong_final_pass),mbpp:sum(rs,r=>r.task_id.startsWith('Mbpp/')&&r.strong_final_pass),he:sum(rs,r=>r.task_id.startsWith('HumanEval/')&&r.strong_final_pass),weak_initial_errors:failed.length,weak_repaired:sum(failed,r=>r.weak_final_pass),copied:sum(failed,r=>r.copied_t0_t1)};
  assert.deepEqual(table[arm],summary.table[arm],arm+' table');
}
const baselineIds=rows[arms[0]].map(r=>r.task_id).sort();
for (const arm of arms) assert.deepEqual(rows[arm].map(r=>r.task_id).sort(),baselineIds,arm+' same evaluation IDs');
function exactMcNemar(gained,lost) {
  const n=gained+lost; if(!n)return 1;
  let term=2**(-n),tail=term;
  for(let k=1;k<=Math.min(gained,lost);k++){term*= (n-k+1)/k;tail+=term;}
  return Math.min(1,2*tail);
}
const comparisons={'dev_grpo_1.5b_vs_base':['dev_grpo_1.5b','base_1.5b_diag'],'draft_only_grpo_1.5b_vs_base':['draft_only_grpo_1.5b','base_1.5b_diag'],'repair_only_grpo_1.5b_vs_base':['repair_only_grpo_1.5b','base_1.5b_diag'],mixed_vs_draft:['dev_grpo_1.5b','draft_only_grpo_1.5b'],mixed_vs_repair:['dev_grpo_1.5b','repair_only_grpo_1.5b']};
const pairs={};
for (const [key,[a,b]] of Object.entries(comparisons)) {
  const bs=new Map(rows[b].map(r=>[r.task_id,r.strong_final_pass]));let gained=0,lost=0;
  for(const r of rows[a]){if(r.strong_final_pass&&!bs.get(r.task_id))gained++;if(!r.strong_final_pass&&bs.get(r.task_id))lost++;}
  const actual={n:180,gained,lost,delta:(gained-lost)/180,p:exactMcNemar(gained,lost)};
  for (const k of ['n','gained','lost','delta']) assert.equal(actual[k],summary.pairs[key][k],key+' '+k);
  assert.ok(Math.abs(actual.p-summary.pairs[key].p)<1e-13,key+' exact p'); pairs[key]=actual;
}
const pool=parse('results/step3_kl_grpo_1.5b/grpo_prompt_pool.json');
assert.equal(pool.length,226); assert.equal(new Set(pool.map(r=>r.task_id)).size,133);
assert.equal(pool.filter(r=>r.kind==='draft').length,132); assert.equal(pool.filter(r=>r.kind==='repair').length,94);
for(const row of pool)assert.ok(!baselineIds.includes(row.task_id),'GRPO train/eval overlap');
const splits=metadata.data_cache_metadata;
const mbpp=baselineIds.filter(x=>x.startsWith('Mbpp/')).sort();
const he=baselineIds.filter(x=>x.startsWith('HumanEval/')).sort();
assert.deepEqual([...splits['mbpp_plus_splits.json'].splits.eval].sort(),mbpp);
assert.deepEqual([...splits['humaneval_plus_prepared.json'].splits.stage2].sort(),he);
for(const [arm,folder] of Object.entries({mixed:'step3_kl_grpo_1.5b',draft_only:'step4_draft_only_1.5b',repair_only:'step4_repair_only_1.5b'})) {
  const stats=parse('results/'+folder+'/lora_dev_grpo/train_stats.json');
  assert.deepEqual(stats,summary.training[arm]);
  assert.equal(stats.total_steps,226);assert.equal(stats.total_updates+stats.skipped_zero_var,226);
  assert.equal(parse('results/'+folder+'/grpo_steps.jsonl').length,226);
}
assert.equal(review.prior_cpu.unique_outputs,1450);assert.deepEqual(review.prior_cpu.changed,[]);
assert.equal(review.repair_only_delta_cpu.unique_outputs,259);assert.deepEqual(review.repair_only_delta_cpu.changes,[]);
assert.equal(review.prior_eval_files_unchanged,true);
assert.equal(metadata.checkpoints.length,5);for(const c of metadata.checkpoints){assert.equal(c.stable_read,true);assert.match(c.sha256,/^[a-f0-9]{64}$/);}
console.log(JSON.stringify({status:'PASS_STORED_EVIDENCE_RECOUNT',source_files:Object.keys(manifest.source_files).length,result_files:manifest.result_file_count,table,pairs,grpo_prompt_pool:{rows:226,unique_tasks:133,eval_overlap:0},scope:'Hashes and recorded labels verified; no model execution or new grading. Does not prove independent scoring, exact training reproduction or RSI.'},null,2));
