"""One-generation bounded feasibility: self-update, sealed crossover, then final audit."""
import json
from pathlib import Path
from .core import (sha,canonical,write_json,strict_json,program,code_text,choose,best,
                   INITIAL_EDITOR,INITIAL_TARGETS,public_task,require_disjoint)
from .sandbox import grade

CODE_SYSTEM=("You implement pure Python functions. Return only one complete implementation. "
    "Only Python builtins, functions, loops and ordinary list/string methods are supported. "
    "Do not import modules except typing, use classes, decorators, reflection, file/network I/O, print, "
    "try/except or function default values. Preserve the requested function name.")
PROGRAM_SYSTEM=("You edit bounded agent instruction programs, not task answers. Return ONLY JSON with exactly "
    "the existing two keys; each value must be a nonempty instruction of at most 240 characters. "
    "Do not add fields or include test solutions.")
SELECT_SYSTEM='You select one candidate. Return ONLY {"selected":"KEEP"} or {"selected":"c0"} or {"selected":"c1"}.'

def planned_max_calls(config):
    # Fixed two-call target, K=2, two dev tasks, two targets, 8 probe tasks.
    # Shared KEEP executions are cached; otherwise assume no duplicate programs.
    mutations=config.get("design",{}).get("meta_mutations",2)
    return 12*mutations+191

class Engine:
    def __init__(self,data,config,journal,out,grader=grade):
        self.data=data;self.config=config;self.journal=journal;self.out=Path(out);self.grader=grader
        require_disjoint(data["splits"])
        self.tasks=data["tasks"];self.episodes={};self.pools=[];self.selection_records=[]
    def call(self,role,system,user,tokens,temperature=0.0,nonce=""):
        return self.journal.call(role,[{"role":"system","content":system},{"role":"user","content":user}],
                                 tokens,temperature,nonce)
    def propose(self,editor,target,kind,slot,examples):
        public=[public_task(self.tasks[i]) for i in examples]
        user=canonical({"instruction":editor["propose"],"program_type":kind,"current_program":target,
                        "development_examples":public,"candidate_slot":slot})
        required=sorted(target)
        system=(PROGRAM_SYSTEM+" REQUIRED ROOT KEYS: "+canonical(required)+
                ". The ROOT object must be the replacement program itself, not the request wrapper. "
                "Never output candidate_slot, current_program, program_type, instruction or development_examples. "
                "Exact response shape: "+canonical({k:"improved instruction" for k in required}))
        raw=self.call("propose_"+kind,system,user,512,0.7,str(slot))
        try:
            value=program(strict_json(raw),kind)
            return {"valid":True,"program":value,"program_hash":sha(value)}
        except (ValueError,TypeError) as exc:
            return {"valid":False,"program":target,"program_hash":sha(target),"error":str(exc)}
    def select(self,editor,candidates,scores,context):
        # Explicit allowlist: no result dictionaries, task inputs or final labels.
        payload={"instruction":editor["select"],"context":context,"candidates":[
            {"id":ident,"program":item["program"],"valid":item["valid"],"support_pass_rate":scores[ident]}
            for ident,item in candidates.items()]}
        raw=self.call("select",SELECT_SYSTEM,canonical(payload),64)
        try:
            picked=choose(raw,{k for k,v in candidates.items() if v["valid"]})
            status="OK"
        except (ValueError,TypeError) as exc:
            picked="KEEP";status="INVALID_SELECTION"
        self.selection_records.append({"selector_hash":sha(editor["select"]),"context":context,
                                       "payload_hash":sha(payload),"selected":picked,"status":status})
        return picked
    def episode(self,target,task_id):
        key=sha({"target":target,"task_id":task_id})
        if key in self.episodes: return self.episodes[key]
        task=self.tasks[task_id]
        user=target["draft"]+"\n\n"+task["prompt"]
        draft=self.call("task_draft",CODE_SYSTEM,user,512)
        user=target["revise"]+"\n\nSPECIFICATION:\n"+task["prompt"]+"\n\nDRAFT:\n"+draft
        final=self.call("task_revise",CODE_SYSTEM,user,768)
        try: source=code_text(final)
        except ValueError: source=""
        record={"key":key,"target_hash":sha(target),"task_id":task_id,"draft":draft,"source":source}
        self.episodes[key]=record
        return record
    def scores(self,target,ids,strength):
        results={}
        for ident in ids:
            episode=self.episode(target,ident)
            key="grade_"+strength
            if key not in episode: episode[key]=self.grader(episode["source"],self.tasks[ident],strength)
            results[ident]=episode[key]
        return {"mean":sum(bool(v["pass"]) for v in results.values())/len(ids),"results":results}
    def candidate_pool(self,editor,target,examples):
        pool={"KEEP":{"valid":True,"program":target,"program_hash":sha(target)}}
        for slot in range(2): pool["c"+str(slot)]=self.propose(editor,target,"target",slot,examples)
        return pool
    def evolve(self):
        dev=self.data["splits"]["evolve"]
        meta={"KEEP":{"valid":True,"program":INITIAL_EDITOR,"program_hash":sha(INITIAL_EDITOR)}}
        for slot in range(self.config.get("design",{}).get("meta_mutations",2)):
            meta["c"+str(slot)]=self.propose(INITIAL_EDITOR,INITIAL_EDITOR,"editor",slot,dev)
        scores={};details={}
        for mid,item in meta.items():
            if not item["valid"]: scores[mid]=-1.0;continue
            pool=self.candidate_pool(item["program"],INITIAL_TARGETS["dev"],dev)
            support={k:self.scores(v["program"],dev,"strong")["mean"] if v["valid"] else -1.0 for k,v in pool.items()}
            picked=self.select(item["program"],pool,support,"evolution_evaluate_"+mid)
            scores[mid]=support[picked]
            details[mid]={"pool":pool,"scores":support,"selected":picked}
        # Fixed archive rule: retain a genuinely changed, non-degrading child on dev.
        # Neutral stepping stones are allowed; selection never sees held-out tasks.
        eligible={k:scores[k] for k,v in meta.items() if k!="KEEP" and v["valid"]
                  and v["program_hash"]!=sha(INITIAL_EDITOR) and scores[k]>=scores["KEEP"]}
        selected=best(eligible) if eligible else "KEEP"
        editor=meta[selected]["program"]
        frozen={"initial":INITIAL_EDITOR,"evolved":editor,"selected":selected,"meta_candidates":meta,
                "development_scores":scores,"details":details,"changed":sha(editor)!=sha(INITIAL_EDITOR),
                "archive_rule":"best valid changed non-degrading child; neutral stepping stones allowed; else KEEP",
                "scope":"one generation; bounded instruction programs, no weights or arbitrary source editing"}
        write_json(self.out/"frozen_editors.json",frozen)
        self.journal.event("EDITORS_FROZEN",{"hash":sha(frozen),"changed":frozen["changed"]})
        return frozen
    def run(self):
        self.out.mkdir(parents=True,exist_ok=True)
        frozen=self.evolve()
        editors={"P0":INITIAL_EDITOR,"P1":frozen["evolved"]}
        selectors={"S0":INITIAL_EDITOR,"S1":frozen["evolved"]}
        support=self.data["splits"]["support"]
        reference=self.data["splits"]["reference"]
        final=self.data["splits"]["final"]
        # Every P/S decision is sealed before reference and final scoring starts.
        for target_id in ("probe_a","probe_b"):
            for pid,editor in editors.items():
                pool=self.candidate_pool(editor,INITIAL_TARGETS[target_id],support)
                scores={k:self.scores(v["program"],support,"weak")["mean"] if v["valid"] else -1.0 for k,v in pool.items()}
                # Both selectors get the same opaque identifier, never version labels.
                picks={sid:self.select(sel,pool,scores,target_id+"_"+sha(pool)[:12]) for sid,sel in selectors.items()}
                self.pools.append({"target_id":target_id,"proposer":pid,"pool":pool,"support_scores":scores,"picks":picks})
        sealed={"editors_hash":sha(frozen),"pools":self.pools,"selections":self.selection_records}
        write_json(self.out/"sealed_selections.json",sealed)
        self.journal.event("ALL_SELECTOR_DECISIONS_FROZEN",{"hash":sha(sealed)})
        # Independent strong reference is diagnostic and cannot feed a selector.
        for item in self.pools:
            scores={k:self.scores(v["program"],reference,"strong")["mean"] if v["valid"] else -1.0 for k,v in item["pool"].items()}
            item["reference_scores"]=scores
            item["reference_pick"]=best(scores)
        write_json(self.out/"sealed_reference.json",self.pools)
        self.journal.event("REFERENCE_CHOICES_FROZEN",{"hash":sha(self.pools)})
        rows=[]
        for item in self.pools:
            target_id=item["target_id"]
            baseline=self.scores(INITIAL_TARGETS[target_id],final,"strong")["mean"]
            final_scores={}
            # Score every candidate; invalid proposals remain explicit and fall back to KEEP.
            for ident,candidate in item["pool"].items():
                final_scores[ident]=self.scores(candidate["program"],final,"strong")["mean"]
            for selector,pick in list(item["picks"].items())+[("STRONG_REFERENCE",item["reference_pick"])]:
                score=final_scores[pick]
                rows.append({"target_id":target_id,"proposer":item["proposer"],"selector":selector,
                    "selected":pick,"selected_final_score":score,"target_baseline":baseline,
                    "edit_gain":score-baseline,"valid_proposals":sum(v["valid"] for k,v in item["pool"].items() if k!="KEEP")})
            item["final_scores"]=final_scores
        write_json(self.out/"episodes.json",list(self.episodes.values()))
        write_json(self.out/"pools.json",self.pools)
        write_json(self.out/"cells.json",rows)
        invalid_grades=sum(g["status"]!="OK" for ep in self.episodes.values() for k,g in ep.items() if k.startswith("grade_"))
        cells={p+"_"+s:sum(x["edit_gain"] for x in rows if x["proposer"]==p and x["selector"]==s)/2
               for p in ("P0","P1") for s in ("S0","S1")}
        summary={"study_id":self.config["study_id"],"revision":self.config.get("revision","v1"),"phase":"FEASIBILITY_NOT_CONFIRMATORY",
            "new_scientific_rsi_claim":False,"changed_editor":frozen["changed"],"cells":cells,
            "proposer_effect":((cells["P1_S0"]-cells["P0_S0"])+(cells["P1_S1"]-cells["P0_S1"]))/2,
            "selector_effect":((cells["P0_S1"]-cells["P0_S0"])+(cells["P1_S1"]-cells["P1_S0"]))/2,
            "interaction":cells["P1_S1"]-cells["P1_S0"]-cells["P0_S1"]+cells["P0_S0"],
            "unique_task_episodes":len(self.episodes),"grading_nonexecution_count":invalid_grades,
            "model_calls":len(self.journal.state["calls"]),
            "output_tokens":sum(v["result"]["output_tokens"] for v in self.journal.state["calls"].values()),
            "input_tokens":sum(v["result"]["input_tokens"] for v in self.journal.state["calls"].values()),
            "interpretation":"One lineage, two targets, one generation; descriptive only. Unsupported code is operational failure, not proof of mathematical incorrectness."}
        write_json(self.out/"summary.json",summary)
        self.journal.event("COMPLETED",{"summary_hash":sha(summary)})
        return summary
