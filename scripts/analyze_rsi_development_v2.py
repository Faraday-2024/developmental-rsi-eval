"""Offline reconstruction of development diagnostics; no inference or gold relabeling."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def analyze(root, revision="development-v2"):
    root=Path(root);read=lambda n:json.loads((root/n).read_text(encoding="utf-8"))
    assert revision in ("development-v2","development-v2b")
    path=f"results/RSI-MECH-FEAS-v1/{revision}/"
    manifest=read(f"manifests/rsi-{revision}.json")
    binding=read(f"manifests/rsi-{revision}-binding.json")
    journal=read(path+"journal.json"); summary=read(path+"summary.json")
    assert digest(binding["binding"])==binding["sha256"]==journal["binding"]
    with zipfile.ZipFile(root/"runtime-source.zip") as z:
        assert set(z.namelist())==set(binding["binding"]["files"])|{f"manifests/rsi-{revision}-binding.json"}
        for n,h in binding["binding"]["files"].items():assert hashlib.sha256(z.read(n)).hexdigest()==h
    assert not manifest["final_split_exists"] and set(manifest["splits"])=={"evolve"}
    ids=set(manifest["splits"]["evolve"])
    total_calls=total_output=total_input=0
    roles={}
    for key,call in journal["calls"].items():
        assert call["status"]=="OK"
        request=dict(role=call["role"],messages=call["messages"],output_tokens=call["reserved_output_tokens"],temperature=call["temperature"])
        assert any(digest(dict(request,nonce=n))==key for n in [""]+[str(i) for i in range(5)])
        assert call["seed"]==int(key[:8],16)%2147483647
        assert call["result"]["output_tokens"]<=call["reserved_output_tokens"]
        assert call["result"]["input_tokens"]+call["reserved_output_tokens"]<=4096
        role=call["role"];roles[role]=roles.get(role,0)+1
        total_calls+=1;total_output+=call["result"]["output_tokens"];total_input+=call["result"]["input_tokens"]
        if role.startswith("propose_") or role=="select":
            payload=json.loads(call["messages"][-1]["content"])
            feedbacks=[]
            if role=="propose_editor":
                assert set(payload)=={"current_program","objective","development_feedback","mechanism_to_explore","known_failure","requirements"}
                feedbacks=[payload["development_feedback"]]
            elif role=="propose_target":
                assert set(payload)=={"instruction","current_program","development_feedback","development_examples","objective"}
                assert all(set(t)=={"task_id","prompt","entry_point"} and t["task_id"] in ids for t in payload["development_examples"])
                feedbacks=[payload["development_feedback"]]
            else:
                assert set(payload)=={"instruction","candidates","context"}
                for c in payload["candidates"]:
                    assert set(c)<={"id","program","valid","support_pass_rate","mean_test_fraction","development_outcomes"}
                    if "development_outcomes" in c:feedbacks.append({k:c[k] for k in ("support_pass_rate","mean_test_fraction","development_outcomes")})
            for f in feedbacks:
                assert set(f)=={"support_pass_rate","mean_test_fraction","development_outcomes"}
                assert {x["task_id"] for x in f["development_outcomes"]}==ids
                for row in f["development_outcomes"]:
                    assert set(row)=={"task_id","status","passed","passed_tests","total_tests"}|({"error_type"} if revision.endswith("b") else set())
    episodes=read(path+"episodes.json")
    assert all(ep["task_id"] in ids for ep in episodes)
    assert summary["baseline"]==read(path+"baseline_development.json")
    pool_file=root/(path+"candidate_pool.json")
    pool=json.loads(pool_file.read_text(encoding="utf-8")) if pool_file.exists() else {}
    programs={v["program_hash"]:v["program"] for v in pool.values()}
    for ep in episodes:
        if ep["target_hash"] in programs:
            assert digest({"target":programs[ep["target_hash"]],"task_id":ep["task_id"]})==ep["key"]
    base_rows=summary["baseline"]["development_outcomes"]
    for row in base_rows:
        ep=next(ep for ep in episodes if ep["target_hash"]==episodes[0]["target_hash"] and ep["task_id"]==row["task_id"])
        g=ep["grade_strong"]
        assert row["status"]==g["status"] and row["passed_tests"]==g.get("passed_tests",0) and row["total_tests"]==g.get("total_tests",0)
    assert sum(x["passed"] for x in base_rows)/len(base_rows)==summary["baseline"]["support_pass_rate"]
    assert sum(x["passed_tests"]/x["total_tests"] if x["total_tests"] else 0 for x in base_rows)/len(base_rows)==summary["baseline"]["mean_test_fraction"]
    for candidate in pool.values():
        if not candidate["valid"]:continue
        assert digest(candidate["program"])==candidate["program_hash"]
        f=candidate["feedback"]; rows=f["development_outcomes"]
        for row in rows:
            ep=next(ep for ep in episodes if ep["target_hash"]==candidate["program_hash"] and ep["task_id"]==row["task_id"])
            g=ep["grade_strong"]
            assert row["status"]==g["status"] and row["passed"]==bool(g["pass"])
            assert row["passed_tests"]==g.get("passed_tests",0) and row["total_tests"]==g.get("total_tests",0)
        fraction=sum(x["passed_tests"]/x["total_tests"] if x["total_tests"] else 0 for x in rows)/len(rows)
        assert fraction==f["mean_test_fraction"] and sum(x["passed"] for x in rows)/len(rows)==f["support_pass_rate"]
    cumulative_calls=0;cumulative_output=0
    for file in (root/"results/RSI-MECH-FEAS-v1").glob("*/journal.json"):
        prior=json.loads(file.read_text(encoding="utf-8"))
        assert all(c["status"]=="OK" for c in prior["calls"].values())
        cumulative_calls+=len(prior["calls"])
        cumulative_output+=sum(c["result"]["output_tokens"] for c in prior["calls"].values())
    assert total_calls==summary["model_calls"]<=91 and total_output==summary["output_tokens"]<=51328
    assert cumulative_calls<=256 and cumulative_output<=196608
    wall=read("results/_study_budgets/RSI-MECH-FEAS-v1/wall_budget.json")
    session_index=2 if revision=="development-v2" else 3
    assert wall["spent_seconds"]<=7200 and not wall.get("active_lease") and wall["sessions"][session_index]["elapsed_seconds"]<=900
    assert wall["sessions"][session_index]["outcome"]=="COMPLETED"
    selections=read(path+"selector_choices.json")
    selector_payloads={digest(json.loads(c["messages"][-1]["content"])) for c in journal["calls"].values() if c["role"]=="select"}
    for selected in selections:
        assert selected["payload_hash"] in selector_payloads
        assert pool[selected["selected"]]["program_hash"]==selected["selected_program_hash"]
    if pool:
        fractions=[v["feedback"]["mean_test_fraction"] for v in pool.values() if v["valid"]]
        assert fractions==summary["candidate_test_fractions"]
    best_visible=max((v["feedback"]["support_pass_rate"] for v in pool.values() if v["valid"]),default=None)
    regrets=[best_visible-pool[s["selected"]]["feedback"]["support_pass_rate"] for s in selections]
    report=dict(status="PASS_ENGINEERING_RECONSTRUCTION_ONLY",binding=binding["sha256"],
                model_calls=total_calls,input_tokens=total_input,output_tokens=total_output,roles=roles,
                cumulative_calls=cumulative_calls,cumulative_output_tokens=cumulative_output,
                revision_wall_seconds=wall["sessions"][session_index]["elapsed_seconds"],cumulative_wall_seconds=wall["spent_seconds"],
                peak_vram_bytes=max(c["result"]["peak_vram_bytes"] for c in journal["calls"].values()),
                readiness=summary["readiness"],issues=summary["issues"],final_split_exists=False,
                best_visible_development_pass_rate=best_visible,
                selector_regret_on_visible_development_scores=regrets,
                caveat="zero visible regret is not evidence of generalization or optimal hidden-test selection",
                scientific_validation="NOT_ESTABLISHED",private_gold_independently_validated=False)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",default="evidence/RSI-DEVELOPMENT-v2/public");p.add_argument("--revision",default="development-v2");p.add_argument("--output")
    args=p.parse_args();result=analyze(args.root,args.revision)
    if args.output:Path(args.output).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
