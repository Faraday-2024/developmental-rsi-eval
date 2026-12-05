"""Pinned, manually scope-reviewed pure-function subset, prepared before inference."""
import argparse,gzip,hashlib,json,random,urllib.request
from pathlib import Path
from .core import sha,write_json,require_disjoint
from .sandbox import execute

URL="https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus-Mini.jsonl.gz"
ASSET_SHA256="91486741f1627101021fbe50523df08eebb5b0bf5e804b633dcd5ca3c14dbd2f"
IDS=[2,4,10,12,14,16,17,18,19,23]

def prepare(root):
    root=Path(root);cache=root/"cache"/"rsi-mechanism"
    cache.mkdir(parents=True,exist_ok=True)
    archive=cache/"HumanEvalPlus-Mini-v0.1.10.jsonl.gz"
    if not archive.exists():
        request=urllib.request.Request(URL,headers={"User-Agent":"Faraday-2024-research"})
        with urllib.request.urlopen(request,timeout=90) as response: data=response.read(20000001)
        if len(data)>20000000: raise ValueError("asset exceeds size bound")
        archive.write_bytes(data)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=ASSET_SHA256:
        raise ValueError("pinned benchmark asset hash mismatch")
    rows={x["task_id"]:x for x in map(json.loads,gzip.decompress(archive.read_bytes()).decode().splitlines())}
    selected=["HumanEval/"+str(i) for i in IDS];records={}
    for ident in selected:
        x=rows[ident]
        entry=x.get("entry_point") or x["prompt"].split("def ")[1].split("(")[0].strip()
        source=x["prompt"]+x["canonical_solution"]
        base=x["base_input"];plus=x["plus_input"]
        inputs=[];seen=set()
        for args in base+plus:
            key=sha(args)
            if key not in seen: seen.add(key);inputs.append(args)
        result=execute(source,entry,inputs)
        if result["status"]!="OK":
            raise RuntimeError("Unsupported canonical reference; never silently replace task: "+ident+" "+str(result))
        tests=[{"args":a,"expected":v} for a,v in zip(inputs,result["values"])]
        if not base or not plus or len(tests)<4: raise ValueError("insufficient tests "+ident)
        ref_by_hash={sha(t["args"]):t for t in tests}
        weak=[ref_by_hash[sha(a)] for a in base]
        records[ident]={"task_id":ident,"prompt":x["prompt"],"entry_point":entry,
            "atol":max(float(x["atol"]),1e-9),"weak":weak,"strong":tests,
            "reference_sha256":hashlib.sha256(source.encode()).hexdigest()}
    order=selected[:];random.Random(20261205).shuffle(order)
    splits={"evolve":order[:2],"support":order[2:4],"reference":order[4:6],"final":order[6:]}
    require_disjoint(splits)
    private={"tasks":records,"splits":splits}
    write_json(cache/"private_tasks-v1b.json",private)
    manifest={"study_id":"RSI-MECH-FEAS-v1","revision":"v1b","dataset_url":URL,"version":"v0.1.10-Mini",
        "compressed_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
        "private_sha256":sha(private),"seed":20261205,"splits":splits,
        "tasks":{k:{"prompt_sha256":hashlib.sha256(v["prompt"].encode()).hexdigest(),
            "reference_sha256":v["reference_sha256"],"weak_cases":len(v["weak"]),"strong_cases":len(v["strong"])} for k,v in records.items()},
        "scope":"10 predeclared unique-output pure-function tasks; restricted Python, not full HumanEval+; no model-based sample selection"}
    write_json(root/"manifests"/"rsi-mechanism-v1b.json",manifest)
    print(json.dumps(manifest,indent=2))
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",default=".")
    prepare(p.parse_args().root)
