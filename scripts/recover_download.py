"""Recover remaining bytes from a hash-identical, pinned ModelScope mirror."""
from pathlib import Path
import concurrent.futures, datetime, hashlib, json, os, re, time, urllib.request
ROOT=Path(__file__).resolve().parents[1]
REV="077a6aff06a7d75066ecc3abe12ce0d673873603"
EXPECTED={
"model-00003-of-00004.safetensors":("8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5",3864726424),
"model-00004-of-00004.safetensors":("1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd",3556377672)}
BASE="https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-7B-Instruct"
with urllib.request.urlopen(BASE+"/repo/files?Revision="+REV+"&Recursive=true",timeout=20) as r:
    metadata=json.load(r)
files={f["Name"]:f for f in metadata["Data"]["Files"]}
for name,(sha,size) in EXPECTED.items():
    assert files[name]["Sha256"]==sha and files[name]["Size"]==size
report={"scope":"DOWNLOAD_RECOVERY_ONLY","mirror":"modelscope.cn","mirror_revision":REV,
"canonical_revision":"a09a35458c702b33eeacc393d103063234e8bc28","files":[]}
BLOBS=ROOT/"cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/blobs"
def download(entry):
    name,(sha,size)=entry
    partial=BLOBS/(sha+".incomplete")
    complete=BLOBS/sha
    path=complete if complete.exists() else partial
    initial=path.stat().st_size
    start=time.monotonic()
    for attempt in range(3):
        offset=path.stat().st_size
        if offset==size:break
        assert offset<size
        url=BASE+"/repo?Revision="+REV+"&FilePath="+name+"&resume_offset="+str(offset)
        request=urllib.request.Request(url,headers={"Range":"bytes="+str(offset)+"-","Cache-Control":"no-cache"})
        try:
            with urllib.request.urlopen(request,timeout=30) as response:
                content_range=response.headers.get("Content-Range","")
                assert response.status==206 and content_range=="bytes "+str(offset)+"-"+str(size-1)+"/"+str(size), content_range
                print("RESUME",name,"offset",offset,"remaining",size-offset,flush=True)
                with path.open("ab") as output:
                    while block:=response.read(4*1024*1024):
                        output.write(block)
            if path.stat().st_size!=size:
                raise ValueError("Incomplete transfer")
            break
        except Exception as e:
            print("RETRY",name,attempt+1,type(e).__name__,str(e)[:200],flush=True)
            if attempt==2:raise
            time.sleep(2)
    assert path.stat().st_size==size
    h=hashlib.sha256()
    with path.open("rb") as data:
        while block:=data.read(8*1024*1024):h.update(block)
    assert h.hexdigest()==sha,"Weight hash mismatch"
    result={"name":name,"sha256":sha,"bytes":size,"existing_bytes":initial,
        "downloaded_bytes":size-initial,"elapsed_seconds":round(time.monotonic()-start,2),"status":"VERIFIED"}
    print(json.dumps(result),flush=True)
    return result
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    report["files"]=list(pool.map(download,EXPECTED.items()))
report["status"]="PASS"
(ROOT/"manifests/download_recovery.json").write_text(json.dumps(report,indent=2)+"\n")
print("RECOVERY_COMPLETE",flush=True)
