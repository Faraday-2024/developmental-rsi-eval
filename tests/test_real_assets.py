from pathlib import Path
import json
import pytest
from dev_eval.common import read_json,digest
from dev_eval.data import load_plan
from dev_eval.prompts import validate_public
from dev_eval.backend import DECODING

def test_shared_decode_overrides_pretrained_differences():
    assert DECODING["do_sample"] is False
    assert DECODING["repetition_penalty"]==1.
    assert DECODING["num_beams"]==1 and DECODING["no_repeat_ngram_size"]==0
    assert DECODING["temperature"] is None and DECODING["top_p"] is None

@pytest.mark.skipif(not Path("manifests/exp001-v1/manifest.json").exists(),reason="Downloaded project manifest not available")
def test_real_manifest_is_disjoint_and_label_free():
    c=read_json("configs/exp001.json")
    items,meta=load_plan("manifests/exp001-v1",c)
    assert len(items)==840 and meta["counts"]==dict(smoke=40,dev=200,test=600)
    assert len({x["key"] for x in items})==840
    assert len({x["question_hash"] for x in items})==840
    for x in items:validate_public(x)
    for x in items:
        if x["role"]=="test":assert x["split"]=="test"
        if x["role"]=="dev":assert x["dataset"]=="gsm8k" and x["split"]=="train"
    assert digest(read_json("manifests/exp001-v1/private/gold.json"))==meta["gold_sha256"]
