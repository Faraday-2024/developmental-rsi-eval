import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_tools.selection import draft
def case(text,dataset="gsm8k"):
    return dict(case_id="TEST_DOUBLE",dataset=dataset,choices=["one","two","three","four"] if dataset=="arc" else [],question="TEST_DOUBLE",answer_raw=text)
@pytest.mark.parametrize("text,value",[
 ("So, the answer is 8 chocolate bars. #### 8","8"),("#### #### 20","2E+1"),
 ("#### 12%","12"),("The answer is -7.","-7"),(r"\boxed{\frac{1}{2}}","0.5"),
 ("Joseph will save 3 hours if he takes route B.","3")])
def test_supported_formats(text,value):assert draft(case(text))["selection"]==value
@pytest.mark.parametrize("text",["#### 7\nThe final answer is 8.","The answer is not 7.",
 "I cannot determine the answer. #### 7","4. Calculate the total area:","#### 7 or 8"])
def test_unsafe_abstains(text):assert draft(case(text))["selection"] is None
@pytest.mark.parametrize("text",["The final answer is B.","#### Option: B. two","Analysis.\nB. two"])
def test_options(text):assert draft(case(text,"arc"))["selection"]=="B"
def test_conflict():assert draft(case("#### A\n#### B","arc"))["selection"] is None
def test_negated_terminal():assert draft(case("This is not the answer:\n7"))["selection"] is None
def test_marked_incorrect_option():assert draft(case("#### A. This is incorrect.","arc"))["selection"] is None
def test_provenance():
    r=draft(case("#### 8"));assert r["independence"]=="NOT_INDEPENDENT" and "correctness" not in r
