"""CPU artifact extraction controls; original grades and source files stay frozen."""
import ast
import pytest
from rsi_repair.adapter import extract
from rsi_development_v2b.executor import Unsupported


def test_function_ast_and_helpers_preserved_while_print_demos_are_removed():
    code='def helper(x):\n return x+1\n\ndef f(x):\n return helper(x)\n\nprint(f(2))\nassert f(-1)==0'
    result=extract(code,"f")
    assert result["changed"] and result["function_ast_unchanged"]
    assert len(result["removed_nodes"])==2
    assert 'print' not in result["source"]
    assert [ast.dump(n) for n in ast.parse(result["source"]).body]==[ast.dump(n) for n in ast.parse(code).body[:2]]


@pytest.mark.parametrize("source",[
    'scale=2\ndef f(x): return scale*x',
    'import os\ndef f(x): return x',
    'def f(x): return open("/tmp/private")\nprint(f(1))',
    'def f(x): return x\nprint(open("/tmp/private"))',
    'def f(x): return x\nprint(f(x))',
    'def f(x): return x\ndef f(x): return 2*x',
    'def f(x): return x.__class__\nprint(f(1))',
    'def f(x): return x\nprint(f(1),file=target)',
])
def test_unknown_module_state_and_unsafe_code_remain_rejected(source):
    with pytest.raises((Unsupported,SyntaxError)):extract(source,"f")


def test_algorithm_and_exception_branch_are_not_repaired_by_adapter():
    code='def f(n):\n if n<1: raise ValueError("positive only")\n return n\nprint(f(2))'
    result=extract(code,"f")
    assert 'if n<1: raise ValueError("positive only")' in result["source"]


def test_already_compatible_function_is_unchanged():
    code='def f(x):\n return x'
    result=extract(code,"f")
    assert not result["changed"] and result["source"]==code
