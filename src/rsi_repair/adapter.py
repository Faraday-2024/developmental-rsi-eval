"""Conservative function artifact extraction; no function-body rewriting or execution."""
import ast
import hashlib
from rsi_development_v2b.executor import validate, Unsupported

DEMO_NODES = (ast.Expr, ast.Assert, ast.Call, ast.Name, ast.Load, ast.Constant,
              ast.List, ast.Tuple, ast.Dict, ast.Set, ast.UnaryOp, ast.USub,
              ast.UAdd, ast.Compare, ast.Eq, ast.NotEq)


def extract(source, entry):
    if len(source)>24000: raise Unsupported("source too large")
    tree=ast.parse(source)
    names=[n.name for n in tree.body if isinstance(n,ast.FunctionDef)]
    if len(names)!=len(set(names)):raise Unsupported("duplicate module function definitions")
    keep=[];removed=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) or (isinstance(node,ast.ImportFrom) and node.module=="typing"):
            keep.append(node);continue
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):
            keep.append(node);continue
        if not isinstance(node,(ast.Expr,ast.Assert)):raise Unsupported("unsupported module statement")
        if isinstance(node,ast.Expr) and not (isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=="print"):
            raise Unsupported("only explicit print demos or assertions can be removed")
        for child in ast.walk(node):
            if not isinstance(child,DEMO_NODES):raise Unsupported("unsupported demonstration syntax")
            if isinstance(child,ast.Call) and (not isinstance(child.func,ast.Name) or child.func.id not in set(names)|{"print"}):
                raise Unsupported("unsafe or unknown demonstration call")
            if isinstance(child,ast.Name) and child.id not in set(names)|{"print"}:
                raise Unsupported("demonstration depends on module state")
        segment=ast.get_source_segment(source,node)
        removed.append({"node_type":type(node).__name__,"line":node.lineno,
                        "sha256":hashlib.sha256(segment.encode()).hexdigest()})
    # Keep exact original source spans; never unparse or alter a function body.
    transformed="\n\n".join(ast.get_source_segment(source,n) for n in keep)
    before=[ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef)]
    after=[ast.dump(n,include_attributes=False) for n in ast.parse(transformed).body if isinstance(n,ast.FunctionDef)]
    if before!=after:raise Unsupported("function AST changed")
    validate(transformed,entry)
    return {"source":transformed,"removed_nodes":removed,"function_ast_unchanged":True,
            "changed":bool(removed),"scope":"function artifact contract, not full-module semantic equivalence"}
