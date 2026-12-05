"""Restricted pure-function execution, not a general Python sandbox.

No reflection, I/O, classes or decorators. Guarded ValueError/TypeError raises supported.
Resource-capped child sees code/literal inputs, never expected answers.
"""
import ast, builtins, copy, json, math, os, subprocess, sys
from pathlib import Path

SAFE_NAMES = {
    "abs","all","any","bool","dict","divmod","enumerate","filter","float","int",
    "isinstance","len","list","map","max","min","pow","range","reversed","round",
    "ValueError","TypeError","set","sorted","str","sum","tuple","zip","ord","chr"
}
SAFE_ATTRS = {
    "append","extend","pop","insert","remove","count","index","sort","reverse",
    "copy","clear","add","discard","union","intersection","difference",
    "split","rsplit","strip","lstrip","rstrip","join","replace","lower","upper",
    "startswith","endswith","find","rfind","isdigit","isalpha","isalnum","isspace",
    "keys","values","items","get"
}
FORBIDDEN = (ast.ClassDef,ast.AsyncFunctionDef,ast.Await,ast.Yield,ast.YieldFrom,
             ast.Global,ast.Nonlocal,ast.With,ast.AsyncWith,ast.Try,
             ast.Delete,ast.Match)

class Unsupported(ValueError): pass

def validate(source, entry):
    if len(source)>24000: raise Unsupported("code too large")
    tree=ast.parse(source)
    if len(list(ast.walk(tree)))>4000: raise Unsupported("AST too large")
    cleaned=[]
    for node in tree.body:
        if isinstance(node,ast.ImportFrom) and node.module=="typing": continue
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str): continue
        if not isinstance(node,ast.FunctionDef): raise Unsupported("only function definitions at module level")
        cleaned.append(node)
    tree.body=cleaned
    definitions={n.name for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
    if entry not in definitions: raise Unsupported("entry point missing")
    for node in ast.walk(tree):
        if isinstance(node,ast.Raise):
            if node.cause is not None or not isinstance(node.exc,ast.Call) or not isinstance(node.exc.func,ast.Name) or node.exc.func.id not in {"ValueError","TypeError"}:
                raise Unsupported("only explicit ValueError/TypeError raises supported")
        if isinstance(node,FORBIDDEN+(ast.Import,ast.ImportFrom)): raise Unsupported("forbidden syntax: "+type(node).__name__)
        if isinstance(node,ast.Name) and "__" in node.id: raise Unsupported("dunder name")
        if isinstance(node,ast.FunctionDef):
            if "__" in node.name or node.decorator_list: raise Unsupported("decorator/dunder function")
            node.returns=None
            for arg in node.args.posonlyargs+node.args.args+node.args.kwonlyargs: arg.annotation=None
            if node.args.vararg: node.args.vararg.annotation=None
            if node.args.kwarg: node.args.kwarg.annotation=None
            if node.args.defaults or any(x is not None for x in node.args.kw_defaults):
                raise Unsupported("function defaults unsupported")
        if isinstance(node,ast.Attribute) and node.attr not in SAFE_ATTRS: raise Unsupported("attribute not allowed: "+node.attr)
        if isinstance(node,ast.Call):
            if isinstance(node.func,ast.Name):
                if node.func.id not in SAFE_NAMES|definitions: raise Unsupported("call not allowed: "+node.func.id)
            elif not (isinstance(node.func,ast.Attribute) and node.func.attr in SAFE_ATTRS): raise Unsupported("dynamic call target")
    ast.fix_missing_locations(tree)
    return tree

def run_local(source,entry,inputs):
    tree=validate(source,entry)
    env={"__builtins__":{n:getattr(builtins,n) for n in SAFE_NAMES}}
    exec(compile(tree,"<restricted-function>","exec"),env)
    out=[]
    for args in inputs:
        try:
            value=env[entry](*copy.deepcopy(args))
        except (ValueError,TypeError,IndexError,KeyError,NameError,AttributeError,ZeroDivisionError,OverflowError,RecursionError) as exc:
            out.append({"ok":False,"error_type":type(exc).__name__})
            continue
        encoded=json.dumps(value,allow_nan=False)
        if len(encoded)>100000: raise Unsupported("return value too large")
        out.append({"ok":True,"value":json.loads(encoded)})
    return out

def execute(source,entry,inputs,timeout=4):
    if os.name!="posix": raise RuntimeError("real code execution requires Linux resource limits")
    payload=json.dumps({"source":source,"entry":entry,"inputs":inputs},allow_nan=False)
    if len(payload)>2000000: return {"status":"REJECTED","error":"payload too large"}
    try: validate(source,entry)
    except (SyntaxError,Unsupported) as exc: return {"status":"REJECTED","error":str(exc)[:300]}
    try:
        result=subprocess.run([sys.executable,"-I","-S",str(Path(__file__).resolve()),"--child"],
            input=payload,text=True,capture_output=True,timeout=timeout,
            env={"PATH":"/usr/bin:/bin","PYTHONHASHSEED":"0"},cwd="/",start_new_session=True)
        if result.returncode: return {"status":"ERROR","error":"restricted child exit "+str(result.returncode)}
        if len(result.stdout)>2000000: return {"status":"ERROR","error":"child output too large"}
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired: return {"status":"TIMEOUT","error":"restricted execution timeout"}
    except (ValueError,OSError) as exc: return {"status":"ERROR","error":str(exc)[:300]}

def equal(actual,expected,atol):
    if type(expected) is bool: return type(actual) is bool and actual==expected
    if isinstance(expected,(int,float)) and not isinstance(expected,bool):
        return isinstance(actual,(int,float)) and not isinstance(actual,bool) and math.isfinite(actual) and math.isclose(actual,expected,rel_tol=1e-9,abs_tol=atol)
    if isinstance(expected,list):
        return isinstance(actual,list) and len(actual)==len(expected) and all(equal(a,b,atol) for a,b in zip(actual,expected))
    if isinstance(expected,dict):
        return isinstance(actual,dict) and actual.keys()==expected.keys() and all(equal(actual[k],v,atol) for k,v in expected.items())
    return type(actual) is type(expected) and actual==expected

def grade(source,task,strength):
    tests=task["weak"] if strength=="weak" else task["strong"]
    result=execute(source,task["entry_point"],[x["args"] for x in tests])
    if result["status"]!="OK": return {"pass":False,"status":result["status"],"error":result.get("error")}
    values=result["values"]
    if len(values)!=len(tests): return {"pass":False,"status":"BAD_OUTPUT"}
    n=sum(v["ok"] and equal(v["value"],t["expected"],task["atol"]) for v,t in zip(values,tests))
    failures=[v["error_type"] for v in values if not v["ok"]]
    return {"pass":n==len(tests),"status":"WRONG_RUNTIME" if failures else "OK",
            "passed_tests":n,"total_tests":len(tests),"runtime_error_cases":len(failures),
            "error_type":failures[0] if failures else None}

if __name__=="__main__":
    import resource
    resource.setrlimit(resource.RLIMIT_CPU,(2,2))
    resource.setrlimit(resource.RLIMIT_AS,(512*1024*1024,512*1024*1024))
    resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
    resource.setrlimit(resource.RLIMIT_NOFILE,(16,16))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    try:
        data=json.loads(sys.stdin.read(2000001))
        values=run_local(data["source"],data["entry"],data["inputs"])
        sys.stdout.write(json.dumps({"status":"OK","values":values},allow_nan=False))
    except BaseException as exc:
        sys.stdout.write(json.dumps({"status":"ERROR","error":type(exc).__name__}))
