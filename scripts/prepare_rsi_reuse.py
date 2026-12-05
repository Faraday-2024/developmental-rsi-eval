"""Pin/reconstruct public source surfaces without executing them or calling a model.

Default is offline. --fetch permits only small pinned public source assets and
byte ranges; an ignored cache holds attributed upstream source, never weights.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import struct
import subprocess
import tempfile
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "evidence/DRSI-SOURCE-REUSE-v1/source_spec.json"
MAX_SOURCE_BYTES = 200_000


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(item, archive, opener=urllib.request.urlopen):
    if item["transport"] == "https":
        request = urllib.request.Request(item["url"], headers={"User-Agent": "Faraday-2024-source-reuse"})
        with opener(request, timeout=25) as response:
            raw = response.read(MAX_SOURCE_BYTES + 1)
        transferred = len(raw)
    elif item["transport"] == "zip_range":
        if item["flags"] & 1 or item["bytes"] > MAX_SOURCE_BYTES or item["compressed_bytes"] > MAX_SOURCE_BYTES:
            raise ValueError("Encrypted/oversized archive member")
        start = item["local_header_offset"]
        length = 30 + len(item["name"].encode()) + 256 + item["compressed_bytes"]
        end = start + length - 1
        request = urllib.request.Request(archive["url"], headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"})
        with opener(request, timeout=25) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{archive['size_bytes']}":
                raise ValueError("Full/mismatched archive response refused before reading")
            packed = response.read(length + 1)
        if len(packed) != length:
            raise ValueError("Range length mismatch")
        transferred = len(packed)
        header = struct.unpack_from("<4s5H3I2H", packed)
        nlen, xlen = header[-2:]
        if header[0] != b"PK\x03\x04" or header[3] != item["method"] or xlen > 256:
            raise ValueError("Local archive header mismatch")
        if packed[30:30+nlen].decode("utf-8") != item["name"]:
            raise ValueError("Local archive member name mismatch")
        body = packed[30+nlen+xlen:30+nlen+xlen+item["compressed_bytes"]]
        if item["method"] == 8:
            dec = zlib.decompressobj(-15)
            raw = dec.decompress(body, MAX_SOURCE_BYTES + 1)
            if not dec.eof or dec.unused_data or len(raw) > MAX_SOURCE_BYTES:
                raise ValueError("Archive decompression bounds violated")
        elif item["method"] == 0:
            raw = body
        else:
            raise ValueError("Unsupported archive compression")
        if zlib.crc32(raw) != item["crc32"]:
            raise ValueError("Archive CRC mismatch")
    else:
        raise ValueError("Unknown source transport")
    if len(raw) != item["bytes"] or sha(raw) != item["sha256"]:
        raise ValueError("Pinned source size/SHA256 mismatch: " + item["id"])
    return raw, transferred


def safe_path(root, name):
    relative = PurePosixPath(name)
    if not name or relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
        raise ValueError("Unsafe source path")
    target = (root / name).resolve()
    if not target.is_relative_to(root.resolve()) or target == root.resolve():
        raise ValueError("Source path escapes cache")
    return target


def source_summary(raw):
    tree = ast.parse(raw)
    forward = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "forward")
    used = {n.id for n in ast.walk(forward) if isinstance(n, ast.Name)}
    calls = [n for n in ast.walk(forward) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "chat_with_agent"]
    return {"sha256": sha(raw), "git_blob": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
            "uses_eval_path": "eval_path" in used, "uses_iterations_left": "iterations_left" in used,
            "requested_tool_caps": [next((ast.literal_eval(k.value) for k in c.keywords if k.arg == "max_tool_calls"), None) for c in calls],
            "syntax_pass": True}


def reconstruct(cache, editor, content):
    metadata = json.loads(content[editor["metadata"]])
    if metadata["parent_genid"] != "initial" or metadata["prev_patch_files"]:
        raise ValueError("Unexpected ancestry; not a direct initial-source patch")
    # These exact pinned includes are ordinary files. No upstream program runs.
    with tempfile.TemporaryDirectory(prefix="source-only-", dir=cache) as directory:
        work = Path(directory).resolve()
        if not work.is_relative_to(cache.resolve()):
            raise ValueError("Temporary source workspace escaped cache")
        (work / "meta_agent.py").write_bytes(content["hyperagents/meta_agent.py"])
        common = ["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", "-C", str(work)]
        subprocess.run(common + ["init", "-q"], check=True, capture_output=True)
        includes = ["--include=" + name for name in editor["include"]]
        patch = content[editor["patch"]]
        for options in (["--check"], []):
            subprocess.run(common + ["apply", "--whitespace=nowarn", *options, *includes, "-"], input=patch, check=True, capture_output=True)
        files = {}
        for name in editor["include"]:
            path = safe_path(work, name)
            raw = path.read_bytes()
            ast.parse(raw)  # Parse only: do not import, eval, exec or run source.
            output = safe_path(cache / "editors" / editor["id"], name)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(raw)
            files[name] = {"sha256": sha(raw), "bytes": len(raw), "ast_parse_pass": True}
        summary = source_summary((work / "meta_agent.py").read_bytes())
        if not summary["git_blob"].startswith(editor["meta_blob_prefix"]):
            raise ValueError("Rebuilt Git blob does not match patch postimage")
    return {"id": editor["id"], "parent": "initial", "files": files, "meta_agent": summary,
            "runtime_dependency_closure_verified": False, "ability_advantage_established": False}


def prepare(cache, allow_fetch=False):
    cache = cache.resolve()
    manifests = (ROOT / "manifests").resolve()
    if not manifests.is_relative_to(ROOT.resolve()) or cache == manifests or not cache.is_relative_to(manifests):
        raise ValueError("Output must be a child of this repository's ignored manifests directory")
    cache.mkdir(parents=True, exist_ok=True)
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    content, transferred = {}, 0
    for item in spec["assets"]:
        dest = cache / "assets" / item["sha256"]
        if dest.exists():
            raw = dest.read_bytes()
            if len(raw) != item["bytes"] or sha(raw) != item["sha256"]:
                raise ValueError("Corrupt cached source; automatic replacement refused")
        elif allow_fetch:
            raw, count = fetch(item, spec["archive"])
            transferred += count
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(raw)
        else:
            raise FileNotFoundError("Missing pinned source. Use --fetch once: " + item["id"])
        content[item["id"]] = raw
    reports = [reconstruct(cache, editor, content) for editor in spec["editors"]]
    reference = (ROOT / "templates/rsi_reuse_informed_meta_agent.py").read_bytes().replace(b"\r\n", b"\n")
    reference_target = cache / "editors/informed_baseline/meta_agent.py"
    reference_target.parent.mkdir(parents=True, exist_ok=True)
    reference_target.write_bytes(reference)
    for item in spec["assets"]:
        if item.get("kind") == "scale":
            relative = item["path"].split("tasks/coding-harness-evolution/", 1)[1]
            target = safe_path(cache / "external-development-task", relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content[item["id"]])
            if target.suffix == ".py":
                ast.parse(content[item["id"]])
    shutil.copyfile(cache / "assets" / next(i["sha256"] for i in spec["assets"] if i["id"] == "hyperagents/LICENSE.md"), cache / "UPSTREAM_HYPERAGENTS_LICENSE.md")
    chat = next(n for n in ast.parse(content["hyperagents/agent/llm_withtools.py"]).body if isinstance(n, ast.FunctionDef) and n.name == "chat_with_agent")
    defaults = dict(zip([a.arg for a in chat.args.args[-len(chat.args.defaults):]], chat.args.defaults))
    report = {"mode": "SOURCE_ONLY_NO_MODEL", "status": "STATIC_RECONSTRUCTION_PASS", "spec_sha256": sha(SPEC.read_bytes().replace(b"\r\n", b"\n")),
              "assets_checked": len(spec["assets"]), "network_bytes_this_invocation": transferred,
              "base_meta_agent": source_summary(content["hyperagents/meta_agent.py"]), "editors": reports,
              "informed_reference": source_summary(reference),
              "upstream_default_tool_cap": ast.literal_eval(defaults["max_tool_calls"]),
              "external_task": "coding-harness-evolution: development source only, no data or grader prepared",
              "actual_model_calls": 0, "upstream_python_executed": False, "real_execution_ready": False}
    (cache / "source_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Fetch only missing small pinned public source assets")
    parser.add_argument("--out", type=Path, default=ROOT / "manifests/rsi-source-reuse-v1")
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.fetch), indent=2))


if __name__ == "__main__":
    main()
