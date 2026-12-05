"""CPU-only delivery entry point; real launch is deliberately not enabled."""
import argparse
import hashlib
import json
from pathlib import Path
from rsi_mechanism.core import sha, write_json
from .model import check_config
from .ledger import Ledger
from .engine import Study
from .double import DoubleBackend, data_fixture, fake_grade, token_units


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--out", default="results/TEST_DOUBLE/DRSI-LINEAGE-PILOT-v1")
    p.add_argument("--mode", choices=["TEST_DOUBLE", "REAL"], default="TEST_DOUBLE")
    args = p.parse_args()
    if args.mode != "TEST_DOUBLE":
        raise RuntimeError("REAL launch disabled: pinned data, model-tokenizer and environment binding review required")
    root = Path(args.root).resolve()
    out = Path(args.out).resolve()
    config = json.loads((root / "configs/rsi-lineage-pilot-v1.json").read_text(encoding="utf-8"))
    bound = check_config(config)
    data = data_fixture(config)
    files = [p for name in ("rsi_lineage", "rsi_mechanism", "rsi_development_v2b", "rsi_repair", "dev_eval")
             for p in (root / "src" / name).glob("*.py")]
    # Portable CPU replay only. A future REAL binding must record exact runtime bytes separately.
    source_hashes = {x.relative_to(root).as_posix(): hashlib.sha256(
        x.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for x in sorted(files)}
    config["binding"] = sha({"config": config, "data": data, "sources": source_hashes, "mode": "TEST_DOUBLE"})
    backend = DoubleBackend()
    ledger = Ledger(out, config, backend, token_units)
    result = Study(data, config, ledger, out, fake_grade).run()
    write_json(out / "cpu_binding.json", {"binding": config["binding"], "sources": source_hashes,
                                         "mode": "TEST_DOUBLE", "dispatch_bound": bound,
                                         "source_hash_contract": "UTF-8 source bytes with CRLF normalized to LF; CPU replay only"})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
