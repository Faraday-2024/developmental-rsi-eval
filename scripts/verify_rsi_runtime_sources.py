"""Verify exact runtime bytes independently of Git's text newline conversion."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def verify(root):
    root = Path(root)
    runs = {}
    for revision in ("v1", "v1b"):
        archive = root / f"runtime-source-{revision}.zip"
        binding_path = f"manifests/rsi-mechanism-binding-{revision}.json"
        with zipfile.ZipFile(archive) as source:
            names = source.namelist()
            binding = json.loads(source.read(binding_path))
            expected_names = set(binding["binding"]["files"]) | {binding_path}
            if len(names) != len(set(names)) or set(names) != expected_names:
                raise ValueError(f"Unexpected or duplicate archive entries: {revision}")
            canonical = json.dumps(binding["binding"], sort_keys=True,
                                   ensure_ascii=False, separators=(",", ":"),
                                   allow_nan=False).encode()
            if hashlib.sha256(canonical).hexdigest() != binding["sha256"]:
                raise ValueError(f"Binding digest mismatch: {revision}")
            for name, expected in binding["binding"]["files"].items():
                if hashlib.sha256(source.read(name)).hexdigest() != expected:
                    raise ValueError(f"Runtime file mismatch: {revision}/{name}")
            public_binding = root / binding_path
            if json.loads(public_binding.read_text(encoding="utf-8")) != binding:
                raise ValueError(f"Published binding mismatch: {revision}")
            runs[revision] = {
                "binding": binding["sha256"],
                "bound_files_verified": len(binding["binding"]["files"]),
                "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }
    report = {"status": "PASS_EXACT_RUNTIME_BYTES", "runs": runs,
              "scope": "bound source/config/public manifest bytes; no private answers or weights"}
    (root / "runtime-source-verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="evidence/RSI-MECH-FEAS-v1/public")
    print(json.dumps(verify(parser.parse_args().root), indent=2))
