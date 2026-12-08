"""Create a verified, isolated source copy. Never modify the original experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source: Path, destination: Path) -> dict:
    package = Path(__file__).resolve().parent
    source, destination = source.resolve(), destination.resolve()
    if destination == source or destination.is_relative_to(source) or destination.exists():
        raise ValueError('Destination must be new and outside the original experiment directory')
    provenance = json.loads((package/'SOURCE.json').read_text(encoding='utf-8'))
    # Check every input before creating any destination file.
    expected = provenance['source_files_sha256']
    source_bytes = {}
    for name, expected_hash in expected.items():
        target = (source/name).resolve()
        if not target.is_relative_to(source):
            raise ValueError(f'Invalid source path: {name}')
        raw = target.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ValueError(f'Upstream source changed: {name}; review the change before preparing a copy')
        source_bytes[name] = raw
    runtime = package.parent/'drsi_physvlm_bridge/runtime.py'
    if sha(runtime) != provenance['shared_runtime_sha256']:
        raise ValueError('Shared I/O helper version changed')
    destination.mkdir(parents=True)
    for name in expected:
        target = destination/name
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(source_bytes[name])
    for name in ('cycle2_track_a_confirm.py','cycle2_safety.py'):
        (destination/'src'/name).write_bytes((package/name).read_bytes())
    (destination/'src/cycle2_io.py').write_bytes(runtime.read_bytes())
    (destination/'test_cycle2.py').write_bytes((package/'tests/test_cycle2.py').read_bytes())
    (destination/'README.md').write_bytes((package/'README.md').read_bytes())
    manifest = {'original_source':str(source),'source_capture':provenance,
                'files_sha256':{p.relative_to(destination).as_posix():sha(p) for p in sorted(destination.rglob('*')) if p.is_file()},
                'status':'PREPARED_NOT_EXECUTED_NO_MODEL_CALLS'}
    (destination/'PREPARED_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args()
    manifest=prepare(args.source,args.destination)
    print(json.dumps({'destination':str(args.destination.resolve()),'files':len(manifest['files_sha256']),'status':manifest['status']}))
