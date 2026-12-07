"""Small file/provenance helpers shared by the probe, trainer and evaluator."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

UPSTREAM_REV = '2e176e20a2deaa5ac8deea8d679706f1649b53e4'


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, default=str)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@contextlib.contextmanager
def file_lock(path: Path, *, blocking: bool = False):
    """OS-owned advisory lock, automatically released on process death."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            if path.stat().st_size == 0:
                stream.write(b'0'); stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f'Another writer owns {path}') from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise RuntimeError(f'Another writer owns {path}') from exc
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def claim_manifest(path: Path, config: dict, *, journal: Path | None = None) -> str:
    with file_lock(path.with_name(path.name + '.lock'), blocking=True):
        return _claim_manifest(path, config, journal=journal)


def _claim_manifest(path: Path, config: dict, *, journal: Path | None = None) -> str:
    fingerprint = digest(config)
    # Exclusive creation avoids silently replacing a manifest written by another rank.
    data = {'fingerprint': fingerprint, 'config': config}
    if path.exists():
        existing = json.loads(path.read_text(encoding='utf-8'))
        if existing != data:
            raise ValueError(f'Run configuration changed: {path}. Use a new output directory.')
    else:
        if journal is not None and journal.exists() and journal.stat().st_size:
            raise ValueError(f'Unbound legacy results at {journal}; use a new output directory.')
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, data)
    return fingerprint


def read_journal(path: Path, *, repair_tail: bool = False) -> list[dict]:
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    rows, offset = [], 0
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'Non-object journal row in {path}')
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index != len(lines) - 1 or not repair_tail:
                raise ValueError(f'Invalid journal row {index + 1}: {path}')
            # Keep interrupted bytes for inspection; do not discard a previous valid answer.
            suffix = hashlib.sha256(line).hexdigest()[:16]
            backup = path.with_name(path.name + '.interrupted-' + suffix)
            if not backup.exists():
                backup.write_bytes(line)
            with path.open('r+b') as stream:
                stream.truncate(offset)
            break
        rows.append(row)
        offset += len(line)
    # A complete final JSON object without a newline must remain a separate record.
    if rows and offset == len(raw) and raw and not raw.endswith(b'\n') and repair_tail:
        with path.open('ab') as stream:
            stream.write(b'\n'); stream.flush(); os.fsync(stream.fileno())
    return rows


def append_journal(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(row, ensure_ascii=False) + '\n').encode()
    with path.open('ab') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())


def add_upstream(checkout: Path, expected_rev: str = UPSTREAM_REV) -> Path:
    root = checkout.resolve()
    if not (root / 'physevolve/__init__.py').is_file():
        raise ValueError(f'Not a PhysEvolve checkout: {root}')
    rev = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if rev != expected_rev:
        raise ValueError(f'PhysEvolve revision {rev}; expected {expected_rev}')
    # Local edits to the code used for parsing/packing must not hide behind the same commit.
    changed = subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'], text=True)
    if changed.strip():
        raise ValueError('PhysEvolve tracked files are modified; use the pinned clean checkout.')
    loaded = sys.modules.get('physevolve')
    if loaded is not None and getattr(loaded, '__file__', None):
        if Path(loaded.__file__).resolve() != root / 'physevolve/__init__.py':
            raise ValueError('A different PhysEvolve checkout is already imported')
    sys.path.insert(0, str(root))
    return root


def file_metadata(path: Path) -> dict:
    path = path.resolve()
    stat = path.stat()
    if not path.is_file():
        raise ValueError(f'Not a file: {path}')
    return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def model_identity(root: Path, cache_dir: Path) -> dict:
    """Hash weights once before GPU work; share the verified cache across ranks.

    Cache reuse requires matching path, file length and nanosecond mtime. This
    detects normal checkpoint replacement; it is not an adversarial file monitor.
    """
    root = root.resolve()
    if not (root / 'config.json').is_file():
        raise ValueError(f'Missing local model config: {root}')
    paths = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in {'.json', '.jinja', '.jinja2', '.safetensors', '.bin', '.model', '.txt', '.py'})
    if not any(p.suffix in {'.safetensors', '.bin'} for p in paths):
        raise ValueError(f'No local model weights found: {root}')
    metadata = [file_metadata(p) for p in paths]
    cache = cache_dir / (digest(str(root)) + '.json')
    if cache.exists():
        old = json.loads(cache.read_text(encoding='utf-8'))
        if old.get('metadata') == metadata:
            return old['identity']
    hashes = {str(p.relative_to(root)): sha256_file(p) for p in paths}
    if [file_metadata(p) for p in paths] != metadata:
        raise ValueError('Model files changed while computing identity')
    identity = {'path': str(root), 'file_sha256': hashes}
    atomic_json(cache, {'metadata': metadata, 'identity': identity})
    return identity


def package_identity() -> dict:
    return {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob('*')) if p.suffix in {'.py', '.sh'}}


def versions() -> dict:
    result = {'python': sys.version.split()[0]}
    for name in ('torch', 'transformers', 'peft', 'numpy', 'opencv-python', 'Pillow'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'NOT_INSTALLED'
    return result


def parse_answer(raw: str, benchmark: str, answer_type: str) -> tuple[str | None, str | None]:
    """Exactly the same benchmark parser in training and probing."""
    import re
    match = re.search(r'<rationale>(.*?)</rationale>', raw, re.I | re.S)
    rationale = match.group(1).strip() if match else None
    if benchmark == 'causalphys':
        from evaluation.common.causalphys import parse_causalphys_response
        parsed = parse_causalphys_response(raw)
        return parsed.answer, parsed.rationale or rationale
    if benchmark == 'contphy':
        from evaluation.contphy.evaluator import parse_contphy_answer
        return parse_contphy_answer(raw, answer_type), rationale
    if benchmark == 'physbench':
        from evaluation.physbench.qwen_official_adapter import parse_physbench_mc_answer
        return parse_physbench_mc_answer(raw), rationale
    raise ValueError(f'Unknown benchmark: {benchmark}')


def normalize_gold(gold: str, benchmark: str, answer_type: str) -> str:
    if benchmark == 'contphy':
        if answer_type == 'open_ended':
            value = str(gold).lower().strip()
        else:
            value, _ = parse_answer(str(gold), benchmark, answer_type)
    else:
        value = str(gold).strip().upper()
        if value not in {'A', 'B', 'C', 'D'}:
            raise ValueError(f'Invalid {benchmark} gold answer: {gold!r}')
    if not value:
        raise ValueError('Empty gold answer')
    return value
