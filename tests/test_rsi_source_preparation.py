"""Protect against costly full-archive reads and corrupt/escaping source assets."""
import hashlib
import importlib.util
import io
from pathlib import Path
import struct
import zlib

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/prepare_rsi_reuse.py"
spec = importlib.util.spec_from_file_location("reuse_preparation", PATH)
reuse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reuse)


class Response(io.BytesIO):
    def __init__(self, body, status=200, headers=None):
        super().__init__(body)
        self.status, self.headers = status, headers or {}
        self.read_count = 0

    def read(self, count=-1):
        self.read_count += 1
        return super().read(count)


def zip_fixture():
    raw, name = b"pinned source\n", "source.txt"
    crc = zlib.crc32(raw)
    header = struct.pack("<4s5H3I2H", b"PK\x03\x04", 20, 0, 0, 0, 0, crc, len(raw), len(raw), len(name), 0)
    packed = header + name.encode() + raw + b"\0" * 256
    item = {"id": "fixture", "transport": "zip_range", "name": name, "flags": 0, "method": 0,
            "local_header_offset": 0, "compressed_bytes": len(raw), "bytes": len(raw),
            "crc32": crc, "sha256": hashlib.sha256(raw).hexdigest()}
    archive = {"url": "https://example.invalid/public.zip", "size_bytes": 99_000_000_000}
    headers = {"Content-Range": f"bytes 0-{len(packed)-1}/{archive['size_bytes']}"}
    return item, archive, raw, packed, headers


def test_full_archive_refused_before_body_read():
    item, archive, _, packed, headers = zip_fixture()
    response = Response(packed, 200, headers)
    with pytest.raises(ValueError, match="before reading"):
        reuse.fetch(item, archive, opener=lambda *a, **k: response)
    assert response.read_count == 0


def test_exact_range_and_crc_and_sha_required():
    item, archive, raw, packed, headers = zip_fixture()
    received, count = reuse.fetch(item, archive, opener=lambda *a, **k: Response(packed, 206, headers))
    assert received == raw and count == len(packed)
    with pytest.raises(ValueError, match="before reading"):
        reuse.fetch(item, archive, opener=lambda *a, **k: Response(packed, 206, {"Content-Range": "bytes 0-1/2"}))
    bad = packed.replace(b"pinned source", b"broken source")
    with pytest.raises(ValueError, match="CRC"):
        reuse.fetch(item, archive, opener=lambda *a, **k: Response(bad, 206, headers))
    item["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        reuse.fetch(item, archive, opener=lambda *a, **k: Response(packed, 206, headers))


@pytest.mark.parametrize("name", ["../outside.py", "/absolute.py", "a/../../outside", "C:/outside", "..\\outside", ""])
def test_source_path_cannot_escape(tmp_path, name):
    with pytest.raises(ValueError):
        reuse.safe_path(tmp_path, name)


def test_source_introspection_does_not_execute_python():
    raw = b"raise RuntimeError('must never execute')\nclass MetaAgent:\n def forward(self, repo_path, eval_path, iterations_left=None):\n  return chat_with_agent(repo_path, max_tool_calls=50)\n"
    result = reuse.source_summary(raw)
    assert result["uses_eval_path"] is False
    assert result["requested_tool_caps"] == [50]
