import hashlib

import pytest

from qdata import download
from qdata.paths import FileSpec


class FakeResponse:
    def __init__(self, body: bytes):
        self.body = body
        self.text = body.decode(errors="replace")

    def iter_content(self, n):
        for i in range(0, len(self.body), n):
            yield self.body[i:i + n]


def _fake_get(files: dict[str, bytes], calls: list[str]):
    def get(session, url, stream=False, retries=4):
        calls.append(url)
        return FakeResponse(files[url]) if url in files else None
    return get


def test_parse_checksum():
    digest = "a" * 64
    assert download.parse_checksum(f"{digest}  X.zip\n", "X.zip") == digest
    with pytest.raises(ValueError):
        download.parse_checksum(f"{digest}  Y.zip", "X.zip")
    with pytest.raises(ValueError):
        download.parse_checksum("nothex  X.zip", "X.zip")


def test_download_verifies_and_skips(tmp_path, monkeypatch):
    spec = FileSpec("spot", "aggTrades", "BTCUSDT", "2026-11-01")
    body = b"zip-bytes"
    files = {spec.url: body,
             spec.checksum_url: f"{hashlib.sha256(body).hexdigest()}  {spec.filename}\n".encode()}
    calls: list[str] = []
    monkeypatch.setattr(download, "_get", _fake_get(files, calls))

    r = download.fetch_one(spec, None, tmp_path)
    assert r.status == "downloaded"
    dest = spec.local_path(tmp_path)
    assert dest.read_bytes() == body
    assert not dest.with_name(dest.name + ".part").exists()

    calls.clear()
    assert download.fetch_one(spec, None, tmp_path).status == "skipped"
    assert calls == []


def test_download_rejects_bad_checksum(tmp_path, monkeypatch):
    spec = FileSpec("futures", "aggTrades", "BTCUSDT", "2026-11-01")
    files = {spec.url: b"tampered", spec.checksum_url: f"{'0' * 64}  {spec.filename}".encode()}
    monkeypatch.setattr(download, "_get", _fake_get(files, []))
    r = download.fetch_one(spec, None, tmp_path)
    assert r.status == "failed"
    dest = spec.local_path(tmp_path)
    assert not dest.exists() and not dest.with_name(dest.name + ".part").exists()


def test_missing_file_is_reported(tmp_path, monkeypatch):
    spec = FileSpec("spot", "aggTrades", "BTCUSDT", "2030-01-01")
    monkeypatch.setattr(download, "_get", _fake_get({}, []))
    assert download.fetch_one(spec, None, tmp_path).status == "missing"
