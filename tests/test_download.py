import hashlib

import pytest
import requests

from qdata import download
from qdata.paths import FileSpec


class FakeResponse:
    def __init__(self, body: bytes | None, fail_after: int | None = None):
        self.body = body
        self.status_code = 404 if body is None else 200
        self.text = "" if body is None else body.decode(errors="replace")
        self.fail_after = fail_after

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        for i in range(0, len(self.body), n):
            if self.fail_after is not None and i >= self.fail_after:
                raise requests.ConnectionError("connection reset mid-transfer")
            yield self.body[i:i + n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    """Serves ``files``; ``flaky[url] = k`` cuts the first k transfers of ``url`` short."""

    def __init__(self, files: dict[str, bytes], flaky: dict[str, int] | None = None):
        self.files, self.flaky, self.calls = files, dict(flaky or {}), []

    def get(self, url, stream=False, timeout=None):
        self.calls.append(url)
        if self.flaky.get(url, 0) > 0:
            self.flaky[url] -= 1
            return FakeResponse(self.files[url], fail_after=1)
        return FakeResponse(self.files.get(url))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    monkeypatch.setattr(download, "CHUNK", 4)


def _published(spec: FileSpec, body: bytes) -> dict[str, bytes]:
    return {spec.url: body,
            spec.checksum_url: f"{hashlib.sha256(body).hexdigest()}  {spec.filename}\n".encode()}


def _no_part(dest):
    return not dest.with_name(dest.name + ".part").exists()


def test_parse_checksum():
    digest = "a" * 64
    assert download.parse_checksum(f"{digest}  X.zip\n", "X.zip") == digest
    with pytest.raises(ValueError):
        download.parse_checksum(f"{digest}  Y.zip", "X.zip")
    with pytest.raises(ValueError):
        download.parse_checksum("nothex  X.zip", "X.zip")


def test_download_verifies_and_skips(tmp_path):
    spec = FileSpec("spot", "aggTrades", "BTCUSDT", "2026-11-01")
    body = b"zip-bytes"
    s = FakeSession(_published(spec, body))
    assert download.fetch_one(spec, s, tmp_path).status == "downloaded"
    dest = spec.local_path(tmp_path)
    assert dest.read_bytes() == body and _no_part(dest)

    s.calls.clear()
    assert download.fetch_one(spec, s, tmp_path).status == "skipped"
    assert s.calls == []


def test_damaged_file_on_disk_is_downloaded_again(tmp_path):
    spec = FileSpec("spot", "aggTrades", "BTCUSDT", "2026-11-01")
    body = b"zip-bytes"
    s = FakeSession(_published(spec, body))
    download.fetch_one(spec, s, tmp_path)
    dest = spec.local_path(tmp_path)
    dest.write_bytes(b"bit rot")
    assert download.fetch_one(spec, s, tmp_path).status == "downloaded"
    assert dest.read_bytes() == body


def test_transfer_cut_off_is_retried(tmp_path):
    spec = FileSpec("futures", "aggTrades", "ETHUSDT", "2026-11-01")
    body = b"a longer zip body that arrives in several chunks"
    s = FakeSession(_published(spec, body), flaky={spec.url: 2})
    assert download.fetch_one(spec, s, tmp_path, retries=4).status == "downloaded"
    assert spec.local_path(tmp_path).read_bytes() == body
    assert s.calls.count(spec.url) == 3


def test_persistent_failure_is_reported_not_raised(tmp_path):
    spec = FileSpec("futures", "aggTrades", "ETHUSDT", "2026-11-01")
    s = FakeSession(_published(spec, b"a body of several chunks"), flaky={spec.url: 99})
    r = download.fetch_one(spec, s, tmp_path, retries=2)
    assert r.status == "failed" and "ConnectionError" in r.detail
    dest = spec.local_path(tmp_path)
    assert not dest.exists() and _no_part(dest)


def test_download_rejects_bad_checksum(tmp_path):
    spec = FileSpec("futures", "aggTrades", "BTCUSDT", "2026-11-01")
    s = FakeSession({spec.url: b"tampered", spec.checksum_url: f"{'0' * 64}  {spec.filename}".encode()})
    r = download.fetch_one(spec, s, tmp_path)
    assert r.status == "failed"
    dest = spec.local_path(tmp_path)
    assert not dest.exists() and _no_part(dest)


def test_missing_file_is_reported(tmp_path):
    spec = FileSpec("spot", "aggTrades", "BTCUSDT", "2030-01-01")
    assert download.fetch_one(spec, FakeSession({}), tmp_path).status == "missing"
