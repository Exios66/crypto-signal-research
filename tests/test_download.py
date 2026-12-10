import hashlib

import pytest
import requests

from qdata import download
from qdata.paths import FileSpec

SPEC = FileSpec("spot", "aggTrades", "BTCUSDT", "2026-11-01")
BODY = b"zip-bytes" * 1000
CHECKSUM = f"{hashlib.sha256(BODY).hexdigest()}  {SPEC.filename}\n".encode()


class FakeResponse:
    def __init__(self, status: int, body: bytes = b"", cut_after: int | None = None):
        self.status_code = status
        self.body = body
        self.text = body.decode(errors="replace")
        self.cut_after = cut_after
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, n):
        sent = 0
        for i in range(0, len(self.body), 1000):
            if self.cut_after is not None and sent >= self.cut_after:
                raise requests.exceptions.ChunkedEncodingError("connection dropped")
            sent += 1000
            yield self.body[i:i + 1000]

    def close(self):
        self.closed = True


class FakeSession:
    """Serves a scripted list of responses per URL, in order (the last one repeats)."""

    def __init__(self, script: dict[str, list]):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[str] = []
        self.responses: list[FakeResponse] = []

    def get(self, url, stream=False, timeout=None):
        self.calls.append(url)
        queue = self.script.get(url, [FakeResponse(404)])
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        self.responses.append(item)
        return item


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(download, "_sleep", lambda s: None)


def test_parse_checksum():
    digest = "a" * 64
    assert download.parse_checksum(f"{digest}  X.zip\n", "X.zip") == digest
    with pytest.raises(ValueError):
        download.parse_checksum(f"{digest}  Y.zip", "X.zip")
    with pytest.raises(ValueError):
        download.parse_checksum("nothex  X.zip", "X.zip")


def test_download_verifies_and_skips(tmp_path):
    s = FakeSession({SPEC.url: [FakeResponse(200, BODY)],
                     SPEC.checksum_url: [FakeResponse(200, CHECKSUM)]})
    assert download.fetch_one(SPEC, s, tmp_path).status == "downloaded"
    dest = SPEC.local_path(tmp_path)
    assert dest.read_bytes() == BODY
    assert not dest.with_name(dest.name + ".part").exists()
    assert all(r.closed for r in s.responses)

    s.calls.clear()
    assert download.fetch_one(SPEC, s, tmp_path).status == "skipped"
    assert s.calls == []


def test_bad_checksum_rejected_and_cleaned(tmp_path):
    s = FakeSession({SPEC.url: [FakeResponse(200, b"tampered")],
                     SPEC.checksum_url: [FakeResponse(200, CHECKSUM)]})
    r = download.fetch_one(SPEC, s, tmp_path)
    assert r.status == "failed"
    dest = SPEC.local_path(tmp_path)
    assert not dest.exists() and not dest.with_name(dest.name + ".part").exists()


def test_missing_file_is_reported(tmp_path):
    assert download.fetch_one(SPEC, FakeSession({}), tmp_path).status == "missing"


def test_transfer_cut_midway_is_retried(tmp_path):
    s = FakeSession({SPEC.url: [FakeResponse(200, BODY, cut_after=3000), FakeResponse(200, BODY)],
                     SPEC.checksum_url: [FakeResponse(200, CHECKSUM)]})
    assert download.fetch_one(SPEC, s, tmp_path).status == "downloaded"
    assert s.calls.count(SPEC.url) == 2
    assert SPEC.local_path(tmp_path).read_bytes() == BODY


def test_server_errors_retried_then_fail_cleanly(tmp_path):
    s = FakeSession({SPEC.url: [FakeResponse(503)], SPEC.checksum_url: [FakeResponse(200, CHECKSUM)]})
    r = download.fetch_one(SPEC, s, tmp_path)
    assert r.status == "failed" and "5 attempts" in r.detail
    assert s.calls.count(SPEC.url) == 5
    dest = SPEC.local_path(tmp_path)
    assert not dest.with_name(dest.name + ".part").exists()


def test_client_error_not_retried(tmp_path):
    s = FakeSession({SPEC.url: [FakeResponse(403)], SPEC.checksum_url: [FakeResponse(200, CHECKSUM)]})
    assert download.fetch_one(SPEC, s, tmp_path).status == "failed"
    assert s.calls.count(SPEC.url) == 1


def test_one_failure_does_not_stop_the_rest(tmp_path, monkeypatch):
    calls = []

    def flaky(spec, session, root=None):
        calls.append(spec.period)
        if spec.period == "2026-11-01":
            raise OSError("disk hiccup")
        return download.Result(spec, "downloaded")

    monkeypatch.setattr(download, "fetch_one", flaky)
    res = download.download("spot", "aggTrades", "BTCUSDT", "2026-11-01", "2026-11-03", root=tmp_path)
    assert [r.status for r in res] == ["failed", "downloaded", "downloaded"]
    assert calls == ["2026-11-01", "2026-11-02", "2026-11-03"]


def test_damaged_existing_zip_is_refetched(tmp_path):
    s = FakeSession({SPEC.url: [FakeResponse(200, BODY)],
                     SPEC.checksum_url: [FakeResponse(200, CHECKSUM)]})
    assert download.fetch_one(SPEC, s, tmp_path).status == "downloaded"
    dest = SPEC.local_path(tmp_path)
    dest.write_bytes(b"bit rot")
    assert download.fetch_one(SPEC, s, tmp_path).status == "downloaded"
    assert dest.read_bytes() == BODY


def test_sidecar_without_zip_is_not_trusted(tmp_path):
    dest = SPEC.local_path(tmp_path)
    dest.parent.mkdir(parents=True)
    dest.with_name(dest.name + ".CHECKSUM").write_bytes(CHECKSUM)
    s = FakeSession({SPEC.url: [FakeResponse(200, BODY)],
                     SPEC.checksum_url: [FakeResponse(200, CHECKSUM)]})
    assert download.fetch_one(SPEC, s, tmp_path).status == "downloaded"
