"""Fetch Binance Vision zips and verify each against its .CHECKSUM file.

    python -m qdata.download <market> <dataset> <symbol> <start> <end> [--interval 1m] [--freq daily]

A file is only renamed into place after its SHA-256 matches the published
checksum (the same check as ``shasum -a 256 -c``), so a zip on disk has been
verified. Files already present are hashed again against their saved checksum and
re-downloaded if they no longer match. Network errors, including a transfer cut
off mid-way, are retried with exponential backoff; a file that still fails is
reported in the results rather than aborting the run.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from qdata.paths import FileSpec, file_specs, parse_date, raw_root

log = logging.getLogger("qdata.download")

USER_AGENT = "qdata/0.1 (research downloader)"
CHUNK = 1 << 20


class ChecksumMismatch(RuntimeError):
    pass


@dataclass
class Result:
    spec: FileSpec
    status: str  # "downloaded" | "skipped" | "missing" | "failed"
    detail: str = ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_checksum(text: str, expected_name: str) -> str:
    """Parse a ``<sha256>  <filename>`` line, as written by ``shasum -a 256``."""
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].lstrip("*") == expected_name:
            digest = parts[0].lower()
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"malformed digest in checksum line: {line!r}")
            return digest
    raise ValueError(f"no checksum for {expected_name} in: {text!r}")


def verify(zip_path: Path, checksum_text: str, name: str | None = None) -> None:
    """Raise ChecksumMismatch unless the file's SHA-256 matches the line for ``name``."""
    expected = parse_checksum(checksum_text, name or zip_path.name)
    actual = sha256_file(zip_path)
    if actual != expected:
        raise ChecksumMismatch(f"{zip_path.name}: expected {expected}, got {actual}")


class NotPublished(Exception):
    """The server answered 404: the file is not (yet) published."""


def _retry(fn, what: str, retries: int = 4, base_delay: float = 2.0):
    """Call ``fn()``; on a network error wait 2, 4, 8 ... seconds and try again.

    A 404 (:class:`NotPublished`) is an answer, not an error, and is not retried.
    """
    delay = base_delay
    for attempt in range(retries + 1):
        try:
            return fn()
        except NotPublished:
            raise
        except (requests.RequestException, OSError) as e:
            if attempt == retries:
                raise
            log.warning("%s failed (%s); retry %d/%d in %.0fs", what, e, attempt + 1, retries, delay)
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def _get_text(session: requests.Session, url: str) -> str:
    r = session.get(url, timeout=60)
    if r.status_code == 404:
        raise NotPublished(url)
    r.raise_for_status()
    return r.text


def _get_file(session: requests.Session, url: str, dest: Path) -> None:
    """Stream ``url`` into ``dest``. A transfer cut off mid-way raises and is retried whole."""
    with session.get(url, stream=True, timeout=60) as r:
        if r.status_code == 404:
            raise NotPublished(url)
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(CHUNK):
                f.write(chunk)


def fetch_one(spec: FileSpec, session: requests.Session, root: Path | None = None,
              retries: int = 4, verify_existing: bool = True) -> Result:
    """Download one zip and its checksum. Never raises for a per-file problem: the
    outcome is in the returned :class:`Result`, and no ``.part`` file is left behind."""
    dest = spec.local_path(root)
    checksum_path = dest.with_name(dest.name + ".CHECKSUM")
    if dest.exists() and checksum_path.exists():
        if not verify_existing:
            return Result(spec, "skipped")
        try:
            verify(dest, checksum_path.read_text(), name=dest.name)
            return Result(spec, "skipped")
        except (ChecksumMismatch, ValueError) as e:
            log.warning("%s on disk does not verify (%s); downloading again", dest.name, e)
            dest.unlink(missing_ok=True)
            checksum_path.unlink(missing_ok=True)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        checksum_text = _retry(lambda: _get_text(session, spec.checksum_url), spec.checksum_url,
                               retries)
        _retry(lambda: _get_file(session, spec.url, tmp), spec.url, retries)
        verify(tmp, checksum_text, name=dest.name)
        checksum_path.write_text(checksum_text)
        tmp.replace(dest)
    except NotPublished as e:
        return Result(spec, "missing", f"not published (404): {e}")
    except (ChecksumMismatch, ValueError, requests.RequestException, OSError) as e:
        return Result(spec, "failed", f"{type(e).__name__}: {e}")
    finally:
        tmp.unlink(missing_ok=True)
    return Result(spec, "downloaded")


def download(
    market: str,
    dataset: str,
    symbol: str,
    start: str,
    end: str,
    freq: str = "daily",
    interval: str | None = None,
    root: Path | None = None,
) -> list[Result]:
    specs = file_specs(market, dataset, symbol, parse_date(start), parse_date(end), freq, interval)
    results: list[Result] = []
    with requests.Session() as s:
        s.headers["User-Agent"] = USER_AGENT
        for spec in specs:
            res = fetch_one(spec, s, root)
            log.info("%-10s %s %s", res.status, spec.filename, res.detail)
            results.append(res)
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("market", choices=["spot", "futures"])
    p.add_argument("dataset", choices=["aggTrades", "trades", "klines"])
    p.add_argument("symbol")
    p.add_argument("start", help="YYYY-MM-DD")
    p.add_argument("end", help="YYYY-MM-DD (inclusive)")
    p.add_argument("--freq", choices=["daily", "monthly"], default="daily")
    p.add_argument("--interval", help="kline interval, e.g. 1m (klines only)")
    p.add_argument("--root", type=Path, help=f"raw data root (default {raw_root()})")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.dataset == "klines" and not args.interval:
        p.error("klines need --interval")
    results = download(args.market, args.dataset, args.symbol, args.start, args.end,
                       args.freq, args.interval, args.root)
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    log.info("summary: %s", counts)
    return 1 if counts.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
