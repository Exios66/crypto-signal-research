"""Fetch Binance Vision zips and verify each against its .CHECKSUM file.

    python -m qdata.download <market> <dataset> <symbol> <start> <end> [--interval 1m] [--freq daily]

Files already present are skipped. A file is only renamed into place after its
SHA-256 matches the published checksum (the same check as ``shasum -a 256 -c``
on macOS), so a file that exists has been verified.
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


def _get(session: requests.Session, url: str, stream: bool = False, retries: int = 4):
    delay = 2.0
    for attempt in range(retries + 1):
        try:
            r = session.get(url, stream=stream, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == retries:
                raise
            log.warning("GET %s failed (%s); retrying in %.0fs", url, e, delay)
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def fetch_one(spec: FileSpec, session: requests.Session, root: Path | None = None) -> Result:
    dest = spec.local_path(root)
    checksum_path = dest.with_name(dest.name + ".CHECKSUM")
    if dest.exists() and checksum_path.exists():
        return Result(spec, "skipped")

    dest.parent.mkdir(parents=True, exist_ok=True)
    r = _get(session, spec.checksum_url)
    if r is None:
        return Result(spec, "missing", "no .CHECKSUM published (404)")
    checksum_text = r.text

    r = _get(session, spec.url, stream=True)
    if r is None:
        return Result(spec, "missing", "zip not published (404)")
    tmp = dest.with_name(dest.name + ".part")
    with tmp.open("wb") as f:
        for chunk in r.iter_content(CHUNK):
            f.write(chunk)
    try:
        verify(tmp, checksum_text, name=dest.name)
    except ChecksumMismatch as e:
        tmp.unlink(missing_ok=True)
        return Result(spec, "failed", str(e))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    checksum_path.write_text(checksum_text)
    tmp.replace(dest)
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
