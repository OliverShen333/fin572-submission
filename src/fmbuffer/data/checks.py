"""Read and verify input manifests."""
import csv
import gzip
import hashlib
import re
from pathlib import PurePosixPath
from urllib.parse import urlparse

from fmbuffer.runner.receipts import digest


def read_manifest(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for entry in rows:
        name = PurePosixPath(entry["file"])
        if name.is_absolute() or ".." in name.parts or name in seen or str(name) != entry["file"]:
            raise ValueError(f"Invalid manifest path: {name}")
        seen.add(name)
        for column in ("sha256", "csv_sha256"):
            value = entry.get(column, "")
            if value and not re.fullmatch("[a-f0-9]{64}", value):
                raise ValueError(f"Invalid SHA-256 for {name}")
    return rows


def url_for(row):
    date_fields = {key: row.get(key, "") for key in ("year", "month", "day")}
    url = row["url"].format(capture="".join(date_fields.values()), **date_fields)
    if urlparse(url).scheme != "https":
        raise ValueError(f"Expected HTTPS source: {url}")
    return url


def matches(path, row):
    return path.is_file() and path.stat().st_size == int(row["bytes"]) and digest(path) == row["sha256"]


def csv_metadata(path):
    total = 0
    checksum = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
            total += block.count(b"\n")
    return max(0, total - 1), checksum.hexdigest()
