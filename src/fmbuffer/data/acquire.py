"""Acquire public archives and credentialed WRDS exports."""
import argparse
import gzip
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

from .checks import csv_metadata, matches, read_manifest, url_for
from fmbuffer.runner.receipts import digest, publish_json, output_path


def public_request(url, headers, open_url):
    request = Request(url, headers=headers)
    try:
        return open_url(request, timeout=60)
    except HTTPError as exc:
        if exc.code != 403 or urlparse(url).hostname != "dataverse.harvard.edu" or urlparse(exc.url).hostname == "dataverse.harvard.edu":
            raise
        exc.close()
    # The dataset API redirects to a time-limited object URL that can answer 403 once it has expired. Retry with a fresh
    # query string, because a cached 403 for the same URL would otherwise be reused.
    fresh_url = url + ("&" if "?" in url else "?") + f"request={uuid4().hex}"
    return open_url(Request(fresh_url, headers=headers), timeout=60)


def download(row, dest, open_url=urlopen):
    if matches(dest, row):
        return
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"Checksum mismatch for supplied file: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if part.is_symlink():
        raise ValueError(f"Unrecognized download path: {part}")
    expected = int(row["bytes"])
    offset = part.stat().st_size if part.exists() else 0
    if offset == expected and matches(part, row):
        part.replace(dest)
        return
    if offset >= expected:
        part.replace(part.with_suffix(f".{digest(part)}"))
        offset = 0
    headers = {"Accept-Encoding": "identity", "User-Agent": "fmbuffer"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with public_request(url_for(row), headers, open_url) as response:
        partial = response.status == 206
        if partial and not re.fullmatch(rf"bytes {offset}-{expected - 1}/{expected}", response.headers.get("Content-Range", "")):
            raise ValueError(f"Invalid download range for {dest}")
        with part.open("ab" if partial else "wb") as stream:
            remaining = expected - (offset if partial else 0)
            while remaining:
                block = response.read(min(remaining, 1 << 20))
                if not block:
                    break
                stream.write(block)
                remaining -= len(block)
            if response.read(1):
                raise ValueError(f"Download exceeds expected size for {dest}")
    if not matches(part, row):
        raise ValueError(f"Incomplete or mismatched download: {dest}")
    part.replace(dest)


ATTEMPTS = 6


def public(root, raw, open_url=urlopen, pause=time.sleep):
    """Download every manifest file; a refused or interrupted connection resumes the partial file after a pause."""
    for row in read_manifest(root / "config/data_manifest.csv"):
        path = output_path(raw, "public/" + row["file"])
        for attempt in range(ATTEMPTS):
            try:
                download(row, path, open_url)
                break
            except OSError as exc:
                if attempt == ATTEMPTS - 1:
                    raise ValueError(f"{row['file']}: {exc}") from exc
                pause(10 * 3 ** attempt)


def connect(user):
    import psycopg2

    connection = psycopg2.connect(
        host=os.getenv("PGHOST", "wrds-pgdata.wharton.upenn.edu"),
        port=os.getenv("PGPORT", "9737"), dbname=os.getenv("PGDATABASE", "wrds"),
        user=user, sslmode="require", connect_timeout=30,
    )
    connection.set_session(readonly=True, autocommit=True)
    return connection


def wrds(root, raw, user, verify_only, connect_database=connect):
    records = read_manifest(root / "config/wrds_manifest.csv")
    report_path = output_path(raw, "wrds/checksums.json")
    folder = report_path.parent
    folder.mkdir(parents=True, exist_ok=True)
    if os.getenv("SLURM_JOB_ID"):
        raise ValueError("Compute nodes cannot reach WRDS: run the acquisition on a login node or any machine with network access")
    reports = {}
    connection = None
    try:
        for row in records:
            path = output_path(raw, "wrds/" + row["file"])
            if not path.exists():
                if verify_only or not user:
                    raise ValueError(f"WRDS export missing: {row['file']}. Supply verified exports or a WRDS username.")
                if connection is None:
                    connection = connect_database(user)
                query = (root / "config/wrds_queries" / row["query"]).read_text().strip()
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_suffix(".gz.part")
                if part.exists() or part.is_symlink():
                    raise ValueError(f"Partial WRDS export exists: {part}")
                with part.open("xb") as output:
                    with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as stream:
                        with connection.cursor() as cursor:
                            cursor.copy_expert(f"COPY ({query}) TO STDOUT WITH CSV HEADER", stream)
                csv_metadata(part)
                part.replace(path)
            checksum = digest(path)
            if checksum == row["sha256"] and row["rows"]:
                rows, content = int(row["rows"]), row["csv_sha256"] or None
                classification = "reference"
            else:
                rows, content = csv_metadata(path)
                same = row["csv_sha256"] and row["csv_sha256"] == content and rows == int(row["rows"])
                classification = "reference" if same else "source_extract"
            reports[row["file"]] = dict(rows=rows, sha256=checksum, csv_sha256=content, comparison=classification)
    finally:
        if connection is not None:
            connection.close()
    publish_json(report_path, reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("source", choices=("public", "wrds"))
    parser.add_argument("--wrds-user", default=os.getenv("WRDS_USERNAME") or os.getenv("PGUSER"))
    parser.add_argument("--verify-raw", action="store_true")
    args = parser.parse_args()
    if args.source == "public":
        public(args.root, Path("raw"))
    else:
        wrds(args.root, Path("raw"), args.wrds_user, args.verify_raw)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
