"""Checks of the task graph, the selection guards, the strategy computation and data acquisition."""
import csv
import gzip
import hashlib
import io
from itertools import product
from pathlib import Path
import subprocess
import tempfile
import types
import sys
import unittest

import numpy as np
import pandas as pd

from fmbuffer.data.acquire import download, public, wrds
from fmbuffer.data.checks import read_manifest, url_for
from fmbuffer.momentum.strategies import scale_and_signal, simulate
from fmbuffer.oos.settings_guard import read_panel
from fmbuffer.runner.contracts import Task, load_tasks, plan, validate
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from independent_strategy import exposures  # noqa: E402


class Contracts(unittest.TestCase):
    def test_configurations_and_optional_tasks(self):
        tasks = load_tasks(ROOT)
        default = plan(tasks, tasks, True, False)
        enabled = plan(tasks, tasks, False, True)
        self.assertNotIn("stock_level", default)
        self.assertNotIn("original_tables_archive", default)
        self.assertIn("stock_level", enabled)
        self.assertIn("replication_cells_archive", enabled)
        self.assertNotIn("original_tables_archive", enabled)
        explicit = plan(tasks, ["original_tables_archive"], False, False, include_optional=True)
        self.assertIn("original_tables_archive", explicit)
        for manifest, name, folder in (("data", "acquire_public", "public"), ("wrds", "acquire_wrds", "wrds")):
            rows = read_manifest(ROOT / f"config/{manifest}_manifest.csv")
            for row in rows:
                self.assertIn(f"raw/{folder}/{row['file']}", tasks[name].outputs)
                if "url" in row:
                    self.assertTrue(url_for(row).startswith("https://"))
                else:
                    self.assertTrue((ROOT / "config/wrds_queries" / row["query"]).is_file())

    def test_optional_selection_respects_all_ancestor_gates(self):
        gates = {
            "base": ("", ()),
            "stock": ("stock", ("base",)),
            "stata": ("stata", ("base",)),
            "evidence": ("optional", ("stock", "stata")),
            "appendix": (("optional", "stock", "stata"), ("evidence",)),
            "unrelated": ("optional", ("base",)),
        }
        tasks = {name: Task(name, "boundary", "", (), (), (), parents, gate)
                 for name, (gate, parents) in gates.items()}
        validate(tasks, ROOT)
        for skip_stata, stock, optional in product((False, True), repeat=3):
            with self.subTest(skip_stata=skip_stata, stock=stock, optional=optional):
                selection = plan(tasks, ["appendix"], skip_stata, stock, include_optional=optional)
                expected = ("base", "stock", "stata", "evidence", "appendix") if stock and optional and not skip_stata else ()
                self.assertEqual(tuple(selection), expected)
        self.assertEqual(tuple(plan(tasks, tasks, False, True)), ("base", "stock", "stata"))
        self.assertEqual(tuple(plan(tasks, ["unrelated"], True, False, include_optional=True)), ("base", "unrelated"))

    def test_producer_and_reference_validation(self):
        tasks = load_tasks(ROOT)
        cases = [
            ("buffer_validation", dict(outputs=tasks["buffer_training"].outputs), "multiple producers"),
            ("buffer_validation", dict(inputs=("work/unavailable.csv",)), "upstream producer"),
            ("buffer_training", dict(inputs=("reference/statistics.csv",)), "Reference access"),
            ("buffer_validation", dict(parents=("buffer_training", "factor_panel")), "Redundant parents"),
        ]
        for name, change, error in cases:
            updated = {**tasks, name: tasks[name]._replace(**change)}
            with self.subTest(name=name, error=error), self.assertRaisesRegex(ValueError, error):
                validate(updated, ROOT)

    def test_cutoff_refuses_file_before_pandas_decodes_returns(self):
        with tempfile.TemporaryDirectory() as folder:
            panel = Path(folder) / "training.csv.gz"
            with gzip.open(panel, "wt") as stream:
                stream.write("yyyymm,factor,standard_return\n202112,market,.02\n202201,market,invalid\n")
            with self.assertRaisesRegex(ValueError, "exceeds allowed month"):
                read_panel(panel, last=202112)

    def test_selection_refuses_evaluation_months(self):
        from fmbuffer.oos.settings_guard import selection_months
        selection_months(pd.DataFrame({"yyyymm": [202112]}), 202512)
        with self.assertRaisesRegex(ValueError, "Selection accepts months through 202112"):
            selection_months(pd.DataFrame({"yyyymm": [202112, 202201]}), 202512)


class Strategy(unittest.TestCase):
    def test_independent_weights_and_payoff_perturbation(self):
        rng = np.random.default_rng(1)
        values = rng.normal(0, .03, size=(55, 12))
        values[22:28, 0] = np.nan
        values[20:26, 1] = values[20:26, 2]
        raw = pd.DataFrame(values)
        scale, signal = scale_and_signal(raw)
        for width in (0, 1, 5, 13):
            frame, weights, _, _ = simulate(raw, scale, signal, width)
            expected = exposures(values, width)
            np.testing.assert_allclose(weights, expected, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(frame.gross_return, (expected*np.nan_to_num(values)).sum(axis=1),
                                       rtol=1e-9, atol=1e-9)
            changed = raw.copy()
            changed.iloc[33:] *= -2
            _, altered, _, _ = simulate(changed, *scale_and_signal(changed), width)
            np.testing.assert_allclose(weights.iloc[:34], altered.iloc[:34], atol=1e-9, rtol=1e-9)


class Acquisition(unittest.TestCase):
    def test_public_resume_and_wrong_supplied_file(self):
        data = b"complete input"
        row = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), url="https://example.org/input")
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "sample"
            destination.with_suffix(".part").write_bytes(data[:4])

            class Response(io.BytesIO):
                status = 206
                headers = {"Content-Range": f"bytes 4-{len(data)-1}/{len(data)}"}

            def request(req, timeout):
                self.assertEqual(req.get_header("Range"), "bytes=4-")
                return Response(data[4:])

            download(row, destination, request)
            self.assertEqual(destination.read_bytes(), data)
            destination.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                download(row, destination, request)

    def test_public_download_retries_refused_connection(self):
        data = b"complete input"
        row = dict(file="sample", bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                   url="https://example.org/{capture}", year="2025", month="01", day="01")
        calls, pauses = [], []

        class Response(io.BytesIO):
            status = 200
            headers = {}

        def request(req, timeout):
            calls.append(req.full_url)
            if len(calls) < 3:
                raise ConnectionRefusedError("refused")
            return Response(data)

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "package"
            (root / "config").mkdir(parents=True)
            (root / "config/data_manifest.csv").write_text(
                "file,url,bytes,sha256,year,month,day\n" + ",".join(str(row[key]) for key in
                ("file", "url", "bytes", "sha256", "year", "month", "day")) + "\n")
            raw = Path(folder) / "run/raw"
            public(root, raw, request, pauses.append)
            self.assertEqual((raw / "public/sample").read_bytes(), data)
            self.assertEqual(len(calls), 3)
            self.assertEqual(pauses, [10, 30])

    def test_quota_query_retries_after_timeout(self):
        from unittest import mock
        from fmbuffer.runner import storage

        answer = types.SimpleNamespace(stdout="Filesystem space quota limit\n/dev/x:/network 10G 20G 30G\n")
        timeout = subprocess.TimeoutExpired("quota", 1)
        with mock.patch.object(storage.shutil, "which", return_value="quota"):
            with mock.patch.object(storage.subprocess, "run", side_effect=[timeout, timeout, answer]) as run:
                self.assertEqual(storage.quota(), {"/dev/x:/network": (10.0, 20.0, 30.0)})
                self.assertEqual(run.call_count, 3)
            with mock.patch.object(storage.subprocess, "run", side_effect=timeout):
                with self.assertRaisesRegex(ValueError, "did not answer"):
                    storage.quota()

    def test_environment_bootstrap_checks_storage_with_configured_guard(self):
        from unittest import mock
        from fmbuffer.runner import bootstrap_environment

        with tempfile.TemporaryDirectory() as folder:
            workdir = Path(folder) / "run"
            arguments = ["bootstrap_environment", "--root", str(ROOT), "--workdir", str(workdir)]
            (workdir / "environment/bin").mkdir(parents=True)
            (workdir / "environment/bin/python").touch()
            (workdir / "environment/requirements.sha256").write_text(hashlib.sha256((ROOT / "requirements.txt").read_bytes()).hexdigest() + "\n")
            with mock.patch.object(sys, "argv", arguments), mock.patch.object(bootstrap_environment, "prepare") as prepare:
                with mock.patch.dict("os.environ", {"FMBUFFER_QUOTA_STOP_GIB": "7"}):
                    try:
                        bootstrap_environment.main()
                    except FileNotFoundError:
                        pass
            self.assertEqual(prepare.call_args[0][3], {"stop_gib": 7.0, "shared_mount_suffix": ""})

    def test_storage_stop_is_opt_in(self):
        from unittest import mock
        from fmbuffer.runner import storage

        usage = {"/dev/x:/shared": (500.0, 0.0, 0.0)}
        with mock.patch.object(storage, "quota", return_value=usage):
            with mock.patch.object(storage.subprocess, "check_output", return_value="/dev/x:/shared\n"):
                with mock.patch.object(storage.shutil, "which", return_value="findmnt"):
                    storage.check_storage(Path("."), 0)
                    with self.assertRaisesRegex(ValueError, "Limit is 440.0"):
                        storage.check_storage(Path("."), 0, 440)
            with mock.patch.object(storage.subprocess, "check_output", return_value="/dev/other\n"):
                with mock.patch.object(storage.shutil, "which", return_value="findmnt"):
                    storage.check_storage(Path("."), 0, 490)
                    with self.assertRaisesRegex(ValueError, "Shared usage"):
                        storage.check_storage(Path("."), 0, 490, "/shared")
        self.assertEqual(storage.guard({}), {"stop_gib": 0.0, "shared_mount_suffix": ""})

    def test_wrds_export_through_a_database_connection(self):
        data = b"key,value\n1,2\n"

        class Cursor:
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                pass
            def copy_expert(self, query, stream):
                if query != "COPY (SELECT key, value FROM data) TO STDOUT WITH CSV HEADER":
                    raise AssertionError(query)
                stream.write(data)

        class Connection:
            def cursor(self):
                return Cursor()
            def close(self):
                pass

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            queries = root / "config/wrds_queries"
            queries.mkdir(parents=True)
            (queries / "fixture.sql").write_text("SELECT key, value FROM data\n")
            with (queries.parent / "wrds_manifest.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow("file query rows bytes sha256 csv_sha256".split())
                writer.writerow(["fixture.gz", "fixture.sql", 1, 0, "", hashlib.sha256(data).hexdigest()])
            wrds(root, root / "raw", "reader", False, lambda user: Connection())
            self.assertEqual(gzip.decompress((root / "raw/wrds/fixture.gz").read_bytes()), data)
            self.assertIn('"comparison": "reference"', (root / "raw/wrds/checksums.json").read_text())


class SuppliedFiles(unittest.TestCase):
    def test_public_accepts_verified_files_without_network(self):
        data = b"supplied"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config").mkdir()
            with (root / "config/data_manifest.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow("file url bytes sha256 year month day".split())
                writer.writerow(["item.bin", "https://example.org/{capture}", len(data),
                                 hashlib.sha256(data).hexdigest(), "7", "8", "9"])
            self.assertEqual(url_for(read_manifest(root / "config/data_manifest.csv")[0]), "https://example.org/789")
            (root / "raw/public").mkdir(parents=True)
            (root / "raw/public/item.bin").write_bytes(data)
            from fmbuffer.data.acquire import public
            public(root, root / "raw")

    def test_wrds_verification_of_supplied_export(self):
        data = b"key,value\n1,2\n"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config/wrds_queries").mkdir(parents=True)
            (root / "raw/wrds").mkdir(parents=True)
            payload = gzip.compress(data, mtime=0)
            (root / "raw/wrds/item.gz").write_bytes(payload)
            with (root / "config/wrds_manifest.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow("file query rows bytes sha256 csv_sha256".split())
                writer.writerow(["item.gz", "item.sql", 2, len(payload), "", ""])
            wrds(root, root / "raw", None, True)
            report = (root / "raw/wrds/checksums.json").read_text()
            self.assertIn('"comparison": "source_extract"', report)
            self.assertIn('"rows": 1', report)
