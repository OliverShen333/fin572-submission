"""Paper bindings, comparison edge cases and result transformations."""
import json
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import tomli

from fmbuffer.compare.rules import measure, summarize
from fmbuffer.compare.run import cells, compare_table
from fmbuffer.paper.figures import Canvas, net_difference
from fmbuffer.paper.text_numbers import resolve, uncomputed_claims, used_keys
from fmbuffer.paper.statistics import risk_statistics
from fmbuffer.paper.build import coverage
from fmbuffer.runner.contracts import load_tasks

ROOT = Path(__file__).resolve().parents[1]


class Comparison(unittest.TestCase):
    def setUp(self):
        with (ROOT / "config/comparison_tolerances.toml").open("rb") as stream:
            self.rules = tomli.load(stream)

    def test_float_spacing_across_zero_and_negative_values(self):
        for value in (-1., 0., 1.):
            adjacent = float(np.nextafter(np.float32(value), np.float32(np.inf)))
            observed = measure(value, adjacent, "F", self.rules)
            self.assertLessEqual(observed["ulp_distance"], 1)
            self.assertTrue(observed["within_rule"])

    def test_missing_monte_carlo_uncertainty_is_not_evaluated(self):
        self.assertFalse(measure(1, 1, "U", self.rules)["evaluated"])
        self.assertFalse(measure(1, 2, "U", self.rules, standard_error=.01)["within_rule"])
        self.assertTrue(measure(1, 1.02, "U", self.rules, standard_error=.01)["within_rule"])

    def test_exact_counts_and_printed_rounding(self):
        self.assertFalse(measure(12, 13, "E", self.rules)["within_rule"])
        self.assertTrue(measure(-.0001, 0, "P", self.rules, precision=2)["within_rule"])
        self.assertFalse(measure(.01, .02, "P", self.rules, precision=2)["within_rule"])

    def test_table_counts_and_text_are_reported_separately(self):
        rows = compare_table("example", "\\midrule\n2 & 1.23", "\\midrule\n3 & 1.234", self.rules)
        self.assertEqual([row["category"] for row in rows], ["E", "P"])
        self.assertEqual(summarize(rows)[0]["outside_rule"], 1)
        self.assertEqual(cells(r"\midrule 2{,}036 & $-$1.25"), ["2036", "-1.25"])
        self.assertEqual(cells(r"\midrule 3.5--3.9 & -1.25"), ["3.5", "3.9", "-1.25"])


class Paper(unittest.TestCase):
    def test_computed_claim_cannot_be_replaced_by_typed_text(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'paper').mkdir()
            (root/'results').mkdir()
            (root/'paper/main.tex').write_text('Reported result 1.23.')
            (root/'paper/number_bindings.json').write_text(json.dumps({'quantity': {'source': 'results/values.csv'}}))
            (root/'results/text_numbers.json').write_text(json.dumps({'values': {}}))
            current = Path.cwd()
            try:
                os.chdir(root)
                with self.assertRaisesRegex(ValueError, 'disagree'):
                    coverage(root)
            finally:
                os.chdir(current)

    def test_risk_period_alignment_and_initial_wealth(self):
        index = pd.Index([1, 2, 3, 4, 5, 6, 7, 8])
        net = pd.Series([-.1, .1, .02, -.01, .03, .01, -.02, .01], index=index)
        benchmark = pd.DataFrame({'market': np.arange(8)/100}, index=index)
        result = risk_statistics(net, net, benchmark)
        self.assertAlmostEqual(result['drawdown'], 10)
        self.assertEqual(result['alpha'], 0)
        with self.assertRaisesRegex(ValueError, 'months differ'):
            risk_statistics(net, net, benchmark.iloc[1:])

    def test_typed_claim_register_checks_exact_location(self):
        with tempfile.TemporaryDirectory() as folder:
            paper = Path(folder)
            path = paper / 'main.tex'
            path.write_text('Reported quantity 1.23.\n')
            record = dict(key='claim', file='main.tex', number='1.23', offset=18, line=1,
                          file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (paper/'claims_not_computed.json').write_text(json.dumps([record]))
            self.assertEqual(len(uncomputed_claims(paper)), 1)
            path.write_text('Reported quantity 1.24.\n')
            with self.assertRaisesRegex(ValueError, 'location differs'):
                uncomputed_claims(paper)

    def test_binding_refuses_reference_inputs_and_ambiguous_keys(self):
        with self.assertRaisesRegex(ValueError, "result artifacts"):
            resolve(dict(source="reference/table.csv", where={}, column="value", decimals=2))
        with tempfile.TemporaryDirectory() as folder:
            current = Path.cwd()
            try:
                os.chdir(folder)
                Path("results").mkdir()
                Path("results/values.csv").write_text("key,value\nx,1.25\nx,2.5\n")
                with self.assertRaisesRegex(ValueError, "Expected one result cell"):
                    resolve(dict(source="results/values.csv", where=dict(key="x"), column="value", decimals=2))
                Path("results/values.csv").write_text("key,value,schema\nx,1.25,observed\n")
                with self.assertRaisesRegex(ValueError, "Table schema differs"):
                    resolve(dict(source="results/values.csv", where=dict(key="x"), column="value", decimals=2, schema="specified"))
                value, evidence = resolve(dict(source="results/values.csv", where=dict(key="x"), column="value", decimals=2, explicit_plus=True))
                self.assertEqual(value, "+1.25")
                self.assertEqual(evidence["column"], "value")
            finally:
                os.chdir(current)

    def test_monthly_path_uses_paired_difference_and_rejects_duplicates(self):
        frame = pd.DataFrame(dict(yyyymm=[200001, 200001, 200002, 200002], width=[0, 9, 0, 9],
                                  scenario=["primary"]*4, net_return=[.01, .02, -.02, -.03]))
        np.testing.assert_allclose(net_difference(frame, "primary", 9), [100, -100])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            net_difference(pd.concat([frame, frame.iloc[:1]]), "primary", 9)

    def test_vector_canvas_is_readable_pdf(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "figure.pdf"
            canvas = Canvas(100, 100)
            canvas.text(10, 10, "Figure")
            canvas.line([(0, 0), (100, 100)])
            canvas.save(path)
            self.assertTrue(path.read_bytes().startswith(b"%PDF-"))
            self.assertIn(b"/Count 1", path.read_bytes())

    def test_indexed_raster_is_embedded_with_its_palette(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "figure.pdf"
            canvas = Canvas(100, 100)
            palette = np.zeros((256, 3))
            palette[255] = (255, 0, 0)
            canvas.image(10, 10, 50, 50, np.array([[0, 255], [255, 0]], dtype=np.uint8), palette)
            canvas.save(path)
            content = path.read_bytes()
            self.assertIn(b"/Subtype /Image /Width 2 /Height 2", content)
            self.assertIn(b"/Indexed /DeviceRGB 255", content)
            self.assertIn(b"/XObject << /Im1 6 0 R >>", content)

    def test_macro_catalog_coverage_and_result_only_sources(self):
        bindings = json.loads((ROOT / "paper/number_bindings.json").read_text())
        self.assertEqual(used_keys(ROOT / "paper"), set(bindings))
        for binding in bindings.values():
            if binding.get("source"):
                self.assertTrue(binding["source"].startswith("results/"))

    def test_every_typed_count_is_registered(self):
        import re
        number = r"\d{1,3}(?:,\d{3})+|\d+"
        counts = re.compile(rf"(?<![\d,.])(?:({number})(?: of (?:the )?| ?/ ?)({number})|(127)(?= to \d))(?!\d|\.\d|\\)")
        register = json.loads((ROOT / "paper/claims_not_computed.json").read_text())
        registered = {(row["file"], row["offset"]) for row in register}
        found = 0
        for path in [ROOT / "paper/main.tex", *sorted((ROOT / "paper/templates").glob("*.tex"))]:
            label = str(path.relative_to(ROOT / "paper"))
            text = path.read_text()
            for match in counts.finditer(text):
                for group in (1, 2, 3):
                    if match.group(group):
                        found += 1
                        self.assertIn((label, match.start(group)), registered, f"{label}: {match.group(0)}")
        self.assertGreater(found, 0)

    def test_thousands_separator_in_bound_count(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            previous = Path.cwd()
            os.chdir(folder)
            try:
                Path("results").mkdir()
                Path("results/values.csv").write_text("claim,value\ncount,1143\n")
                rendered, _ = resolve(dict(source="results/values.csv", where=dict(claim="count"), column="value", decimals=0, thousands=True))
            finally:
                os.chdir(previous)
            self.assertEqual(rendered, "1,143")

    def test_claim_map_is_generated_from_objects_and_stages(self):
        from fmbuffer.paper.claim_map import render
        text = render(ROOT)
        self.assertEqual((ROOT / "docs/code_to_claim_map.md").read_text(), text)
        for item in json.loads((ROOT / "paper/objects.json").read_text()):
            self.assertIn(f"`{item['id']}`", text)

    def test_table_bindings_name_tables_that_a_task_writes(self):
        written = {Path(name).stem for task in load_tasks(ROOT).values() for name in task.outputs if name.startswith("paper_build/tables/")}
        bindings = json.loads((ROOT / "paper/number_bindings.json").read_text())
        objects = {binding["where"]["object"] for binding in bindings.values() if "object" in binding.get("where", {})}
        self.assertFalse(objects - written, sorted(objects - written))

    def test_strategy_table_and_figure_have_single_declared_producer(self):
        tasks = load_tasks(ROOT)
        table = "paper_build/tables/t_oos_strategies.tex"
        figure = "paper_build/figures/figF1_oos_paths.pdf"
        self.assertEqual(sum(table in task.outputs for task in tasks.values()), 1)
        self.assertEqual(sum(figure in task.outputs for task in tasks.values()), 1)
        self.assertIn("results/oos/original_estimates.csv", tasks["paper_tables_figures"].inputs)
