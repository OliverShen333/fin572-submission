"""Static and unit checks of the replication tasks that need neither Stata nor network access."""
import os
import re
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fmbuffer.replication import archive_strategies, authors_code, cells, contract, inputs, paper_comparison, stata, stock_level, tables  # noqa: E402
from fmbuffer.runner.contracts import load_tasks, plan, requirements  # noqa: E402


def program(extra=None):
    """A stand-in for the authors' program with the anchors of every block."""
    lines = [f"* line {number}" for number in range(1, 2501)]
    for _first, _last, anchors in authors_code.BLOCKS.values():
        for number, text in anchors:
            lines[number - 1] = f'use "~/folder/sub/{text}", clear'
    for number, text in (extra or {}).items():
        lines[number - 1] = text
    return authors_code.AuthorCode("\n".join(lines))


class Blocks(unittest.TestCase):
    def test_directories_are_removed_and_names_are_kept(self):
        text = 'use "~/Dropbox/a b/c/name.dta", clear\nsave "~/x/tsmom_means"\nuse "other.dta"'
        self.assertEqual(authors_code.strip_directories(text), 'use "name.dta", clear\nsave "tsmom_means"\nuse "other.dta"')

    def test_anchor_mismatch_is_refused(self):
        code = program()
        code.lines[8] = "something else"
        with self.assertRaises(ValueError):
            code.cut("clean_monthly")

    def test_unexpected_program_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "program.do"
            path.write_text("display 1\n")
            with self.assertRaises(ValueError):
                authors_code.AuthorCode.read(path)

    def test_every_block_is_cut_without_home_paths(self):
        code = program()
        for name in authors_code.BLOCKS:
            self.assertNotIn("~/", code.cut(name))


class DoFiles(unittest.TestCase):
    def test_monthly_records_regressions_after_the_first_table(self):
        code = program({100: "qui regress a b", 400: "qui regress y x", 500: "\tregress a b", 989: "corr a b c"})
        text = tables.monthly_do(code)
        self.assertNotIn("record 100", text)
        self.assertIn("qui regress y x\nrecord 400", text)
        self.assertIn("\tregress a b\nrecord 500", text)
        self.assertIn("corr a b c\nmatrix C=r(C)", text)
        self.assertLess(text.index("table_1.csv"), text.index("table_a3.csv"))
        self.assertTrue(text.rstrip().endswith('display "MONTHLY_COMPLETE"'))
        self.assertNotIn("~/", text)

    def test_rebuilt_industry_returns_replace_the_loop_over_classifications(self):
        code = program({378: 'qui merge 1:1 yyyymm using "~/x/fffactors.dta", nogenerate'})
        text = tables.monthly_do(code, "rebuilt")
        self.assertIn("local industryspec=1", text)
        self.assertIn("ff49_industry_momentum.dta", text)
        self.assertNotIn("ff49_industry_momentum.dta", tables.monthly_do(code, "archive"))
        self.assertNotIn("local industryspec=1", tables.monthly_do(code, "archive"))

    def test_bootstrap_sets_the_seed_and_selects_industries_or_factors(self):
        code = program()
        self.assertIn("local industry=1\n", tables.bootstrap_do(code, True, 7))
        self.assertIn("local industry=0\n", tables.bootstrap_do(code, False, 7))
        self.assertIn("set seed 7", tables.bootstrap_do(code, False, 7))

    def test_component_tables_number_their_models(self):
        code = program({1660: "estimates store regra3", 1661: "* Does PC factors matter", 1662: "estimates store regrb2"})
        text = tables.pc_table_do(code)
        self.assertIn("estimates store regra3\nlocal key=1010+3\nrecord `key'", text)
        self.assertIn("estimates store regrb2\nlocal key=1120+2\nrecord `key'", text)
        self.assertIn("local key=2010+3", text)
        self.assertIn('use "pcfactors_rolling2.dta"', text)

    def test_systematic_regressions_select_horizon_and_sets(self):
        code = program({2097: 'use "imoms.dta", clear', 2098: "estimates clear", 2100: "estimates store regra1", 2150: 'use "imoms.dta", clear'})
        self.assertIn("local lookback=60", tables.beta_do(code, 2))
        self.assertIn("forvalues iset=6/10", tables.beta_do(code, 3))
        self.assertNotIn('append using "imoms_industry.dta"', tables.beta_do(code, 3))
        self.assertIn("estimates store regra1\nlocal key=110+1\nrecord `key'", tables.beta_do(code, 1))
        self.assertIn("program define reghdfe", tables.beta_do(code, 0))

    def test_component_run_reads_clean_inputs_two_levels_up(self):
        code = program({1400: 'use "~/x/fmfactors_clean.dta", clear', 1410: 'use "~/x/fmfactors_daily_clean.dta", clear'})
        text = tables.pc_run_do(code)
        self.assertIn('use "@BASE@/fmfactors_clean.dta", clear', text)
        self.assertIn('use "@BASE@/fmfactors_daily_clean.dta", clear', text)
        self.assertTrue(text.startswith('adopath ++ "@BASE@/ado"'))
        self.assertTrue(text.rstrip().endswith('display "PC_COMPLETE"'))

    def test_file_names_become_absolute(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            text = ('adopath ++ "@BASE@/ado"\nuse "a.dta", clear\nmerge 1:1 id using "b.dta", nogen\nsave "c", replace\n'
                    'qui statsby _b, by(id) saving("e.dta", replace) nodots: regress y x\n'
                    'local x = "unchanged.dta"\nuse "@BASE@/inputs.dta", clear\nexport delimited using "d.csv", replace\n')
            (folder / "job").mkdir()
            tables.write_do(folder / "job" / "x.do", text, folder)
            written = (folder / "job" / "x.do").read_text()
        self.assertIn(f'use "{folder}/job/a.dta", clear', written)
        self.assertIn(f'using "{folder}/job/b.dta"', written)
        self.assertIn(f'save "{folder}/job/c", replace', written)
        self.assertIn(f'using "{folder}/job/d.csv"', written)
        self.assertIn(f'saving("{folder}/job/e.dta"', written)
        self.assertIn('"unchanged.dta"', written)
        self.assertIn(f'use "{folder}/inputs.dta"', written)
        self.assertNotIn("@BASE@", written)

    def test_stock_programs_name_files_through_the_folder_global(self):
        for name in ("stock_beta.do", "stock_bootstrap.do", "stock_tables.do"):
            text = (ROOT / "src/fmbuffer/replication/stata" / name).read_text()
            for number, line in enumerate(text.splitlines(), 1):
                if line.lstrip().startswith("*"):
                    continue
                for argument in re.findall(r"\b(?:use|save|using|do)\s+(\S+)", line):
                    if argument.endswith((".dta", ".csv", ".mata")) or argument.rstrip(",").endswith((".dta", ".csv", ".mata")):
                        self.assertTrue(argument.startswith("$folder/"), f"{name}:{number}: {argument}")

    def test_component_runs_cover_every_year_style_and_window_once(self):
        runs = [run for shard in range(tables.PC_SHARDS) for run in tables.pc_runs(shard)]
        self.assertEqual(len(runs), tables.PC_RUNS)
        self.assertEqual(len(set(runs)), tables.PC_RUNS)
        self.assertEqual({run[0] for run in runs}, set(range(1968, 2022)))
        self.assertEqual({run[1:] for run in runs}, {(1, 0), (1, 1), (2, 0), (2, 1)})

    def test_daily_components_keep_one_date_in_each_estimation_window(self):
        with tempfile.TemporaryDirectory() as folder:
            previous = Path.cwd()
            os.chdir(folder)
            try:
                stage = Path("work/replication/archive")
                stage.mkdir(parents=True)
                for shard in range(tables.PC_SHARDS):
                    sample = pd.DataFrame(dict(yyyymm=[200001 + shard], yyyymmdd=[stock_level.day_key(2000, 1, 3)], pc1=[0.1], style=[1], rolling=[0]))
                    sample.to_parquet(stage / f"pc_daily_shard_{shard}.parquet", index=False)
                tables.stage_pc_files(Path(folder), "archive", "daily", {(1, 0)})
                frame = pd.read_stata("daily_pc_factors1.dta")
            finally:
                os.chdir(previous)
        self.assertEqual(len(frame), tables.PC_SHARDS)
        self.assertEqual(frame.yyyymmdd.nunique(), 1)


class Stata(unittest.TestCase):
    def test_log_decides_success(self):
        stata.check_log("start\nDONE\n", "DONE")
        with self.assertRaises(RuntimeError):
            stata.check_log("start\nr(111);\nDONE\n", "DONE")
        with self.assertRaises(RuntimeError):
            stata.check_log("start\n", "DONE")

    def test_run_sends_the_program_and_globals_to_the_console(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            fake = folder / "fake-stata"
            fake.write_text('#!/bin/bash\ncat\necho FINISHED\n')
            fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
            (folder / "job.do").write_text("display 1\n")
            text = stata.run(folder / "job.do", "FINISHED", ["1", "2"], executable=str(fake), defined={"folder": folder})
            self.assertIn(f'do "{folder}/job.do" 1 2', text)
            self.assertIn(f'global folder "{folder}"', text)
            self.assertIn("exit, clear", text)

    def test_missing_installation_is_reported(self):
        environment = dict(os.environ, FMBUFFER_STATA="/nonexistent/stata")
        previous = os.environ.get("FMBUFFER_STATA")
        os.environ.update(environment)
        try:
            with self.assertRaises(stata.StataUnavailable):
                stata.locate()
        finally:
            if previous is None:
                del os.environ["FMBUFFER_STATA"]


def zip_file(path, rows, header="header"):
    body = "\n".join(",".join(str(value) for value in row) for row in rows)
    with ZipFile(path, "w") as archive:
        archive.writestr("data.csv", f"{header}\n,a,b\n{body}\n\nAnnual\n2000,1,2,3,4\n")


class FilledInputs(unittest.TestCase):
    def test_external_factors_take_size_from_the_three_factor_file(self):
        with tempfile.TemporaryDirectory() as folder:
            public = Path(folder)
            months = [199001, 199002, 202201]
            zip_file(public / "ff3_monthly_vintage.zip", [[m, 1.0, 2.0, 3.0, 0.5] for m in months])
            zip_file(public / "ff_sample_monthly.zip", [[m, 1.0, 9.0, 3.0, 4.0, 5.0, 0.5] for m in months])
            zip_file(public / "ff_momentum_monthly_vintage.zip", [[m, 7.0] for m in months])
            frame = inputs.external_factors(public, 202112)
        self.assertEqual(list(frame.index), [199001, 199002])
        self.assertEqual(frame.loc[199001, "smb"], 0.02)
        self.assertEqual(frame.loc[199001, "rmw"], 0.04)
        self.assertEqual(frame.loc[199001, "umd"], 0.07)

    def test_disagreeing_files_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            public = Path(folder)
            zip_file(public / "ff3_monthly_vintage.zip", [[199001, 1.0, 2.0, 3.0, 0.5]])
            zip_file(public / "ff_sample_monthly.zip", [[199001, 1.5, 9.0, 3.0, 4.0, 5.0, 0.5]])
            zip_file(public / "ff_momentum_monthly_vintage.zip", [[199001, 7.0]])
            with self.assertRaises(ValueError):
                inputs.external_factors(public, 202112)

    def test_q_factors_end_with_the_original_sample(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "q.csv"
            path.write_text("year,month,R_F,R_MKT,R_ME,R_IA,R_ROE\n2021,12,0,1,2,3,4\n2022,1,0,1,2,3,4\n")
            frame = inputs.q_factors(path, 202112)
        self.assertEqual(list(frame.index), [202112])
        self.assertAlmostEqual(frame.loc[202112, "r_roe"], 0.04)


class ArchiveStrategies(unittest.TestCase):
    PROGRAM = ('foreach var in drop_me {\n\tdrop if factorname=="`var\'"\n}\n'
               'foreach var in f00 {\n\tqui replace factorret = -factorret if factorname=="`var\'"\n}\n')

    def factors(self):
        rng = np.random.default_rng(1)
        months = pd.period_range(pd.Period(year=1963, month=7, freq="M"), periods=48)
        rows = []
        for name in [f"f{i:02}" for i in range(43)] + ["drop_me"]:
            for month in months:
                rows.append(dict(factorname=name, yyyymm=month.year * 100 + month.month, factorret=rng.normal(0, .02), factorret_in=rng.normal(0, .02)))
        return pd.DataFrame(rows)

    def test_exclusions_and_signs_follow_the_authors_program(self):
        factors = self.factors()
        panels = archive_strategies.factor_panels(self.PROGRAM, factors)
        self.assertEqual(panels["factorret"].shape[1], 43)
        self.assertNotIn("drop_me", panels["factorret"])
        month = pd.Period(year=1963, month=7, freq="M")
        original = factors[(factors.factorname == "f00") & (factors.yyyymm == 196307)].factorret.iloc[0]
        self.assertAlmostEqual(panels["factorret"].loc[month, "f00"], -original)
        original = factors[(factors.factorname == "f01") & (factors.yyyymm == 196307)].factorret.iloc[0]
        self.assertAlmostEqual(panels["factorret"].loc[month, "f01"], original)

    def test_a_factor_count_other_than_43_is_refused(self):
        with self.assertRaises(ValueError):
            archive_strategies.factor_panels(self.PROGRAM, self.factors().query("factorname != 'f05'"))

    def test_factor_momentum_is_long_winners_and_short_losers(self):
        panels = archive_strategies.factor_panels(self.PROGRAM, self.factors())
        strategy = archive_strategies.factor_momentum(panels["factorret"])
        self.assertTrue(strategy.index.min() > 196307)
        self.assertTrue(np.isfinite(strategy).all())

    def test_industry_momentum_uses_the_prior_month_against_the_median(self):
        rows = []
        for month, returns in ((196307, [0.0, 0.0, 0.0]), (196308, [0.03, 0.02, 0.01]), (196309, [0.10, 0.20, 0.30])):
            rows += [dict(yyyymm=month, industryid=i + 1, mgindustryret=value) for i, value in enumerate(returns)]
        result = archive_strategies.industry_momentum(pd.DataFrame(rows))
        self.assertAlmostEqual(result.loc[196309], 0.10 - 0.30)
        self.assertNotIn(196308, result.index)


class RebuiltInputs(unittest.TestCase):
    def test_monthly_factors_return_to_the_orientation_of_the_authors_file(self):
        with tempfile.TemporaryDirectory() as folder:
            previous = Path.cwd()
            os.chdir(folder)
            try:
                Path("raw/public").mkdir(parents=True)
                Path("raw/public/momentum_commands.do").write_text(
                    "foreach var in marketbeta {\n\tqui replace factorret = -factorret if factorname==\"`var'\"\n}\n")
                Path("work").mkdir()
                for part, month in (("training", 199001), ("validation", 202201)):
                    pd.DataFrame(dict(yyyymm=[month, month], factor=["marketbeta", "size"], standard_return=[0.1, 0.2],
                                      industry_neutral_return=[0.3, 0.4])).to_csv(f"work/rebuilt_{part}_panel.csv.gz", index=False)
                inputs.rebuilt_monthly(ROOT)
                frame = pd.read_stata("work/replication/rebuilt/inputs/fmfactors.dta")
            finally:
                os.chdir(previous)
        self.assertEqual(list(frame.yyyymm), [199001, 199001])
        self.assertEqual(list(frame.factorname), ["marketbeta", "size"])
        self.assertAlmostEqual(frame.factorret.iloc[0], -0.1)
        self.assertAlmostEqual(frame.factorret.iloc[1], 0.2)


class Cells(unittest.TestCase):
    def estimates(self):
        rows = []
        for line, dep, term, b, t, n, r2 in [
            (405, "imomL1H1p2", "_cons", 0.0036, 4.41, 700, 0.05),
            (405, "imomL1H1p2", "mktrf", 0.5, 8.0, 700, 0.05),
            (406, "imomL6H1p2", "_cons", 0.001, 1.0, 700, 0.01),
        ]:
            rows.append(dict(line=line, dep=dep, term=term, b=b, t=t, n=n, r2=r2))
        return pd.DataFrame(rows)

    def test_monthly_cells_use_the_line_and_the_strategy(self):
        register = pd.DataFrame([
            dict(table="2", strategy="1/1", panel="", model="mean", source_line="405", metric="alpha", published_value="0.36", tolerance="0.01"),
            dict(table="2", strategy="1/1", panel="", model="mean", source_line="405", metric="t_alpha", published_value="4.41", tolerance="0.05"),
            dict(table="2", strategy="1/1", panel="", model="mean", source_line="405", metric="beta_mktrf", published_value="0.5", tolerance="0.01"),
            dict(table="2", strategy="6/1", panel="", model="mean", source_line="406", metric="alpha", published_value="0.20", tolerance="0.01"),
        ])
        scored = cells.compare_cells(register, [(["2"], lambda r: cells.monthly_table(r, self.estimates(), None))])
        self.assertEqual(list(scored.within_tolerance), [True, True, True, False])
        self.assertAlmostEqual(scored.difference.iloc[3], -0.1)

    def test_factor_cells_use_the_leg_of_the_strategy(self):
        raw = pd.DataFrame({"factorname": ["size"], "alpha": [1.0], "t_alpha": [2.0], "alpha_in": [3.0], "t_in_alpha": [4.0]})
        register = pd.DataFrame([dict(table="1", strategy="size:factorret_in", metric="t_alpha", published_value="4.0", tolerance="0.05")])
        scored = cells.compare_cells(register, [(["1"], lambda r: cells.raw_table(r, raw))])
        self.assertEqual(float(scored.computed_value.iloc[0]), 4.0)

    def test_horizon_can_end_the_factor_strategy_name(self):
        estimates = self.estimates().iloc[[0]].assign(dep="fmomL1H1", line=777)
        register = pd.DataFrame([dict(table="A5", strategy="1/1", source_line="777", metric="alpha")])
        self.assertAlmostEqual(cells.monthly_table(register, estimates, None).iloc[0], 0.36)

    def test_component_cells_use_the_stored_model_number(self):
        estimates = pd.DataFrame([dict(line=1011, dep="y", term="_cons", b=0.0071, t=5.8, n=500, r2=0.1)])
        register = pd.DataFrame([dict(table="9", model="FF5", row="1-5", metric="alpha", published_value="0.71", tolerance="0.01")])
        scored = cells.compare_cells(register, [(["9"], lambda r: cells.pc_table(r, estimates))])
        self.assertTrue(bool(scored.within_tolerance.iloc[0]))

    def test_unseeded_standard_errors_are_judged_by_their_sampling_error(self):
        draws = {"Industries": pd.DataFrame(dict(bs=range(501), mom=np.linspace(0, 1, 501)))}
        register = pd.DataFrame([
            dict(table="11", model="Industries", spec="se", metric="total", published_value="0.20", tolerance="0.01"),
            dict(table="11", model="Industries", spec="value", metric="total", published_value="0.20", tolerance="0.01"),
        ])
        register = register.assign(panel="", variant="")
        scored = cells.compare_cells(register, [(["11"], lambda r: cells.bootstrap_table(r, draws))])
        scored = cells.classify(scored, draws)
        self.assertEqual(list(scored["class"]), ["U", "P"])
        self.assertTrue(np.isnan(scored.standard_error.iloc[1]))
        self.assertAlmostEqual(scored.standard_error.iloc[0], scored.computed_value.iloc[0] / np.sqrt(2 * 499))
        summary = cells.summarize(scored)
        self.assertEqual(int(summary.class_u_cells.iloc[0]), 1)
        self.assertEqual(int(summary.class_p_cells.iloc[0]), 1)

    def test_register_is_complete(self):
        register = pd.read_csv(ROOT / cells.REGISTER, keep_default_na=False, dtype=str)
        counts = register.table.value_counts().to_dict()
        fourteen = ("1", "2", "3", "4", "5", "6", "8", "9", "10", "A4", "A5", "A7", "A9", "A10")
        core = register.table.isin(fourteen) & ~((register.table == "A7") & register.panel.isin(("C", "D")))
        self.assertEqual(int(core.sum()), 966)
        self.assertEqual(counts["A7"], 176)
        self.assertEqual(counts["Fig_1"], 1)
        self.assertEqual(counts["Fig_2"], 8)
        self.assertEqual(len(register), 1380)
        self.assertTrue(register.published_value.map(lambda value: np.isfinite(float(value))).all())


class ManuscriptComparison(unittest.TestCase):
    def test_manuscript_precision_is_independent_of_historical_tolerance(self):
        cells_frame = pd.DataFrame(dict(table=["Fig_2", "Fig_2"], row=["3", "7"],
                                        computed_value=[0.11834, -0.63143], within_tolerance=[True, False]))
        fixtures = [
            dict(claim="Chart count", manuscript_value=2, source="cells", where={"table": "Fig_2"},
                 field="within_tolerance", method="count"),
            dict(claim="Chart t", manuscript_value=0.118, decimals=3, source="cells", where={"row": "3"},
                 field="computed_value"),
        ]
        result = paper_comparison.compare(fixtures, {"cells": cells_frame})
        self.assertEqual(result.within_manuscript_precision.tolist(), [False, True])
        self.assertEqual(result.difference.iloc[0], -1)
        with self.assertRaisesRegex(ValueError, "No generated rows"):
            paper_comparison.compare(fixtures, {"cells": cells_frame.iloc[0:0]})

    def test_qualitative_hac_claim_uses_interval_endpoints(self):
        fixture = dict(claim="Interval spans zero", manuscript_value=1, source="spanning", where={"target": "industry"},
                       method="zero_inside_hac_interval")
        frame = pd.DataFrame(dict(target=["industry"], ci95_low_monthly_pct_hac6=[-0.06],
                                  ci95_high_monthly_pct_hac6=[0.25]))
        result = paper_comparison.compare([fixture], {"spanning": frame})
        self.assertEqual(result.computed_value.iloc[0], 1)


class Contracts(unittest.TestCase):
    def test_stage_file_matches_the_code(self):
        tasks = load_tasks(ROOT)
        for source in ("archive", "rebuilt"):
            from fmbuffer.replication_rebuilt import contract as reconstructed
            specs = {**contract.blocks(source), **contract.manuscript_blocks()} if source == "archive" else reconstructed.blocks()
            for name, spec in specs.items():
                task = tasks[name]
                self.assertEqual(list(task.inputs), spec["inputs"], name)
                self.assertEqual(list(task.outputs), spec["outputs"], name)
                self.assertEqual(list(task.parents), spec["parents"], name)
                gate = tuple(spec["gate"]) if isinstance(spec["gate"], list) else spec["gate"]
                self.assertEqual((task.kind, task.entry, list(task.args), task.gate), (spec["kind"], spec["entry"], spec["args"], gate), name)

    def test_every_part_has_one_task(self):
        tasks = load_tasks(ROOT)
        for source in ("archive", "rebuilt"):
            used = sorted(task.args[1] for task in tasks.values() if task.entry == "fmbuffer.replication.tables" and task.args[0] == source and len(task.args) == 2)
            self.assertEqual(used, sorted(tables.PARTS))

    def test_stata_tasks_are_gated(self):
        tasks = load_tasks(ROOT)
        for task in tasks.values():
            if task.entry in ("fmbuffer.replication.tables", "fmbuffer.replication.assemble", "fmbuffer.replication.cells"):
                self.assertIn("stata", requirements(task), task.name)


def iso(year, month, day):
    return f"{year}-{month:02d}-{day:02d}"


class StockLevel(unittest.TestCase):
    def test_years_are_partitioned_and_files_are_located(self):
        covered = sorted(year for shard in range(stock_level.SHARDS) for year in stock_level.years(shard))
        self.assertEqual(covered, list(range(1963, 2022)))
        self.assertEqual(stock_level.daily_file(1963), "raw/wrds/base/crsp_daily_part_03.csv.gz")
        self.assertEqual(stock_level.daily_file(2005), "raw/wrds/extension/crsp_daily_part_45.csv.gz")

    def raw_months(self):
        rows = []
        for permno, month, ret, exchange, flag in [
            (1, iso(1990, 1, 31), "0.10", "N", "RW"), (1, iso(1990, 2, 28), "0.20", "N", "RW"), (1, iso(1990, 4, 30), "0.30", "N", "RW"),
            (2, iso(1990, 1, 31), "0.05", "X", "RW"), (3, iso(1990, 1, 31), "0.07", "Q", "RT"),
        ]:
            rows.append(dict(permno=str(permno), mthcaldt=month, mthret=ret, mthcap="100", primaryexch=exchange, securitytype="EQTY",
                             securitysubtype="COM", sharetype="NS", usincflg="Y", issuertype="CORP", conditionaltype=flag, tradingstatusflg="A"))
        return pd.DataFrame(rows)

    def test_monthly_panel_keeps_ordinary_stocks_and_lags_only_consecutive_months(self):
        panel = stock_level.monthly_panel([self.raw_months()])
        self.assertEqual(list(panel.permno.unique()), [1])
        self.assertEqual(list(panel.yyyymm), [199001, 199002, 199004])
        self.assertTrue(np.isnan(panel.Lret.iloc[0]))
        self.assertEqual(panel.Lret.iloc[1], 0.10)
        self.assertTrue(np.isnan(panel.Lret.iloc[2]))
        self.assertTrue((panel.exchcd == 1).all())

    def test_daily_returns_are_excess_of_the_risk_free_rate(self):
        frame = pd.DataFrame(dict(permno=[1, 1, 2], dlycaldt=[iso(1990, 1, 2), iso(1990, 1, 3), iso(1990, 1, 2)], dlyret=["0.01", "0.02", "0.03"]))
        membership = pd.DataFrame(dict(permno=[1], yyyymm=[199001]))
        factors = pd.DataFrame(dict(yyyymm=[199001, 199001], yyyymmdd=[stock_level.day_key(1990, 1, 2), stock_level.day_key(1990, 1, 3)], rf=[0.001, 0.002], mktrf=[0.0, 0.0]))
        out = stock_level.daily_returns(frame, membership, factors)
        self.assertEqual(list(out.permno), [1, 1])
        self.assertAlmostEqual(out.retrf.iloc[0], 0.009)
        self.assertNotIn("rf", out)

    def test_sample_end_is_enforced_on_daily_returns(self):
        frame = pd.DataFrame(dict(permno=[1], dlycaldt=[iso(2022, 1, 3)], dlyret=["0.01"]))
        with self.assertRaises(ValueError):
            stock_level.daily_returns(frame, pd.DataFrame(dict(permno=[1], yyyymm=[202201])), pd.DataFrame(dict(yyyymm=[202201], yyyymmdd=[stock_level.day_key(2022, 1, 3)], rf=[0.0])))

    def test_stock_comparison_uses_published_precision(self):
        register = pd.DataFrame(dict(item=["11", "11"], cell=["a", "b"], published_value=[1.23, 1.23], decimals=[2, 2]))
        scored = stock_level.compare_cells(register, {("11", "a"): 1.2349, ("11", "b"): 1.2351})
        self.assertEqual(list(scored.within_precision), [True, False])

    def test_stock_register_is_complete(self):
        register = pd.read_csv(ROOT / stock_level.REGISTER, dtype={"item": str})
        self.assertEqual(register.item.value_counts().to_dict(), {"A2": 48, "12": 40, "11": 12})

    def test_stage_file_matches_the_code(self):
        tasks = load_tasks(ROOT)
        for name, spec in contract.stock_blocks().items():
            task = tasks[name]
            self.assertEqual((list(task.inputs), list(task.outputs), list(task.parents)), (spec["inputs"], spec["outputs"], spec["parents"]), name)
            gate = tuple(spec["gate"]) if isinstance(spec["gate"], list) else spec["gate"]
            self.assertEqual((task.kind, task.entry, list(task.args), task.gate), (spec["kind"], spec["entry"], spec["args"], gate), name)

    def test_stock_tasks_are_omitted_unless_requested(self):
        tasks = load_tasks(ROOT)
        without = plan(tasks, ["stock_level"], skip_stata=False, stock_level=False)
        self.assertFalse(any(name.startswith("stock_") for name in without))
        selected = plan(tasks, ["stock_level"], skip_stata=False, stock_level=True)
        self.assertIn("stock_tables", selected)

    def test_stock_and_stata_switch_combinations(self):
        from fmbuffer.runner.contracts import requirements
        tasks = load_tasks(ROOT)
        licensed = {name for name, task in tasks.items() if task.entry.endswith("stock_level")
                    and task.args[0] in {"betas", "bootstrap", "tables", "cells"}}
        self.assertEqual(len(licensed), 20)
        for stock in (False, True):
            for skip in (False, True):
                selected = plan(tasks, tasks, skip_stata=skip, stock_level=stock)
                with self.subTest(stock=stock, skip=skip):
                    self.assertEqual(licensed.intersection(selected), licensed if stock and not skip else set())
                    if skip:
                        self.assertFalse(any("stata" in requirements(task) for task in selected.values()))
        selected = plan(tasks, ["stock_inputs_daily_a"], skip_stata=True, stock_level=True)
        self.assertIn("stock_inputs_daily_a", selected)

    def test_skip_stata_omits_every_stata_task(self):
        tasks = load_tasks(ROOT)
        selected = plan(tasks, ["replication_cells_archive"], skip_stata=True, stock_level=False)
        self.assertFalse([name for name in selected if name.startswith(("archive_", "original_tables", "replication_cells"))])


if __name__ == "__main__":
    unittest.main()
