"""Unit tests of the factor construction on small hand-checkable inputs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from fmbuffer.factors import annual_signals, common, compare, daily_signals, distress, mg20, monthly_signals, panel, portfolios, quality

ROOT = Path(__file__).resolve().parents[1]


def month(year, number):
    return pd.Period(year=year, month=number, freq="M")


def day(year, number, of):
    return pd.Timestamp(year=year, month=number, day=of)


def cross(values, exchange=None, industry=None, size=None):
    n = len(values)
    return pd.DataFrame({
        "permno": np.arange(n), "z": values, "formation_me": size if size is not None else np.arange(1, n + 1, dtype=float),
        "exchange": exchange if exchange is not None else ["N"]*n,
        "industry": industry if industry is not None else [1.0]*n,
    })


class EvaluationExtracts(unittest.TestCase):
    def test_fiscal_date_partitions_the_extract(self):
        with tempfile.TemporaryDirectory() as directory:
            history = pd.DataFrame({"datadate": [day(2021, 12, 31), day(2022, 1, 1)], "at": [1, 2]})
            continuation = pd.DataFrame({"datadate": [day(2021, 12, 31), day(2022, 1, 1), day(2023, 1, 1)],
                                         "at": [3, 4, 5]})
            continuation.to_csv(Path(directory) / "annual.csv.gz", index=False)
            with patch.object(common, "EVALUATION_EXTRACTS", Path(directory)):
                combined = common.splice_extract(history, "annual.csv.gz", "datadate", 202212, 202201,
                                                  parse_dates=["datadate"])
        self.assertEqual(combined["at"].tolist(), [1, 4])

    def test_open_effective_intervals_switch_at_the_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            start, stop = "linkdt", "linkenddt"
            history = pd.DataFrame({start: [pd.NaT, day(2022, 2, 1)], stop: [pd.NaT, pd.NaT], "lpermno": [1, 2]})
            continuation = pd.DataFrame({start: [pd.NaT, day(2020, 1, 1), day(2023, 1, 1)],
                                         stop: [pd.NaT, day(2021, 12, 31), pd.NaT], "lpermno": [3, 4, 5]})
            continuation.to_csv(Path(directory) / "links.csv.gz", index=False)
            with patch.object(common, "EVALUATION_EXTRACTS", Path(directory)):
                combined = common.splice_extract(history, "links.csv.gz", start, 202212, 202201, end_column=stop)
        self.assertEqual(combined.lpermno.tolist(), [1, 3])
        self.assertEqual(combined.loc[0, stop], day(2021, 12, 31))
        self.assertEqual(combined.loc[1, start], day(2022, 1, 1))
        self.assertTrue(pd.isna(combined.loc[1, stop]))


class Sorting(unittest.TestCase):
    def test_percentile_averages_at_integer_rank(self):
        self.assertEqual(common.percentiles([1, 2, 3, 4], [.5])[0], 2.5)
        self.assertEqual(common.percentiles([1, 2, 3, 4, 5], [.5])[0], 3)
        self.assertTrue(np.isnan(common.percentiles([np.nan], [.5])[0]))

    def test_bins_follow_nyse_breakpoints(self):
        z = np.arange(1., 11.)
        member = portfolios.memberships(cross(z, size=np.arange(10, 0, -1, dtype=float)), "booktomarket")
        self.assertEqual(list(member.signal_bin), [1, 1, 1, 2, 2, 2, 2, 3, 3, 3])
        self.assertEqual(list(member.size_bin), [2, 2, 2, 2, 2, 1, 1, 1, 1, 1])

    def test_discrete_signal_uses_values_as_bins(self):
        member = portfolios.memberships(cross([0., 1., 1., 0., 1., 0.]), "debtissuance")
        self.assertEqual(sorted(set(member.signal_bin)), [1., 3.])
        self.assertTrue((member.signal_bin == member.neutral_signal_bin).all())

    def test_neutral_signal_removes_industry_mean(self):
        z = np.array([1., 2., 3., 101., 102., 103.])
        member = portfolios.memberships(cross(z, industry=[1., 1., 1., 2., 2., 2.]), "booktomarket")
        self.assertEqual(list(member.neutral_signal_bin.iloc[:3]), list(member.neutral_signal_bin.iloc[3:]))
        self.assertNotEqual(list(member.signal_bin.iloc[:3]), list(member.signal_bin.iloc[3:]))

    def test_missing_industry_leaves_neutral_bin_missing(self):
        member = portfolios.memberships(cross(np.arange(1., 7.), industry=[1., 1., 1., np.nan, 1., 1.]), "booktomarket")
        self.assertTrue(np.isnan(member.neutral_signal_bin.iloc[3]))
        self.assertFalse(np.isnan(member.signal_bin.iloc[3]))

    def test_leg_returns_value_weights(self):
        rows = pd.DataFrame({
            "yyyymm": [200001]*8, "me": [1., 3., 2., 2., 1., 1., 4., 1.],
            "retnm": [.10, .20, .05, .01, .02, .04, .03, .07], "iretnm": [0.]*8,
            "size_bin": [1., 1., 2., 2., 1., 1., 2., 2.], "signal_bin": [3., 3., 3., 3., 1., 1., 1., 1.],
        })
        rows["neutral_size_bin"], rows["neutral_signal_bin"] = rows.size_bin, rows.signal_bin
        small_high = (1*.10 + 3*.20)/4
        big_high = (2*.05 + 2*.01)/4
        small_low = (1*.02 + 1*.04)/2
        big_low = (4*.03 + 1*.07)/5
        result = portfolios.leg_returns(rows, "booktomarket")
        self.assertAlmostEqual(result.factorret.iloc[0], (small_high + big_high - small_low - big_low)/2, places=12)
        self.assertAlmostEqual(result.factorret_in.iloc[0], result.factorret.iloc[0], places=12)


class Statistics(unittest.TestCase):
    def test_rolling_months_counts_calendar_months(self):
        index = pd.MultiIndex.from_tuples(
            [(1, month(2000, 1)), (1, month(2000, 2)), (1, month(2000, 5))], names=["permno", "month"])
        frame = pd.DataFrame({"x": [1., 2., 4.]}, index=index)
        result = daily_signals.rolling_months(frame, 3).x.tolist()
        self.assertEqual(result, [1., 3., 4.])

    def test_volatility_requires_daily_returns_in_formation_month(self):
        index = pd.MultiIndex.from_tuples([(1, month(2000, n)) for n in (4, 5, 6)], names=["permno", "month"])
        statistics = pd.DataFrame({"n": [6., np.nan, 6.], "ss": [.06, np.nan, .06],
                                   "nvar": [6., np.nan, 6.], "nonzero": [6., np.nan, 6.],
                                   "a": [0., np.nan, 0.], "an": [6., np.nan, 6.], "gkm": [0., 1., 0.]},
                                  index=index)
        with patch.object(daily_signals, "regression", return_value=(pd.Series(dtype=float), None)), \
                patch.object(daily_signals, "market_beta", return_value=pd.Series(dtype=float)):
            signals = daily_signals.signals(statistics, None, None)
        self.assertTrue(pd.isna(signals.sigma.iloc[1]))
        self.assertAlmostEqual(signals.sigma.iloc[2], np.sqrt(252*.12/11))
        self.assertEqual(signals.gkm_voldist.iloc[1], 1.)

    def test_regression_from_sufficient_statistics_matches_least_squares(self):
        rng = np.random.default_rng(1)
        n = 80
        x = rng.normal(size=(n, 2))
        y = x @ np.array([.5, -.2]) + rng.normal(scale=.1, size=n)
        names = ["a", "b"]
        data = pd.DataFrame(x, columns=names)
        data["y"] = y
        stats = {"n": float(n), "y": y.sum(), "yy": (y**2).sum()}
        for k in names:
            stats[k] = data[k].sum()
            stats[k + "_y"] = (data[k]*y).sum()
            for j in names:
                stats[k + "_" + j] = (data[k]*data[j]).sum()
        table = pd.DataFrame([stats], index=pd.MultiIndex.from_tuples([(1, month(2000, 1))], names=["permno", "month"]))
        volatility, slope = daily_signals.regression(table, names, 10, 3)
        design = np.column_stack([np.ones(n), x])
        coefficients, residual, *_ = np.linalg.lstsq(design, y, rcond=None)
        self.assertAlmostEqual(slope.iloc[0], coefficients[1:].sum(), places=10)
        self.assertAlmostEqual(volatility.iloc[0], np.sqrt(residual[0]/(n - 3)), places=10)

    def test_link_validity_uses_the_given_date(self):
        links = pd.DataFrame({"lpermno": [1], "gvkey": pd.array(["a"], dtype="string"),
                              "linkdt": [day(2000, 1, 1)], "linkenddt": [day(2000, 12, 31)]})
        dates = pd.DatetimeIndex([day(1999, 12, 31), day(2000, 6, 30), day(2001, 1, 31)])
        valid = common.link_valid([1, 1, 1], ["a", "a", "a"], dates, links)
        self.assertEqual(valid.tolist(), [False, True, False])


class Accounting(unittest.TestCase):
    def test_lags_use_exact_prior_formation_years(self):
        records = pd.DataFrame({
            "gvkey": pd.array(["a", "a", "a"], dtype="string"),
            "datadate": pd.DatetimeIndex([day(2000, 12, 31), day(2001, 12, 31), day(2003, 12, 31)]),
            "indfmt": "INDL", "curcd": "USD", "at": [10., 20., 40.], "lt": [1., 2., 4.], "seq": [5., 6., 7.],
            "ceq": np.nan, "pstk": 0., "pstkrv": 0., "pstkl": 0., "txditc": 0.,
        })
        for name in annual_signals.ACCOUNTING_FIELDS:
            if name not in records:
                records[name] = 1.0
        result = annual_signals.accounting_records(records).set_index("formation_year")
        self.assertEqual(result.loc[2002, "l1_at"], 10.)
        self.assertTrue(np.isnan(result.loc[2004, "l1_at"]))

    def test_missing_items_are_filled_with_zero_before_ratios(self):
        frame = pd.DataFrame({"txp": [np.nan], "invt": [np.nan], "dlc": [3.]})
        filled = annual_signals.zero_fill(frame)
        self.assertEqual(filled.txp.iloc[0], 0.)
        self.assertEqual(filled.invt.iloc[0], 0.)
        self.assertEqual(filled.dlc.iloc[0], 3.)

    def test_extension_extract_wins_when_both_hold_a_fiscal_year(self):
        rows = pd.DataFrame({
            "gvkey": pd.array(["a", "a"], dtype="string"), "datadate": pd.DatetimeIndex([day(2004, 12, 31)]*2),
            "indfmt": "INDL", "curcd": "USD", "at": [1., 2.],
        })
        self.assertEqual(annual_signals.latest_standard(rows)["at"].tolist(), [2.])

    def test_rank_z_is_standardized_within_year(self):
        value = pd.Series([1., 2., 3., 10., 20., 30.])
        year = pd.Series([1, 1, 1, 2, 2, 2])
        z = quality.rank_z(value, year)
        self.assertAlmostEqual(z.iloc[:3].mean(), 0)
        self.assertAlmostEqual(z.iloc[3:].std(), 1)


class Signals(unittest.TestCase):
    def test_long_reversal_compounds_the_window_ending_twelve_months_before(self):
        months = pd.period_range(month(2000, 1), periods=70, freq="M")
        returns = np.linspace(.001, .02, 70)
        frame = pd.DataFrame({"permno": 1, "month": months, "mthret": returns})
        result = monthly_signals.long_reversal(frame)
        target = month(2000, 1) + 59
        value = result.loc[result.month.eq(target), "ltrev"].iloc[0]
        window = returns[0:48]
        self.assertAlmostEqual(value, np.prod(1 + window) - 1, places=12)
        self.assertEqual(result.month.min(), month(2000, 1) + 59)

    def test_long_reversal_requires_consecutive_months(self):
        months = pd.period_range(month(2000, 1), periods=70, freq="M").delete(10)
        frame = pd.DataFrame({"permno": 1, "month": months, "mthret": .01})
        self.assertTrue(monthly_signals.long_reversal(frame).month.min() > month(2000, 1) + 60)

    def test_volume_distribution_ranks_recent_volume_among_fifty_sessions(self):
        sessions = 60
        dates = pd.bdate_range(day(2000, 1, 3), periods=sessions)
        work = pd.DataFrame({"permno": 1, "dlycaldt": dates, "dlyvol": np.arange(sessions, dtype=float)})
        work["session"] = np.arange(sessions)
        work["month"] = work.dlycaldt.dt.to_period("M")
        work["month_end"] = work.dlycaldt.eq(work.groupby("month").dlycaldt.transform("max"))
        result = daily_signals.volume_distribution(work, pd.Series(True, index=work.index))
        last = result.gkm.dropna()
        self.assertEqual(len(last), 1)
        window = np.arange(sessions - 50, sessions, dtype=float)
        event = window[-5:].mean()
        self.assertAlmostEqual(last.iloc[0], ((window < event).sum() + .5*(window == event).sum())/50)


class Comparison(unittest.TestCase):
    def test_difference_table_uses_reference_keys_and_tolerances(self):
        reference = pd.DataFrame({"factor": ["a", "b"], "mean": [1.0, 2.0]})
        rebuilt = pd.DataFrame({"factor": ["a", "b", "c"], "mean": [1.0 + 1e-12, 2.1, 5.0]})
        table = compare.difference_table(reference, rebuilt, ["factor"], ["mean"], {"atol": 1e-9, "rtol": 1e-9})
        self.assertEqual(table.factor.tolist(), ["a", "b"])
        self.assertEqual(table.within_tolerance.tolist(), [True, False])
        self.assertAlmostEqual(table.absolute_difference.iloc[1], .1)


class Panels(unittest.TestCase):
    def test_industry_lookup_defaults_to_last_group(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "codes.zip"
            text = " 1 Agric  Agriculture\n     0100-0199 Crops\n 2 Food  Food\n     2000-2099 Food\n"
            with ZipFile(path, "w") as archive:
                archive.writestr("codes.txt", text)
            lookup = common.industry49_lookup(path)
        self.assertEqual(lookup[150], 1)
        self.assertEqual(lookup[2010], 2)
        self.assertEqual(lookup[9000], 49)
        self.assertTrue(np.isnan(common.map_industry(pd.Series([0, 150]), lookup).iloc[0]))

    def test_do_file_flips_and_order(self):
        names = " ".join(f"f{i}" for i in range(43))
        text = f"foreach var in size booktomarket {names[:0]}" + " ".join(f"g{i}" for i in range(41)) + " {\n x\n}\n"
        text += "foreach var in a b {\n\tqui replace factorret = -factorret\n}\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "commands.do"
            path.write_text(text)
            flips, order = panel.read_do_file(path)
        self.assertEqual(flips, {"a", "b"})
        self.assertEqual(len(order), 43)

    def test_agreement_flags_and_pools(self):
        months = pd.period_range(pd.Period(year=1963, month=7, freq="M"), pd.Period(year=2021, month=12, freq="M"))
        keys = months.year*100 + months.month
        rng = np.random.default_rng(0)
        archive = pd.DataFrame({"yyyymm": keys, "factor": "a", "factorret": rng.normal(0, .03, len(keys))})
        archive["factorret_in"] = archive.factorret
        close = archive.copy()
        close["factorret"] += rng.normal(0, .002, len(keys))
        far = archive.copy()
        far["factor"] = "b"
        far["factorret"] = rng.normal(0, .03, len(keys))
        far["factorret_in"] = far.factorret
        both = pd.concat([archive, far])
        mine = pd.concat([close, far.assign(factor="b")])
        table = panel.agreement(mine, both, ["a", "b"], {"minimum_correlation": .95, "maximum_abs_gap_bps": 10.})
        self.assertEqual(table.set_index("factor").std_pass.to_dict(), {"a": True, "b": True})
        mine.loc[mine.factor.eq("b"), "factorret"] = rng.normal(0, .03, (mine.factor == "b").sum())
        table = panel.agreement(mine, both, ["a", "b"], {"minimum_correlation": .95, "maximum_abs_gap_bps": 10.})
        self.assertFalse(table.set_index("factor").std_pass["b"])
        pools = panel.pool_table(table, ["a"])
        self.assertEqual(pools.set_index("factor").pool37_prior.to_dict(), {"a": False, "b": True})
        self.assertTrue(pools.pool43.all())

    def test_signed_panel_covers_full_grid_and_flips_signs(self):
        series = pd.DataFrame({"yyyymm": [196307, 196308], "factor": ["a", "a"], "factorret": [.1, .2], "factorret_in": [.3, np.nan]})
        pools = pd.DataFrame({"factor": ["a", "b"], "pool43": True, "pool40": True, "pool37_neutral": False, "pool37_prior": True})
        result = panel.signed_panel(series, ["a", "b"], pools, {"a"}, 196307, 196309)
        self.assertEqual(len(result), 6)
        self.assertEqual(result.set_index(["yyyymm", "factor"]).standard_return.loc[(196307, "a")], -.1)
        self.assertTrue(result.loc[result.factor.eq("b"), "standard_return"].isna().all())

    def test_distress_inputs_use_lags_by_calendar_month(self):
        months = pd.period_range(month(2000, 1), periods=4, freq="M")
        history = pd.DataFrame({"permno": [1, 2, 1], "month": months[[0, 1, 3]], "nimta": [.01, .02, .05]})
        formation = history.iloc[[-1]]
        result = distress.trailing_average(history, formation, "nimta", 2, 2)
        weight = 2**(-2/3)
        self.assertAlmostEqual(result[0], (.05 + weight*.02)/(1 + weight))

    def test_mg20_formation_uses_preceding_calendar_month(self):
        panel = pd.DataFrame({"yyyymm": [200001]*3 + [200002]*3 + [200004]*3,
                              "industry": [1, 2, 3]*3,
                              "return": [.01, .02, .03, .09, .01, .03, -.01, .02, .03]})
        result = mg20.momentum(panel).set_index("yyyymm")["return"]
        self.assertAlmostEqual(result.loc[200002], -.06)
        self.assertTrue(np.isnan(result.loc[200004]))



if __name__ == "__main__":
    unittest.main()
