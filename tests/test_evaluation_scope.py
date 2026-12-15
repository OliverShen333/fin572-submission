"""The scope rules applied to broader extracts agree with the evaluation queries."""
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from fmbuffer.data import evaluation_scope as scope
from fmbuffer.factors import common

ROOT = Path(__file__).resolve().parents[1]


def day(year, month, number):
    return pd.Timestamp(year=year, month=month, day=number)


def history_fixture():
    return pd.DataFrame({
        "permno": [1, 1, 2, 3, 4, 5],
        "secinfostartdt": [day(1990, 1, 1), day(2010, 1, 1), day(2000, 1, 1), day(2000, 1, 1), day(2000, 1, 1), day(2026, 3, 1)],
        "secinfoenddt": [day(2009, 12, 31), None, day(2021, 12, 31), None, None, None],
        "securitytype": ["EQTY"]*3 + ["EQTY", "DEBT", "EQTY"],
        "securitysubtype": ["COM"]*3 + ["ETF", "COM", "COM"],
        "primaryexch": ["N", "N", "Q", "N", "N", "N"],
    })


def monthly_fixture():
    return pd.DataFrame({
        "permno": [1, 1, 1, 2, 3, 6],
        "mthcaldt": [day(2021, 12, 31), day(2022, 1, 31), day(2025, 12, 31), day(2022, 1, 31), day(2023, 1, 31), day(2023, 1, 31)],
        "mthret": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    })


class QueryBounds(unittest.TestCase):
    def test_window_matches_query_text(self):
        for name in ("ccm_links", "compustat_annual", "crsp_monthly", "security_history"):
            text = (ROOT / "config/wrds_queries" / f"evaluation_{name}.sql").read_text()
            dates = {tuple(map(int, match)) for match in re.findall(r"make_date\((\d+), (\d+), (\d+)\)", text)}
            self.assertEqual(dates, {(2022, 1, 1), (2026, 1, 1)}, name)
        self.assertEqual((scope.WINDOW_START.year, scope.WINDOW_END.year), (2022, 2026))

    def test_rules_match_query_text(self):
        annual = (ROOT / "config/wrds_queries/evaluation_compustat_annual.sql").read_text()
        self.assertIn("datafmt='STD' AND consol='C' AND popsrc='D'", annual)
        listing = (ROOT / "config/wrds_queries/evaluation_security_history.sql").read_text()
        for clause in ("securitytype = 'EQTY'", "securitysubtype = 'COM'", "primaryexch IN ('N','A','Q')"):
            self.assertIn(clause, listing)
        self.assertEqual(scope.EXCHANGES, ("N", "A", "Q"))


class Rules(unittest.TestCase):
    def test_security_list_needs_common_stock_on_major_exchange_in_window(self):
        listed = scope.security_list(history_fixture())
        self.assertEqual(sorted(listed), [1])

    def test_security_history_keeps_every_record_of_listed_securities_started_before_window_end(self):
        kept = scope.scope_security_history(history_fixture())
        self.assertEqual(kept[["permno", "secinfostartdt"]].values.tolist(),
                         [[1, day(1990, 1, 1)], [1, day(2010, 1, 1)]])

    def test_monthly_rows_need_window_and_listing(self):
        kept = scope.scope_crsp_monthly(monthly_fixture(), pd.Index([1]))
        self.assertEqual(kept["mthret"].tolist(), [0.2, 0.3])

    def test_annual_rows_need_window_and_standard_format(self):
        annual = pd.DataFrame({
            "datadate": [day(2021, 12, 31), day(2022, 1, 1), day(2025, 12, 31), day(2026, 1, 1), day(2023, 12, 31), day(2023, 12, 31), day(2023, 12, 31)],
            "datafmt": ["STD"]*4 + ["SUMM_STD", "STD", "STD"],
            "consol": ["C"]*5 + ["I", "C"], "popsrc": ["D"]*6 + ["I"],
        })
        self.assertEqual(scope.scope_compustat_annual(annual).index.tolist(), [1, 2])

    def test_links_must_overlap_window(self):
        links = pd.DataFrame({"linkdt": [None, day(2026, 1, 1), day(2020, 1, 1), day(2010, 1, 1), None],
                              "linkenddt": [day(2021, 12, 31), None, None, day(2022, 1, 1), None]})
        self.assertEqual(scope.scope_ccm_links(links).index.tolist(), [2, 3, 4])

    def test_rows_the_queries_return_are_all_kept(self):
        history = scope.scope_security_history(history_fixture())
        monthly = scope.scope_crsp_monthly(monthly_fixture(), scope.security_list(history_fixture()))
        again = scope.scope_crsp_monthly(monthly, scope.security_list(history))
        pd.testing.assert_frame_equal(scope.scope_security_history(history), history)
        pd.testing.assert_frame_equal(again, monthly)


class ReaderSide(unittest.TestCase):
    def test_broader_extracts_are_narrowed_on_read(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            history_fixture().to_csv(folder / "security_history.csv.gz", index=False)
            monthly_fixture().to_csv(folder / "crsp_monthly.csv.gz", index=False)
            pd.DataFrame({"datadate": [day(2021, 12, 31), day(2022, 12, 31)], "datafmt": ["STD"]*2, "consol": ["C"]*2,
                          "popsrc": ["D"]*2, "at": [1, 2]}).to_csv(folder / "compustat_annual.csv.gz", index=False)
            pd.DataFrame({"linkdt": [None, day(2026, 2, 1)], "linkenddt": [day(2021, 1, 1), None]}).to_csv(
                folder / "ccm_links.csv.gz", index=False)
            with patch.object(common, "EVALUATION_EXTRACTS", folder):
                self.assertEqual(common.read_evaluation_extract("crsp_monthly.csv.gz")["mthret"].tolist(), [0.2, 0.3])
                self.assertEqual(len(common.read_evaluation_extract("security_history.csv.gz")), 2)
                self.assertEqual(common.read_evaluation_extract("compustat_annual.csv.gz")["at"].tolist(), [2])
                self.assertEqual(len(common.read_evaluation_extract("ccm_links.csv.gz")), 0)


if __name__ == "__main__":
    unittest.main()
