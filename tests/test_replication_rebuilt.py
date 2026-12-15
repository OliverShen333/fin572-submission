"""Independent arithmetic and graph checks for reconstructed replication inputs."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fmbuffer.replication_rebuilt import contract, daily, industries, memberships, pack
from fmbuffer.replication_rebuilt.common import SHARDS, years
from fmbuffer.runner.contracts import load_tasks, plan, requirements


class Arithmetic(unittest.TestCase):
    def test_daily_missing_payoff_keeps_denominator(self):
        dates = [pd.Timestamp(year=2001, month=1, day=2)] * 7
        stocks = pd.DataFrame(dict(date=dates, permno=range(7), yyyymm=200101,
                                   dlyprevcap=[1., 1., 1., 1., 1., 1., 3.],
                                   dlyret=[.01, .02, .03, .04, .05, .06, np.nan]))
        member = pd.DataFrame(dict(permno=range(7), yyyymm=200101, std=[1, 2, 3, 4, 5, 6, 3], ind=[1, 2, 3, 4, 5, 6, 3]))
        result = daily.factor_returns(stocks, member, "booktomarket")
        expected = (.03 / 4 + .06 - .01 - .04) / 2
        self.assertAlmostEqual(result.factorret.iloc[0], expected)
        self.assertAlmostEqual(result.factorret_in.iloc[0], expected)
        size = daily.factor_returns(stocks, member, "size")
        self.assertAlmostEqual(size.factorret.iloc[0], (.01 + .02 + .03 / 4 - .04 - .05 - .06) / 3)

    def test_industry_missing_payoff_is_excluded(self):
        stocks = pd.DataFrame(dict(date=[pd.Timestamp(year=2001, month=1, day=2)] * 3, permno=[1, 2, 3], yyyymm=200101,
                                   dlyprevcap=[1., 3., -2.], dlyret=[.04, np.nan, .5]))
        classification = pd.DataFrame(dict(permno=[1, 2, 3], yyyymm=200101, industryid=1))
        self.assertAlmostEqual(daily.industry_returns(stocks, classification).mgindustryret.iloc[0], .04)

    def test_monthly_assignment_uses_following_calendar_month(self):
        cross = pd.DataFrame(dict(permno=range(12), formation_yyyymm=200012,
                                  formation_me=np.arange(12) + 1., exchange="N", industry=1,
                                  z=[0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]))
        result = memberships.assignments("ltrev", cross)
        self.assertEqual(set(result.yyyymm), {200101})
        self.assertEqual(set(result["std"]), {1, 2, 3, 4, 5, 6})

    def test_annual_assignment_is_expanded_by_holding_keys(self):
        cross = pd.DataFrame(dict(permno=range(12), formation_year=2000,
                                  formation_me=np.arange(12) + 1., exchange="N", industry=1,
                                  z=np.arange(12)))
        holding = pd.DataFrame(dict(permno=[1, 1], yyyymm=[200007, 200106], formation_year=2000))
        result = memberships.assignments("booktomarket", cross, holding)
        self.assertEqual(result.yyyymm.tolist(), [200007, 200106])

    def test_momentum_requires_calendar_lag_and_excludes_median_ties(self):
        rows = [(200011, 1, .1), (200011, 2, .2), (200011, 3, .3),
                (200012, 1, .04), (200012, 2, 9.), (200012, 3, .09),
                (200102, 1, .5), (200102, 2, .6), (200102, 3, .8)]
        frame = pd.DataFrame(rows, columns=["yyyymm", "industry", "ret"])
        result = industries.momentum(frame, "industry", "ret")
        self.assertAlmostEqual(result.loc[200012], .05)
        self.assertTrue(np.isnan(result.loc[200102]))

    def test_cluster_returns_use_current_cap_for_signal_and_payoff(self):
        rows = []
        labels = []
        for cluster, signal, payoff in ((0, -.1, .02), (1, .1, .07)):
            for stock in range(cluster * 12, (cluster + 1) * 12):
                rows.append(dict(permno=stock, yyyymm=200006, payoff_month=200007,
                                 me=2., primaryexch="A", retnm=payoff, mthret=signal))
                labels.append(dict(permno=stock, yyyymm=200006, ward25=cluster))
        # NYSE breakpoint securities are excluded from both clusters.
        rows.append(dict(permno=100, yyyymm=200006, payoff_month=200007, me=1., primaryexch="N", retnm=0., mthret=0.))
        result = pack.cluster_momentum(pd.DataFrame(rows), pd.DataFrame(labels), "small")
        self.assertAlmostEqual(result.ward25.iloc[0], .05)


class Contracts(unittest.TestCase):
    def test_all_inputs_have_one_compute_producer(self):
        tasks = load_tasks(ROOT)
        folder = "work/replication/rebuilt/inputs/"
        needed = set(contract.estimation.REBUILT_SUPPLIED)
        owners = {output.removeprefix(folder): task for task in tasks.values() for output in task.outputs if output.startswith(folder)}
        self.assertTrue(needed.issubset(owners))
        self.assertTrue(all(owners[name].kind == "compute" for name in needed))
        self.assertTrue(all("stata" not in requirements(owners[name]) for name in needed))

    def test_stata_switch_keeps_input_construction(self):
        tasks = load_tasks(ROOT)
        default = plan(tasks, list(tasks), False, False)
        self.assertNotIn("rebuilt_replication_inputs", default)
        self.assertNotIn("replication_simulation", default)
        selected = plan(tasks, ["rebuilt_replication_inputs", "replication_cells_rebuilt"], True, False, include_optional=True)
        self.assertIn("rebuilt_replication_inputs", selected)
        self.assertNotIn("rebuilt_monthly", selected)
        self.assertNotIn("replication_cells_rebuilt", selected)

    def test_year_partition_covers_sample_once(self):
        covered = [year for shard in range(SHARDS) for year in years(196307, 202112, shard)]
        self.assertEqual(sorted(covered), list(range(1963, 2022)))
        self.assertEqual(len(covered), len(set(covered)))


if __name__ == "__main__":
    unittest.main()
