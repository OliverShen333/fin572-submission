"""Original strategies against the unbuffered baseline: a held factor without a payoff contributes zero."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fmbuffer.momentum.strategies import cross_sectional_momentum, scale_and_signal, simulate  # noqa: E402
from fmbuffer.oos.original_strategies import returns  # noqa: E402


def panel(months=60, factors=8, seed=3):
    generator = np.random.default_rng(seed)
    index = pd.Index([196301 + 100*(month//12) + month % 12 for month in range(months)], name="yyyymm")
    values = pd.DataFrame(generator.normal(0, .02, (months, factors)), index=index, columns=[f"f{i}" for i in range(factors)])
    values.iloc[40, 2] = np.nan
    return values


class OriginalStrategies(unittest.TestCase):
    def test_standard_strategy_equals_unbuffered_baseline_gross_return(self):
        wide = panel()
        long = wide.reset_index().melt(id_vars="yyyymm", var_name="factor", value_name="standard_return")
        long["industry_neutral_return"] = long.standard_return
        industries = pd.DataFrame(dict(yyyymm=np.repeat(wide.index, 3), industry=list("abc")*len(wide), **{"return": 0.01}))
        result = returns(long, industries)
        scale, signal = scale_and_signal(wide)
        baseline = simulate(wide, scale, signal, 0)[0].gross_return
        pd.testing.assert_series_equal(result.standard, baseline, check_names=False, check_freq=False)

    def test_missing_payoff_is_not_reallocated(self):
        wide = panel()
        scale, signal = scale_and_signal(wide)
        month = wide.index[40]
        reallocated = cross_sectional_momentum(signal).loc[month]
        earns_zero = simulate(wide, scale, signal, 0)[0].gross_return.loc[month]
        self.assertNotAlmostEqual(reallocated, earns_zero, places=9)


if __name__ == "__main__":
    unittest.main()
