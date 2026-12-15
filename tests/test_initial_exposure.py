"""Initial exposure: the execution delay keeps the first month in cash and rejects empty legs in later months."""
import unittest

import numpy as np
import pandas as pd

from fmbuffer.buffer.common import window
from fmbuffer.buffer.grid import score
from fmbuffer.momentum.strategies import scale_and_signal, simulate


class InitialExposure(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.raw = pd.DataFrame(rng.normal(0, .03, (30, 6)), index=pd.period_range("196307", periods=30, freq="M", name="month"))
        scale, signal = scale_and_signal(self.raw)
        self.ordinary = simulate(self.raw, scale, signal, 0)
        self.delayed = simulate(self.raw, scale, signal, 0, delay=1)

    def test_delayed_payoffs_equal_shifted_exposures_at_initialization(self):
        monthly, exposure, _, _ = self.delayed
        expected = self.ordinary[1].shift(1, fill_value=0)
        np.testing.assert_allclose(exposure, expected, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(monthly.gross_return, (expected*self.raw).sum(axis=1), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(monthly.one_way_turnover, .5*(expected-expected.shift(1, fill_value=0)).abs().sum(axis=1), rtol=1e-9, atol=1e-9)
        initial = monthly.loc[pd.Period("196408", freq="M")]
        self.assertEqual(initial.gross_return, 0)
        self.assertEqual(initial.one_way_turnover, 0)
        self.assertEqual(initial.long_positions, 0)
        selected = window(monthly, 196408, 196512, initial_cash_months=1)
        self.assertEqual(len(selected), 17)
        self.assertGreater(selected.iloc[1].long_positions, 0)
        rows, _, _ = score({0: self.delayed}, "delayed", [0], 196408, 196512, 10, initial_cash_months=1)
        self.assertEqual(rows[0]["months"], 17)

    def test_other_windows_and_later_empty_months_are_rejected(self):
        frame = self.delayed[0]
        with self.assertRaisesRegex(ValueError, "empty portfolio leg"):
            window(frame, 196408, 196512)
        for column, value in (("gross_return", .01), ("one_way_turnover", .01), ("long_positions", 1), ("eligible_factors", 1)):
            changed = frame.copy()
            changed.loc[pd.Period("196408", freq="M"), column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "empty portfolio leg"):
                window(changed, 196408, 196512, initial_cash_months=1)
        changed = frame.copy()
        changed.loc[pd.Period("196409", freq="M"), "long_positions"] = 0
        with self.assertRaisesRegex(ValueError, "empty portfolio leg"):
            window(changed, 196408, 196512, initial_cash_months=1)
        with self.assertRaisesRegex(ValueError, "one initial cash month"):
            window(frame, 196408, 196512, initial_cash_months=2)
