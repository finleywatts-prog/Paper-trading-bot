"""
Smoke-test using synthetic price data so no network access is needed.
Generates a trending + mean-reverting price series that should trigger
at least a handful of entry/exit signals and verify the metrics pipeline.
"""

import os
import sys
import math
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.strategy import Strategy
from src.portfolio import Portfolio
from src.backtest_engine import BacktestEngine


# ---------------------------------------------------------------------------
# Minimal config mirror
# ---------------------------------------------------------------------------
CONFIG = {
    "tickers": ["FAKE"],
    "starting_capital": 10_000,
    "strategy": {
        "ema_period": 20,
        "rsi_period": 14,
        "rsi_entry_min": 40,
        "rsi_entry_max": 60,
        "rsi_overbought": 75,
        "stop_loss_pct": 0.03,
    },
    "position_sizing": {
        "risk_per_trade_pct": 0.01,
    },
    "backtest": {
        "start_date": "2022-01-01",
        "end_date": "2024-01-01",
    },
    "live_trading": {"poll_interval_seconds": 60},
}


def _make_price_series(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic OHLCV series with an upward drift and sinusoidal
    oscillation to create predictable crossover signals.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    # Trending component + oscillation + noise
    close = 100 * np.exp(0.0004 * t + 0.05 * np.sin(t / 30) + rng.normal(0, 0.01, n).cumsum())
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": close * (1 - rng.uniform(0, 0.005, n)),
            "High": close * (1 + rng.uniform(0, 0.01, n)),
            "Low": close * (1 - rng.uniform(0, 0.01, n)),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        },
        index=dates,
    )


class TestIndicators(unittest.TestCase):
    def setUp(self):
        self.strategy = Strategy(CONFIG)
        self.df = _make_price_series()

    def test_ema_length(self):
        ema = self.strategy.calculate_ema(self.df["Close"])
        self.assertEqual(len(ema), len(self.df))

    def test_rsi_range(self):
        rsi = self.strategy.calculate_rsi(self.df["Close"])
        valid = rsi.dropna()
        self.assertTrue((valid >= 0).all() and (valid <= 100).all())

    def test_indicators_add_columns(self):
        out = self.strategy.add_indicators(self.df)
        self.assertIn("EMA", out.columns)
        self.assertIn("RSI", out.columns)


class TestPortfolio(unittest.TestCase):
    def setUp(self):
        self.portfolio = Portfolio(CONFIG, trades_file="/tmp/test_trades.csv")

    def tearDown(self):
        if os.path.exists("/tmp/test_trades.csv"):
            os.remove("/tmp/test_trades.csv")

    def test_initial_state(self):
        self.assertEqual(self.portfolio.cash, 10_000)
        self.assertEqual(len(self.portfolio.positions), 0)

    def test_buy_reduces_cash(self):
        date = pd.Timestamp("2022-01-03")
        self.portfolio.buy("FAKE", 100.0, date, {"FAKE": 100.0})
        self.assertLess(self.portfolio.cash, 10_000)
        self.assertIn("FAKE", self.portfolio.positions)

    def test_sell_restores_cash(self):
        date = pd.Timestamp("2022-01-03")
        self.portfolio.buy("FAKE", 100.0, date, {"FAKE": 100.0})
        cash_after_buy = self.portfolio.cash
        self.portfolio.sell("FAKE", 110.0, pd.Timestamp("2022-01-10"), "TEST", {"FAKE": 110.0})
        self.assertGreater(self.portfolio.cash, cash_after_buy)
        self.assertNotIn("FAKE", self.portfolio.positions)

    def test_no_double_buy(self):
        date = pd.Timestamp("2022-01-03")
        result1 = self.portfolio.buy("FAKE", 100.0, date, {"FAKE": 100.0})
        result2 = self.portfolio.buy("FAKE", 100.0, date, {"FAKE": 100.0})
        self.assertTrue(result1)
        self.assertFalse(result2)

    def test_position_sizing(self):
        """Shares should reflect 1% risk / 3% stop-loss."""
        date = pd.Timestamp("2022-01-03")
        self.portfolio.buy("FAKE", 100.0, date, {"FAKE": 100.0})
        pos = self.portfolio.positions["FAKE"]
        expected_shares = (10_000 * 0.01) / (100.0 * 0.03)
        self.assertAlmostEqual(pos.shares, expected_shares, places=4)


class TestBacktestEngine(unittest.TestCase):
    def test_full_run_with_synthetic_data(self):
        """Replace DataFetcher with synthetic data and run the full engine."""
        from src.backtest_engine import BacktestEngine

        engine = BacktestEngine(CONFIG, trades_file="/tmp/full_test_trades.csv")

        # Inject synthetic data directly
        df = _make_price_series(500)
        data = {"FAKE": engine.strategy.add_indicators(df)}

        # Re-use the private loop logic by running through dates manually
        all_dates = sorted(df.index)
        for i, date in enumerate(all_dates):
            if i == 0:
                continue
            prev_date = all_dates[i - 1]
            if prev_date not in df.index:
                continue
            row = data["FAKE"].loc[date]
            prev_row = data["FAKE"].loc[prev_date]
            current_prices = {"FAKE": float(row["Close"])}

            if "FAKE" in engine.portfolio.positions:
                pos = engine.portfolio.positions["FAKE"]
                reason = engine.strategy.exit_signal(row, prev_row, pos.entry_price)
                if reason:
                    engine.portfolio.sell("FAKE", float(row["Close"]), date, reason, current_prices)

            if "FAKE" not in engine.portfolio.positions:
                if engine.strategy.entry_signal(row, prev_row):
                    engine.portfolio.buy("FAKE", float(row["Close"]), date, current_prices)

            engine.portfolio.record_equity(date, current_prices)

        # Verify equity history populated
        self.assertGreater(len(engine.portfolio.equity_history), 400)
        # At least one trade should have fired
        self.assertGreater(len(engine.portfolio.positions) + sum(1 for _ in open("/tmp/full_test_trades.csv")) - 1, 0)

        # Metrics must not crash
        engine._print_metrics()

        if os.path.exists("/tmp/full_test_trades.csv"):
            os.remove("/tmp/full_test_trades.csv")


if __name__ == "__main__":
    unittest.main(verbosity=2)
