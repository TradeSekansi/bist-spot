import time
import unittest
import numpy as np
import pandas as pd

import trend_channel


def _make_channel_df(n: int = 220, slope: float = 0.25, break_last: bool = False) -> pd.DataFrame:
    """Create a synthetic rising channel with clean swing highs/lows."""
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    base = 100.0 + slope * np.arange(n)
    # Periodic wave with period 24 so swing highs/lows (pivLen=8) are cleanly separated
    wave = 6.0 * np.sin(2.0 * np.pi * np.arange(n) / 24.0)
    close = base + wave
    open_ = close - 0.3
    high = close + 0.6
    low = close - 0.6
    if break_last:
        # Force a clear breakout above resistance on the last bar
        close[-1] = base[-1] + 12.0
        high[-1] = close[-1] + 0.5
        open_[-1] = base[-1] + 6.5
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": np.full(n, 1_000_000.0)},
        index=idx,
    )


class TestTrendChannel(unittest.TestCase):
    def test_short_df_returns_empty_safely(self):
        df = _make_channel_df(n=10)
        summary, chart = trend_channel.analyze_df(df)
        self.assertEqual(summary["badgeType"], "TC_BEKLE")
        self.assertIsNone(chart["res"])
        self.assertIsNone(chart["sup"])

    def test_detects_rising_lines_and_channel(self):
        df = _make_channel_df(n=220, slope=0.25, break_last=False)
        summary, chart = trend_channel.analyze_df(df, last_bar_confirmed=True, chart_bars=90)
        # Should detect at least one intact line and a rising channel
        self.assertTrue(summary["res"] is not None or summary["sup"] is not None)
        self.assertIsNotNone(summary["channel"])
        self.assertEqual(summary["channel"]["dir"], 1)
        self.assertTrue(summary["scans"]["upChannel"])
        self.assertTrue(summary["scans"]["strongLine"])

    def test_breakout_confirmed_vs_intraday_provisional(self):
        df = _make_channel_df(n=220, slope=0.25, break_last=True)
        # Confirmed last bar -> resistance broken
        s_conf, _ = trend_channel.analyze_df(df, last_bar_confirmed=True, chart_bars=90)
        # Provisional last bar -> live breakout warning without marking line permanently broken
        s_live, c_live = trend_channel.analyze_df(df, last_bar_confirmed=False, chart_bars=90)
        self.assertTrue(s_conf["scans"]["resBreak"] or s_conf["scans"]["chBreakout"])
        if c_live["res"] is not None:
            self.assertFalse(c_live["res"]["broken"])
        self.assertTrue(s_live["scans"]["resBreak"] or s_live["scans"]["chBreakout"])

    def test_performance_under_budget(self):
        df = _make_channel_df(n=260, slope=0.15)
        t0 = time.perf_counter()
        for _ in range(20):
            trend_channel.analyze_df(df, last_bar_confirmed=True, chart_bars=90)
        per_stock_ms = (time.perf_counter() - t0) / 20.0 * 1000.0
        self.assertLess(per_stock_ms, 25.0, f"Too slow: {per_stock_ms:.2f} ms/stock")


if __name__ == "__main__":
    unittest.main()
