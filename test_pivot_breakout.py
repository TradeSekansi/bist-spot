import unittest
import numpy as np
import pandas as pd

import pivot_breakout as pb


def _make_df(closes, highs=None, lows=None, opens=None, volumes=None):
    n = len(closes)
    c = np.array(closes, dtype=float)
    o = c.copy() if opens is None else np.array(opens, dtype=float)
    h = (np.maximum(o, c) * 1.01) if highs is None else np.array(highs, dtype=float)
    l = (np.minimum(o, c) * 0.99) if lows is None else np.array(lows, dtype=float)
    v = np.full(n, 1_000_000.0) if volumes is None else np.array(volumes, dtype=float)
    idx = pd.date_range("2025-01-01", periods=n, freq="B")
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=idx)


class PivotBreakoutTest(unittest.TestCase):
    def test_short_frame_returns_none(self):
        df = _make_df([100.0] * 30)
        summary, chart = pb.analyze_df(df)
        self.assertIsNone(summary)
        self.assertEqual(chart, {"zones": [], "markers": [], "trail": []})

    def test_bist_tick_schedule(self):
        self.assertEqual(pb.bist_tick_size(15.0), 0.01)
        self.assertEqual(pb.bist_tick_size(35.0), 0.02)
        self.assertEqual(pb.bist_tick_size(75.0), 0.05)
        self.assertEqual(pb.bist_tick_size(180.0), 0.10)
        self.assertEqual(pb.bist_tick_size(320.0), 0.25)
        self.assertEqual(pb.bist_tick_size(750.0), 0.50)
        self.assertEqual(pb.bist_tick_size(1200.0), 1.00)

    def test_strong_breakout_and_chandelier_stop(self):
        # Build a clean 120-bar range around 100 with two clear resistance pivots at 105,
        # followed by a high-volume strong close breakout at bar 110 and continuation.
        n = 120
        closes = np.full(n, 100.0)
        highs = np.full(n, 101.0)
        lows = np.full(n, 99.0)
        opens = np.full(n, 100.0)
        vols = np.full(n, 1_000_000.0)

        # Two resistance pivots at ~105.0 separated by >20 bars
        for p in (40, 70):
            highs[p] = 105.0
            closes[p] = 104.0
            highs[p - 1] = 103.0
            highs[p + 1] = 103.0

        # Strong breakout on bar 110 (age = 110 - 40 = 70 >= 20)
        opens[110] = 104.5
        lows[110] = 104.0
        highs[110] = 108.0
        closes[110] = 107.8  # CLV = 0.95 >= 0.60
        vols[110] = 2_500_000.0  # RVOL = 2.5 >= 1.2

        # Follow-through rally bars 111..119
        for k in range(111, n):
            base = 108.0 + (k - 110) * 1.2
            opens[k] = base - 0.3
            lows[k] = base - 0.6
            highs[k] = base + 0.8
            closes[k] = base + 0.5

        df = _make_df(closes, highs, lows, opens, vols)
        summary, chart = pb.analyze_df(df, last_bar_confirmed=True, chart_bars=90)
        self.assertIsNotNone(summary)
        self.assertEqual(summary["side"], 1)
        self.assertEqual(summary["badgeType"], "PB_AKTIF")
        self.assertTrue(summary["scans"]["activeLong"])
        self.assertIsNotNone(summary["entry"])
        self.assertIsNotNone(summary["stop"])
        self.assertGreater(summary["liveR"], 0.0)
        self.assertEqual(len(chart["trail"]), 90)
        self.assertTrue(any(m["type"] == "AL" for m in chart["markers"]))

    def test_unconfirmed_intraday_bar_preserves_confirmed_signal(self):
        n = 112
        closes = np.full(n, 100.0)
        highs = np.full(n, 101.0)
        lows = np.full(n, 99.0)
        opens = np.full(n, 100.0)
        vols = np.full(n, 1_000_000.0)
        for p in (40, 70):
            highs[p] = 105.0
            closes[p] = 104.0
        # Breakout on last bar (index 111)
        opens[111] = 104.5
        lows[111] = 104.0
        highs[111] = 108.0
        closes[111] = 107.8
        vols[111] = 2_500_000.0

        df = _make_df(closes, highs, lows, opens, vols)
        s_conf, _ = pb.analyze_df(df, last_bar_confirmed=True)
        s_live, _ = pb.analyze_df(df, last_bar_confirmed=False)
        self.assertEqual(s_conf["signal"], 1)
        self.assertEqual(s_live["signal"], 0)
        self.assertEqual(s_live["side"], 0)

    def test_scans_keys_complete(self):
        rng = np.random.default_rng(42)
        c = 100.0 + np.cumsum(rng.normal(0.1, 1.5, 160))
        df = _make_df(c)
        summary, _ = pb.analyze_df(df)
        self.assertIsNotNone(summary)
        expected = {"t0", "t1", "t2", "t3", "t5", "e01", "e02", "e03", "e04", "e05", "e06", "e07", "e10", "nearLong", "activeLong"}
        self.assertEqual(set(summary["scans"].keys()), expected)


if __name__ == "__main__":
    unittest.main()
