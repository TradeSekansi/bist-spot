import unittest
from unittest.mock import patch
import httpx
import fundamentals as f

META = {"symbol": "THYAO", "sector": "Ulaştırma"}
BANK = {"symbol": "AKBNK", "sector": "Bankacılık"}
SYMBOLS = {"THYAO", "AKBNK"}


class FundamentalsTest(unittest.TestCase):
    def setUp(self):
        self.cache = patch.dict(f._cache, clear=True)
        self.cache.start()
        self.addCleanup(self.cache.stop)
        self.clock = patch.object(f, "_next", 0)
        self.clock.start()
        self.addCleanup(self.clock.stop)

    @patch("fundamentals.httpx.post")
    def test_mapping(self, post):
        row = ["TRY", 1703980800, 1703980800, 0, None, float("nan")] + [-3]*(len(f.FIELDS)-3)
        post.return_value.json.return_value = {"data": [
            {"s": "BIST:THYAO", "d": row}, {"s": "BIST:AKBNK", "d": row},
            {"s": "BIST:OTHER", "d": row}]}
        stock = f.snapshot(META, SYMBOLS)
        bank = f.snapshot(BANK, SYMBOLS)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(stock["coverage"], 2)
        self.assertEqual([x["value"] for x in stock["groups"]["Değerleme"][:4]], [0,None,None,-3])
        self.assertEqual(bank["total"], 25)
        self.assertEqual(stock["available"], 33)
        self.assertTrue(stock["oldPeriod"])

    @patch("fundamentals.download")
    def test_partial_and_outage(self, download):
        data = dict(symbol="THYAO", quarter="2025-12-31", year="2025-12-31",
                    fetched="2026-04-01", values=dict.fromkeys(f.FIELDS, 4))
        download.side_effect = [{"THYAO": data}, httpx.TimeoutException("offline")]
        self.assertIsNone(f.snapshot(BANK, SYMBOLS))
        self.assertFalse(f.snapshot(META, SYMBOLS)["stale"])
        f._next = 0
        old = f.snapshot(META, SYMBOLS)
        self.assertTrue(old["stale"])
        self.assertNotIn("F/K", f.summary(old))
