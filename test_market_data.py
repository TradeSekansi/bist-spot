from datetime import date, datetime
from unittest import TestCase
from unittest.mock import patch
import httpx
import pandas as pd
from fastapi.testclient import TestClient

import app
import market_data as md


class MarketTests(TestCase):
    def test_index(self):
        rows = [f"{m['symbol']}.E;Name;{idx};x;x;16/12/2026" for m in app._FALLBACK
                for idx in (["XU100", "XU030"] if m["bist30"] else ["XU100"])]
        def parse(lines):
            return md.constituents("\n".join(lines),app._FALLBACK,date(2026,12,16))
        members, stamp = parse(rows)
        self.assertEqual(stamp, "2026-12-16")
        self.assertEqual(len(members), 100)
        self.assertEqual(sum(m["bist30"] for m in members), 30)
        for lines in [rows[:-1], rows + rows[:1], [r.replace("16/12","17/12") for r in rows],
                      [r.replace('AKBNK.E;Name;XU030','NEWCO.E;Name;XU030') for r in rows]]:
            with self.assertRaises(ValueError):
                parse(lines)

    def test_timestamp(self):
        t = datetime(2026,4,6,14,tzinfo=md.TR).timestamp()
        for val in [t-1201, None, float('nan'), t+1]:
            self.assertIsNone(md.trade_time(val,t))
        self.assertEqual(md.trade_time(t*1000,t),t)
        df = pd.DataFrame([[10.,11.,9.,10.,300.]],index=[pd.Timestamp("2026-04-06")],
                          columns=["Open","High","Low","Close","Volume"])
        sess = app.get_session_state(datetime.fromtimestamp(t,md.TR))
        with patch("app.time.time",return_value=t):
            for delay, expected in [(0,True),(1200,True),(1201,False)]:
                _,_,applied,_ = app.merge_live_bar(df,dict(ts=t,tradeTs=t-delay,last=11),sess)
                self.assertEqual(applied,expected)

    def test_kap(self):
        self.assertEqual(app.classify_kap("Bedelsiz Sermaye Artırımı"),"Sermaye")
        self.assertEqual(app.classify_kap("Kâr Payı Dağıtımı"),"Temettü")

    @patch("market_data.httpx.get")
    def test_period(self, get):
        get.return_value.json.return_value = {"value":[
            {"itemCode":"1BL","itemDescTr":"TOPLAM VARLIKLAR","value2":"20","value3":"50"},
            {"itemCode":"2N","itemDescTr":"Özkaynaklar","value2":"12"}]}
        meta = {"symbol":"THYAO","sector":"Havacılık"}
        self.assertEqual(md.statement(meta,"2026-06-30")["total_assets_fq"],20)
        self.assertEqual(get.call_args.kwargs["params"]["exchange"],"TRY")
        with self.assertRaises(ValueError):
            md.statement(meta,"2026-06-29")
        with self.assertRaises(ValueError):
            md.statement({"symbol":"AKBNK","sector":"Bankacılık"},"2026-06-30")

    def test_stale(self):
        with patch.dict(md._cache,clear=True),patch("market_data.time.monotonic",side_effect=[1,5,6]):
            md.cached("x",lambda:[1],2)
            def offline():
                raise httpx.TimeoutException("offline")
            result = md.cached("x",offline,2)
            self.assertTrue(result["stale"])
            self.assertEqual(result["data"],[1])

    def test_endpoints(self):
        client = TestClient(app.app)
        with patch.dict(app.os.environ,APP_PIN="demo"):
            self.assertEqual(client.get("/api/company?symbol=THYAO&kind=splits").status_code,401)
        with patch.dict(app.os.environ,APP_PIN=""):
            self.assertEqual(client.get("/api/company?symbol=ABC&kind=compare").status_code,404)
            self.assertEqual(client.get("/api/company?symbol=THYAO&kind=other").status_code,422)
