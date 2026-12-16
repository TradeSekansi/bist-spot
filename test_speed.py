import os
from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
import app
import universe


class SpeedTests(TestCase):
    def test_priority(self):
        candidates = [dict(symbol="ALT"),dict(symbol="CORE",bist100=True),
                      dict(symbol="TOP",bist30=True),dict(symbol="FAV")]
        ordered = sorted(candidates,key=lambda m: universe.rank(m,("FAV",)))
        self.assertEqual([m["symbol"] for m in ordered],["FAV","TOP","CORE","ALT"])

    def test_reuse(self):
        args = [dict(symbol="TEST"),object(),object(),None,
                dict(today="2026-12-16",code="INTRADAY"),None,False]
        with patch.dict(app._ANALYSIS,clear=True), patch.object(app,"analyze_symbol",return_value={"tvApplied":False}) as fn:
            app.analyze_cached(*args)
            app.analyze_cached(*args)
            self.assertEqual(fn.call_count,1)
            args[3]={"last":100}
            app.analyze_cached(*args)
            args[3]={"last":101}
            app.analyze_cached(*args)
            args[4]["code"]="POST_CLOSE"
            app.analyze_cached(*args)
            self.assertEqual(fn.call_count,4)

    def test_snapshot(self):
        c=TestClient(app.app)
        phase=app.scan_phase(app.datetime.now(app.TR_TZ))[1]
        data={"stocks":[{"symbol":"ABC"},{"symbol":"XYZ"}]}
        with patch.object(app,"_READY",(phase,data,{"ABC":[1],"XYZ":[2]})), patch.dict(os.environ,APP_PIN="test"), patch.object(universe,"_priority",()):
            self.assertEqual(c.get("/api/scan").status_code,401)
            r=c.get("/api/scan",headers={"X-App-Pin":"test","X-Priority":"XYZ,ABC"})
            self.assertIn("no-store",r.headers["cache-control"])
            self.assertFalse(r.json()["cacheAllowed"])
            self.assertEqual(r.json()["stocks"][1]["candles"],[2])
            self.assertNotIn("candles",data["stocks"][1])
            self.assertEqual(universe._priority,("XYZ","ABC"))
            with patch.object(app,"scan_phase",return_value=({},("later","POST_CLOSE",True))):
                self.assertEqual(c.get("/api/scan",headers={"X-App-Pin":"test"}).status_code,202)

    def test_matching_sessions(self):
        import pandas as pd
        dates = pd.date_range("2026-04-01",periods=6)
        st = pd.Series([100,101,102,110,120,125],index=dates)
        benchmark = pd.Series([100,102,None,105,110],index=dates[:5])
        rs, day = app.compute_relative_strength(st,benchmark,3)
        self.assertAlmostEqual(rs,10)
        self.assertEqual(day,"05.04.2026")
        self.assertEqual(app.compute_relative_strength(st,benchmark,4),(None,None))
