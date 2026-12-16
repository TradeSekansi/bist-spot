from datetime import datetime
from unittest import TestCase
from unittest.mock import patch
import time

import httpx
import app
import universe as u


def row(code, kind="stock", spec="common"):
    values = dict(name=code, description="Yeni şirket", type=kind, typespecs=[spec],
                  time=time.time(), first_bar_time=time.time()-3600, close=12, change=1.5,
                  volume=80, last_bar_update_time=time.time(), update_mode="delayed_streaming_900")
    return dict(s="BIST:"+code, d=[values.get(k) for k in u.FIELDS])


class TestUniverse(TestCase):
    def setUp(self):
        for key, value in [("_quotes",{}),("_official",{}),("_updated",0),("_failed",False),("_history",{})]:
            p = patch.object(u,key,value)
            p.start()
            self.addCleanup(p.stop)

    @patch("universe.httpx.post")
    def test_new_listing(self, post):
        rows = [row("PAY"+str(i)) for i in range(500)]
        def fetch():
            post.return_value.json.return_value = dict(totalCount=len(rows),data=rows)
            u.refresh()
            return u.catalog([])
        self.assertEqual(len(fetch()),500)
        rows.extend([row("YENI"), row("FON","fund","etf"), row("ALTIN")])
        items=fetch()
        self.assertEqual(len(items),501)
        self.assertTrue(items["YENI"]["recent"])
        self.assertFalse(items["YENI"]["bist30"])
        with patch.object(app,"ensure_tv_stream_started"), patch.object(app,"BIST_SYMBOLS",[]), \
             patch.dict(app._BASE_CACHE,dfs={},phase=None), patch.object(app,"fetch_base_history",return_value=({},None,[])):
            scan = app.build_payload(force=1)
            item=next(s for s in scan["stocks"] if s["symbol"]=="YENI")
            self.assertTrue(item["limited"])
            self.assertEqual(item["badgeType"],"BEKLE")
            self.assertEqual(item["price"],12)
            self.assertEqual(scan["analyzed"],0)
        rows.clear()
        self.assertIn("YENI",fetch())
        self.assertTrue(u._failed)
        post.side_effect=httpx.TimeoutException("timeout")
        self.assertIn("YENI",fetch())

    def test_membership_and_duplicates(self):
        rows=[f"PAY{i}.E;Firma;XUTUM;;;16/12/2026" for i in range(501)]
        rows.extend(["PAY1.E;Firma;XHARZ;;;16/12/2026","PAY1.E;Firma;XBANK;;;16/12/2026"])
        u.set_official(u.official("\n".join(rows),"16/12/2026"))
        items=u.catalog([dict(symbol="PAY2",bist30=True)])
        self.assertEqual(len(items),501)
        self.assertTrue(items["PAY1"]["ipo"])
        self.assertEqual(items["PAY1"]["sector"],"Bankacılık")
        self.assertTrue(items["PAY2"]["bist100"])
        self.assertFalse(items["PAY2"]["ipo"])

    def test_no_old_intraday_data(self):
        today=datetime.now(u.TR).date()
        session=dict(today=today,isIntraday=True)
        q=dict(date=today,ts=time.time(),last=1,updated=time.time()-1201)
        self.assertIsNone(u.daily_quote(q,session))
        q["updated"]=time.time()-5
        self.assertTrue(u.daily_quote(q,session)["scanner"])
        session["isIntraday"]=False
        self.assertIsNone(u.daily_quote(q,session))
