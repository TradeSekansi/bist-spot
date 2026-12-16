"""Run beside app.py with python test_close.py. No external calls."""
from datetime import datetime, timedelta
from unittest.mock import patch
import pandas as pd
import numpy as np

import app

class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls.instant

def run(date):
    day = datetime.fromisoformat(date).date()
    end = app.close_time(day)
    c = np.linspace(40, 99, 80)
    frame = pd.DataFrame(dict(Open=c, High=c+1, Low=c-1, Close=c, Volume=1000.),
                         index=pd.bdate_range(end=day, periods=80))
    frame.iloc[-2,1] = 100
    frame.iloc[-1] = [100,101,99,101,2000]
    a,b = [m['symbol'] for m in app.BIST_SYMBOLS]
    def download():
        return {a:frame.copy(), b:frame.copy()}, frame.Close.copy(), []
    with patch.object(app,'fetch_base_history',side_effect=download) as fetch:
        def scan(minutes, force=0):
            Clock.instant = end + timedelta(minutes=minutes)
            rows = app.build_payload(force)['stocks']
            return {r['symbol']:r for r in rows}
        assert scan(-5)[a]['badgeType']=='GECICI_KIRILIM'
        assert scan(1)[a]['closePending'] and fetch.call_count==2
        assert scan(19)[a]['rsDate']!=day.strftime('%d.%m.%Y')
        frame.iloc[-1]=[100,101,98,99,2100]
        row=scan(20)[a]
        assert not row['closePending'] and row['badgeType']!='KIRILIM'
        assert row['price']==99 and row['rsDate']==day.strftime('%d.%m.%Y')
        frame.iloc[-1]=[100,101,99,101,2000]
        fetch.side_effect=lambda:({a:frame.copy()},None,[])
        rows=scan(21,1)
        assert rows[a]['badgeType']=='KIRILIM' and rows[b]['closePending']
        fetch.side_effect=TimeoutError()
        row=scan(22,1)[a]
        assert row['closePending'] and not row['trapRisk'] and not row['volFilterPass']
        fetch.side_effect=lambda:({a:frame.iloc[:-1]},frame.Close,[])
        assert scan(24)[a]['closePending']
        fetch.side_effect=download
        assert scan(26)[a]['badgeType']=='KIRILIM'
        frame.iloc[-1,4]=1499
        row=scan(27,1)[a]
        assert row['trapRisk'] and not row['volFilterPass']
        frame.iloc[-1]=[99,100,98,100,2000]
        assert scan(28,1)[a]['gates']['resistance']=='fail'
        print(date, end.time(), 'OK')

with patch.object(app,'datetime',Clock), patch.object(app,'ensure_tv_stream_started'), patch.object(app,'BIST_SYMBOLS',app.BIST_SYMBOLS[:2]):
    run('2026-04-06')
    run('2026-10-28')
