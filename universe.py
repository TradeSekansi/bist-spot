"""BIST pay kataloğu ve XU100 dışındaki hisseler için kademeli geçmiş."""
import csv
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from io import StringIO

import httpx
import yfinance as yf

from market_data import TR, number

URL = "https://scanner.tradingview.com/turkey/scan"
FIELDS = ["name","description","type","typespecs","close","change","volume",
          "time","first_bar_time","last_bar_update_time","update_mode","open","high","low"]
SECTORS = {"XBANK":"Bankacılık","XSGRT":"Sigorta & Finans","XHOLD":"Holding",
           "XGMYO":"GYO","XULAS":"Ulaştırma","XELKT":"Enerji","XGIDA":"Gıda",
           "XBLSM":"Bilişim","XKMYA":"Kimya","XTCRT":"Ticaret","XINSA":"İnşaat",
           "XTRZM":"Turizm","XMADN":"Madencilik","XTEKS":"Tekstil","XSPOR":"Spor",
           "XILTM":"İletişim","XUSIN":"Sanayi","XUHIZ":"Hizmet","XUMAL":"Mali"}
_official = {}
_quotes = {}
_pending = {}
_history = {}
_lock = threading.Lock()
_updated = 0
_failed = False


def official(text, date):
    groups = {}
    for row in csv.reader(StringIO(text), delimiter=";"):
        if len(row) < 6 or row[2] not in {"XUTUM", "XHARZ", *SECTORS}:
            continue
        code = row[0].removesuffix(".E")
        if re.fullmatch("[A-Z0-9]{3,10}", code) and row[5] == date:
            groups.setdefault(row[2], {})[code] = row[1]
    main = groups.get("XUTUM", {})
    if len(main) < 400:
        raise ValueError("Eksik XUTUM")
    ipo = groups.get("XHARZ", {})
    return {s: dict(symbol=s, ticker=s+".IS", name=name or s, bist30=False,
                    sector=next((v for k,v in SECTORS.items() if s in groups.get(k,{})), "Diğer"),
                    xutum=s in main, ipo=s in ipo) for s,name in {**main, **ipo}.items()}


def parse_quotes(payload, now):
    result = {}
    if payload["totalCount"] != len(payload["data"]):
        raise ValueError("Eksik tarayıcı yanıtı")
    for row in payload["data"]:
        v = dict(zip(FIELDS, row["d"], strict=True))
        s = v["name"]
        if not s or row["s"] != "BIST:"+s or not re.fullmatch("[A-Z0-9]{3,10}", s):
            continue
        if v["type"] != "stock" and "closedend" not in (v["typespecs"] or []):
            continue
        name = v["description"] or s
        if s in {"ALTIN", "DMLKT"} or re.search("certificat|sertifika", name, re.I):
            continue
        first = number(v["first_bar_time"])
        first_day = datetime.fromtimestamp(first,TR).date() if first and 0 < first <= now else None
        new = bool(first_day and (datetime.fromtimestamp(now,TR).date()-first_day).days < 90)
        t = number(v["time"])
        date = datetime.fromtimestamp(t,TR).date() if t else None
        price = number(v["close"])
        delay = re.search(r"delayed_streaming_(\d+)", v["update_mode"] or "")
        stamp = number(v["last_bar_update_time"])
        result[s] = dict(name=name, recent=new, first=str(first_day) if first_day else None, date=date, last=price if price and price>0 else None,
                         change_percent=number(v["change"]), volume=number(v["volume"]),
                         open=number(v["open"]), high=number(v["high"]), low=number(v["low"]),
                         updated=stamp, ts=now, delay=int(delay[1]) if delay else None)
    if len(result) < 400:
        raise ValueError("Yetersiz pay sayısı")
    return result


def set_official(rows):
    global _official
    _official = rows


def refresh():
    global _updated, _failed, _quotes
    try:
        response = httpx.post(URL, json={"columns":FIELDS,"range":[0,3000]}, timeout=12)
        response.raise_for_status()
        now = time.time()
        rows = parse_quotes(response.json(), now)
        if len(rows) < len(_quotes)*0.95:
            raise ValueError("Ani kapsam kaybı")
        # Tek bir eksik yanıtta payı katalogdan çıkarma.
        rows.update({s:q for s,q in _quotes.items() if s not in rows and now-q["ts"]<86400})
        _quotes, _updated, _failed = rows, now, False
    except Exception as exc:
        logging.warning("Pay listesi yenilenemedi: %s", type(exc).__name__)
        _failed = True


def catalog(core):
    official_rows, quotes = _official, _quotes
    items = dict(official_rows)
    for s, q in quotes.items():
        if s not in items:
            items[s] = dict(symbol=s, ticker=s+".IS", name=q["name"], sector="Diğer",
                            bist30=False, xutum=False, ipo=False)
    for m in core:
        s = m["symbol"]
        items[s] = dict(m, bist100=True, xutum=True, ipo=items.get(s,{}).get("ipo",False))
    return {s:dict(m, recent=quotes.get(s,{}).get("recent",False), firstBar=quotes.get(s,{}).get("first")) for s,m in items.items()}


def snapshot():
    with _lock:
        return _quotes, dict(_history), _updated, _failed


def load_history(meta, normalize):
    try:
        df = normalize(yf.Ticker(meta["ticker"]).history(period="6mo", interval="1d",
                                                        auto_adjust=True, timeout=10))
        return df if not df.empty else None
    except Exception:
        return None


_priority = ()
_revision = 0


def prioritize(symbols):
    global _priority
    _priority = tuple(dict.fromkeys(s for s in symbols if re.fullmatch("[A-Z0-9]{3,10}",s)))[:31]


def rank(meta, priority):
    code = meta["symbol"]
    if code in priority:
        return (0, priority.index(code))
    return (1 if meta.get("bist30") else 2 if meta.get("bist100") else 3 if meta.get("recent") else 4, code)


def history_worker(core, phase_for, normalize):
    """Bound concurrency; publish each completed symbol without waiting for a batch."""
    global _revision
    with ThreadPoolExecutor(max_workers=3) as pool:
        while True:
            try:
                _, (day, mode, ready) = phase_for(datetime.now(TR))
                key = (day, ready)
                members = catalog(core())
                members["XU100"] = dict(symbol="XU100", ticker="XU100.IS", bist100=True)
                priority = ("XU100",) + _priority
                with _lock:
                    for s in (set(_history) | set(_pending)) - members.keys():
                        _history.pop(s, None)
                        _pending.pop(s,None)
                batch = []
                for s, meta in sorted(members.items(), key=lambda pair: rank(pair[1], priority)):
                    previous, retry = _pending.get(s, (None,0))
                    if previous != key or retry < time.time():
                        batch.append(meta)
                    if len(batch) == 9:
                        break
                if not batch:
                    time.sleep(5)
                    continue
                jobs = {pool.submit(load_history,m,normalize):m for m in batch}
                for job in as_completed(jobs):
                    m = jobs[job]
                    s, df = m["symbol"], job.result()
                    valid = df is not None and (not ready or df.index[-1].date()==day)
                    ttl = (900 if m.get("bist100") else 21600) if valid else 300
                    with _lock:
                        if df is not None:
                            _history[s] = (key, df)
                        elif ready and s in _history:
                            _history[s] = (None, _history[s][1])
                        _pending[s] = (key, time.time()+ttl)
                        _revision += 1
                time.sleep(1)
            except Exception:
                logging.exception("Geçmiş yenileme hatası")
                time.sleep(30)


def revision():
    return _revision


def quotes_worker(refresh_index):
    while True:
        refresh()
        try:
            refresh_index()
        except Exception:
            logging.exception("Endeks listesi yenilenemedi")
        time.sleep(60)


def daily_quote(q, session):
    if not q or not q["last"] or q["date"] != session["today"] or not session["isIntraday"]:
        return None
    # Scanner time is a bar update time, not a transaction timestamp.
    stamp = q["updated"]
    if not stamp or not 0 <= time.time()-stamp <= 1200 or time.time()-q["ts"]>180:
        return None
    return dict(q, tradeTs=stamp, scanner=True)
