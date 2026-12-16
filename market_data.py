"""Small, bounded adapters for BIST membership, statement checks and events."""
import csv
import math
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from io import StringIO

import httpx

TR = timezone(timedelta(hours=3))
INDEX_URL = "https://www.borsaistanbul.com/datum/hisse_endeks_ds.csv"
STATEMENTS = "https://www.isyatirim.com.tr/_layouts/15/IsYatirim.Website/Common/Data.aspx/MaliTablo"


def constituents(text, fallback, today):
    groups = {"XU100": {}, "XU030": {}}
    dates = set()
    for row in csv.reader(StringIO(text), delimiter=";"):
        if len(row) < 6 or row[2] not in groups:
            continue
        sym = row[0].removesuffix(".E")
        if not re.fullmatch("[A-Z0-9]{3,10}", sym) or sym in groups[row[2]]:
            raise ValueError("Bileşen kodu geçersiz")
        groups[row[2]][sym] = row[1].strip()
        dates.add(datetime.strptime(row[5].strip(), "%d/%m/%Y").date())
    main, large = groups["XU100"], groups["XU030"]
    if len(main) != 100 or len(large) != 30 or not large.keys() <= main.keys():
        raise ValueError("Eksik veya tutarsız endeks")
    if len(dates) != 1 or not 0 <= (today - min(dates)).days <= 7:
        raise ValueError("Geçersiz endeks tarihi")
    known = {m["symbol"]: m for m in fallback}
    rows = []
    for code, name in sorted(main.items()):
        new = dict(symbol=code, ticker=code + ".IS", name=name or code, sector="Diğer")
        rows.append(dict(known.get(code, new), bist30=code in large))
    return rows, min(dates).isoformat()


def trade_time(raw, received):
    try:
        stamp = float(raw)
    except (TypeError, ValueError):
        return None
    if stamp > 1e12:
        stamp /= 1000
    if math.isfinite(stamp) and 0 <= received - stamp <= 1200:
        return stamp
    return None


_cache = OrderedDict()
_lock = threading.Lock()
_lanes = [threading.Lock() for _ in range(8)]


def cached(key, load, ttl):
    # Serialize duplicate requests. Never hold the scan lock during network I/O.
    with _lanes[hash(key) % len(_lanes)]:
        with _lock:
            entry = _cache.get(key)
            if entry and entry[0] > time.monotonic():
                _cache.move_to_end(key)
                return entry[1]
        try:
            value = load()
            out = dict(data=value, fetched=datetime.now(TR).isoformat(timespec="seconds"), stale=False)
        except Exception:
            ttl = 120
            out = dict(entry[1], stale=True) if entry else dict(data=None, stale=True, fetched=None)
        with _lock:
            _cache[key] = (time.monotonic() + ttl, out)
            if len(_cache) > 100:
                _cache.popitem(last=False)
        return out


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def events(ticker, kind):
    frame = getattr(ticker, kind)
    if frame is None or frame.empty:
        raise ValueError("Kayıt doğrulanamadı")
    result = []
    for dt, row in frame.head(15).iterrows():
        if kind == "calendar":
            result.append({k: str(row[k]) for k in ("StartDate", "EndDate", "Subject", "Period", "Year")})
        else:
            fields = ("Amount", "GrossRate") if kind == "dividends" else (
                "Capital", "RightsIssue", "BonusFromCapital", "BonusFromDividend")
            result.append(dict(date=dt.strftime("%d.%m.%Y"), **{k: number(row[k]) for k in fields}))
    return result


def statement(meta, period):
    """Compare stock balances only. Six/nine month flows are cumulative."""
    end = datetime.strptime(period, "%Y-%m-%d")
    if end.month not in (3, 6, 9, 12) or (end + timedelta(days=1)).day != 1:
        raise ValueError("Standart dışı dönem")
    symbol = meta["symbol"]
    bank = meta["sector"] == "Bankacılık"
    insurance = symbol in {"ANSGR", "TURSG", "ANHYT"}
    group = "UFRS" if bank else "UFRS_K" if insurance else "XI_29"
    params = dict(companyCode=symbol, exchange="TRY", financialGroup=group)
    for i in range(1, 5):
        params[f"year{i}"] = end.year
        params[f"period{i}"] = i * 3
    response = httpx.get(STATEMENTS, params=params, timeout=16)
    response.raise_for_status()
    items = {row["itemCode"]: row for row in response.json()["value"]}
    field = f"value{end.month // 3}"
    def read(code, label):
        item = items.get(code, {})
        name = item.get("itemDescTr", "").strip().lower().replace("\u0307", "").replace("ı", "i")
        return number(item.get(field)) if label.replace("ı", "i") in name else None
    assets = read("1Z", "aktif toplam") if bank or insurance else read("1BL", "toplam varlık")
    equity = read("2O", "özsermaye" if insurance else "özkaynak") if bank or insurance else read("2N", "özkaynak")
    if not assets or assets <= 0:
        raise ValueError("Bilanço eksik")
    return {"total_assets_fq": assets, "total_equity_fq": equity}


def comparison(meta, snapshot):
    key = (meta["symbol"], snapshot["quarter"])
    result = cached(key, lambda: statement(meta, snapshot["quarter"]), 21600)
    tv = {item["key"]: item for item in snapshot["groups"]["Bilanço"]}
    rows = []
    for k, other in (result["data"] or {}).items():
        current = tv[k]["value"]
        diff = None
        if current is not None and other not in (None, 0):
            diff = round((current - other) / abs(other) * 100, 3)
        rows.append(dict(label=tv[k]["label"], tv=current, investment=other, difference=diff))
    return dict(symbol=key[0], period=key[1], currency="TRY", rows=rows, fetched=result["fetched"],
                stale=result["stale"] or snapshot["stale"], tvFetched=snapshot["fetched"])
