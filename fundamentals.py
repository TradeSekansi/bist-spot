"""BIST financial snapshots. Keep scanner requests outside the price scan lock."""
import logging
import math
import threading
import time
from datetime import datetime, timezone, timedelta

import httpx

TR = timezone(timedelta(hours=3))
SOURCE = "TradingView"
URL = "https://scanner.tradingview.com/turkey/scan"
# Field, Turkish caption, unit. No interpolated or annualized quarterly amounts.
GROUPS = {
    "Değerleme": [
        ("market_cap_basic", "Piyasa değeri", "TL"),
        ("price_earnings_ttm", "F/K", "x"),
        ("price_book_ratio", "PD/DD", "x"),
        ("price_sales_ratio", "PD/Satışlar", "x"),
        ("enterprise_value_ebitda_ttm", "FD/FAVÖK", "x"),
        ("dividends_yield_current", "Temettü verimi", "%"),
        ("book_value_per_share_fq", "Hisse başına defter değeri", "TL/hisse"),
    ],
    "Son 12 ay": [
        ("total_revenue_ttm", "Gelir", "TL"),
        ("net_income_ttm", "Net kâr", "TL"),
        ("ebitda_ttm", "FAVÖK", "TL"),
        ("earnings_per_share_diluted_ttm", "Seyreltilmiş hisse başına kâr", "TL/hisse"),
        ("cash_f_operating_activities_ttm", "İşletme nakit akışı", "TL"),
        ("capital_expenditures_ttm", "Yatırım harcamaları", "TL"),
        ("free_cash_flow_ttm", "Serbest nakit akışı", "TL"),
    ],
    "Son çeyrek": [
        ("total_revenue_fq", "Gelir", "TL"),
        ("total_revenue_yoy_growth_fq", "Gelir değişimi (yıllık)", "%"),
        ("gross_profit_fq", "Brüt kâr", "TL"),
        ("oper_income_fq", "Faaliyet kârı", "TL"),
        ("ebitda_fq", "FAVÖK", "TL"),
        ("net_income_fq", "Net kâr", "TL"),
        ("net_income_yoy_growth_fq", "Net kâr değişimi (yıllık)", "%"),
    ],
    "Bilanço": [
        ("total_assets_fq", "Toplam varlıklar", "TL"),
        ("total_liabilities_fq", "Yükümlülükler", "TL"),
        ("total_equity_fq", "Özkaynaklar", "TL"),
        ("total_debt_fq", "Finansal borç", "TL"),
        ("net_debt_fq", "Net borç", "TL"),
        ("cash_n_short_term_invest_fq", "Nakit ve kısa vadeli yatırımlar", "TL"),
    ],
    "Kârlılık ve finansal yapı": [
        ("return_on_equity", "Özkaynak kârlılığı", "%"),
        ("return_on_assets", "Aktif kârlılığı", "%"),
        ("net_margin", "Net kâr marjı", "%"),
        ("debt_to_equity", "Borç / özkaynak", "x"),
        ("current_ratio", "Cari oran", "x"),
        ("quick_ratio", "Asit test oranı", "x"),
    ],
    "Son mali yıl": [
        ("total_revenue_fy", "Gelir", "TL"),
        ("net_income_fy", "Net kâr", "TL"),
    ],
}
FIELDS = [k for group in GROUPS.values() for k, _, _ in group]
COLUMNS = ["currency", "fiscal_period_end_fq", "fiscal_period_end_fy", *FIELDS]
INDUSTRIAL = {"enterprise_value_ebitda_ttm", "ebitda_ttm", "ebitda_fq", "gross_profit_fq",
              "cash_n_short_term_invest_fq", "current_ratio", "quick_ratio", "net_debt_fq",
              "debt_to_equity", "price_sales_ratio"}
_lock = threading.Lock()
_cache = {}
_next = 0.0
_universe = frozenset()


def date_of(value):
    try:
        return datetime.fromtimestamp(value, timezone.utc).date()
    except (ValueError, TypeError, OSError, OverflowError):
        return None


def download(symbols):
    tickers = ["BIST:" + s for s in sorted(symbols)]
    res = httpx.post(URL, json={"symbols": {"tickers": tickers}, "columns": COLUMNS,
                               "range": [0, len(tickers)]}, timeout=10)
    res.raise_for_status()
    now = datetime.now(TR)
    result = {}
    for row in res.json()["data"]:
        code = row.get("s")
        values = row.get("d") or []
        if code not in tickers or len(values) != len(COLUMNS):
            continue
        raw = dict(zip(COLUMNS, values))
        quarter = date_of(raw["fiscal_period_end_fq"])
        year = date_of(raw["fiscal_period_end_fy"])
        if raw["currency"] != "TRY" or not quarter or quarter > now.date():
            continue
        if not year or year > quarter:
            year = None
        numbers = {k: v if type(v) in (int, float) and math.isfinite(v)
                   and (year or not k.endswith("_fy")) else None
                   for k, v in raw.items() if k in FIELDS}
        if any(v is not None for v in numbers.values()):
            result[code[5:]] = dict(symbol=code[5:], quarter=str(quarter),
                                     year=str(year) if year else None,
                                     fetched=now.isoformat(timespec="seconds"), values=numbers)
    return result


def snapshot(meta, symbols):
    global _next, _universe
    with _lock:
        if time.monotonic() >= _next or _universe != symbols:
            _universe = frozenset(symbols)
            for removed in _cache.keys() - symbols:
                del _cache[removed]
            try:
                fresh = download(symbols)
            except (httpx.HTTPError, KeyError, ValueError, TypeError, AttributeError) as exc:
                logging.warning("Temel veri alınamadı (%s)", type(exc).__name__)
                fresh = {}
            for symbol in symbols:
                old = _cache.get(symbol)
                new = fresh.get(symbol)
                if new and (not old or new["quarter"] >= old["quarter"]):
                    _cache[symbol] = dict(new, stale=False)
                elif old:
                    _cache[symbol] = dict(old, stale=True)
            _next = time.monotonic() + (1800 if len(fresh) >= 0.90 * len(symbols) else 120)
        data = _cache.get(meta["symbol"])
        if not data:
            return None
        coverage = sum(not v["stale"] for v in _cache.values())
    finance = meta["sector"] in ("Bankacılık", "Sigorta & Finans")
    excluded = INDUSTRIAL if finance or meta["sector"] == "Diğer" else set()
    if meta["sector"] in ("GYO", "Holding"):
        excluded = {"enterprise_value_ebitda_ttm", "price_sales_ratio"}
    groups = {}
    for title, fields in GROUPS.items():
        groups[title] = [{"key": k, "label": label, "value": data["values"][k], "unit": unit}
                         for k, label, unit in fields if k not in excluded]
    items = [item for group in groups.values() for item in group]
    return {**{k: v for k, v in data.items() if k != "values"}, "groups": groups,
            "source": SOURCE, "coverage": coverage, "universe": len(symbols), "finance": finance,
            "available": sum(item["value"] is not None for item in items), "total": len(items),
            "oldPeriod": (datetime.now(TR).date() - datetime.fromisoformat(data["quarter"]).date()).days > 150}


def summary(data):
    if not data or data["stale"] or data["oldPeriod"]:
        return "Güncel temel veri doğrulanamadı. Temel oran tahmin etme."
    lines = ["Farklı dönem veya para birimlerini birleştirme. Büyüme reel olarak doğrulanmadı.", f"TradingView, çeyrek sonu {data['quarter']}, mali yıl sonu {data['year']}. Eksik oranları tahmin etme."]
    for title, items in data["groups"].items():
        lines.append(title + " — " + ", ".join(
            f"{i['label']} {i['value']:.8g} {i['unit']}" for i in items if i["value"] is not None))
    return "\n".join(lines)
