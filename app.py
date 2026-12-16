import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

try:
    import borsapy as bp
except Exception:
    bp = None

BASE_DIR = Path(__file__).resolve().parent
TR_TZ = timezone(timedelta(hours=3))

# Güncel BIST 100 listesi (BIST 30 hisseleri bist30=True olarak işaretli)
BIST30_SET = {
    "AEFES", "AKBNK", "ASELS", "ASTOR", "BIMAS", "EKGYO", "ENKAI", "EREGL",
    "FROTO", "GARAN", "GUBRF", "ISCTR", "KCHOL", "KRDMD", "MGROS", "PETKM",
    "PGSUS", "SAHOL", "SASA", "SISE", "TAVHL", "TCELL", "THYAO", "TOASO",
    "TRALT", "TRMET", "TTKOM", "TUPRS", "VAKBN", "YKBNK",
}

_RAW_BIST100 = [
    ("AEFES", "Anadolu Efes", "Gıda & İçecek"),
    ("AGHOL", "AG Anadolu Grubu Holding", "Holding"),
    ("AHGAZ", "Ahlatcı Doğal Gaz", "Enerji"),
    ("AKBNK", "Akbank", "Bankacılık"),
    ("AKCNS", "Akçansa Çimento", "Çimento & İnşaat"),
    ("AKFYE", "Akfen Yenilenebilir Enerji", "Enerji"),
    ("AKSA", "Aksa Akrilik", "Kimya & Sanayi"),
    ("AKSEN", "Aksa Enerji", "Enerji"),
    ("ALARK", "Alarko Holding", "Holding"),
    ("ALBRK", "Albaraka Türk", "Bankacılık"),
    ("ALTNY", "Altınay Savunma", "Savunma & Teknoloji"),
    ("ANHYT", "Anadolu Hayat Emeklilik", "Sigorta & Finans"),
    ("ANSGR", "Anadolu Sigorta", "Sigorta & Finans"),
    ("ARCLK", "Arçelik", "Dayanıklı Tüketim"),
    ("ASELS", "Aselsan", "Savunma & Teknoloji"),
    ("ASTOR", "Astor Enerji", "Enerji"),
    ("AYGAZ", "Aygaz", "Enerji"),
    ("BERA", "Bera Holding", "Holding"),
    ("BIMAS", "BİM Mağazalar", "Perakende"),
    ("BINHO", "1000 Yatırımlar Holding", "Holding"),
    ("BRSAN", "Borusan Boru", "Demir-Çelik & Metal"),
    ("BRYAT", "Borusan Yatırım", "Holding"),
    ("BTCIM", "Batıçim Çimento", "Çimento & İnşaat"),
    ("CANTE", "Çan2 Termik", "Enerji"),
    ("CCOLA", "Coca-Cola İçecek", "Gıda & İçecek"),
    ("CIMSA", "Çimsa Çimento", "Çimento & İnşaat"),
    ("CVKMD", "CVK Maden", "Madencilik"),
    ("CWENE", "CW Enerji", "Enerji"),
    ("DOAS", "Doğuş Otomotiv", "Otomotiv"),
    ("DOHOL", "Doğan Holding", "Holding"),
    ("ECILC", "Eczacıbaşı İlaç", "Sağlık & İlaç"),
    ("ECZYT", "Eczacıbaşı Yatırım", "Holding"),
    ("EGEEN", "Ege Endüstri", "Otomotiv"),
    ("EGGUB", "Ege Gübre", "Kimya & Sanayi"),
    ("EKGYO", "Emlak Konut GYO", "GYO"),
    ("ENERY", "Enerya Enerji", "Enerji"),
    ("ENJSA", "Enerjisa Enerji", "Enerji"),
    ("ENKAI", "Enka İnşaat", "Çimento & İnşaat"),
    ("ENTRA", "IC Enterra Yenilenebilir", "Enerji"),
    ("EREGL", "Ereğli Demir Çelik", "Demir-Çelik & Metal"),
    ("EUREN", "Europen Endüstri", "Kimya & Sanayi"),
    ("FENER", "Fenerbahçe Futbol", "Spor & Medya"),
    ("FROTO", "Ford Otosan", "Otomotiv"),
    ("GARAN", "Garanti BBVA", "Bankacılık"),
    ("GLRMK", "Gülermak Ağır Sanayi", "Çimento & İnşaat"),
    ("GLYHO", "Global Yatırım Holding", "Holding"),
    ("GRSEL", "Gür-Sel Turizm", "Ulaştırma & Havacılık"),
    ("GUBRF", "Gübre Fabrikaları", "Kimya & Sanayi"),
    ("GWIND", "Galata Wind Enerji", "Enerji"),
    ("HALKB", "Halkbank", "Bankacılık"),
    ("HEKTS", "Hektaş", "Kimya & Sanayi"),
    ("ISCTR", "İş Bankası (C)", "Bankacılık"),
    ("ISDMR", "İskenderun Demir Çelik", "Demir-Çelik & Metal"),
    ("ISMEN", "İş Yatırım Menkul", "Sigorta & Finans"),
    ("KARSN", "Karsan Otomotiv", "Otomotiv"),
    ("KATMR", "Katmerciler Ekipman", "Otomotiv"),
    ("KCAER", "Kocaer Çelik", "Demir-Çelik & Metal"),
    ("KCHOL", "Koç Holding", "Holding"),
    ("KORDS", "Kordsa Teknik Tekstil", "Kimya & Sanayi"),
    ("KRDMD", "Kardemir (D)", "Demir-Çelik & Metal"),
    ("LMKDC", "Limak Doğu Anadolu Çimento", "Çimento & İnşaat"),
    ("MAVI", "Mavi Giyim", "Perakende"),
    ("MGROS", "Migros Ticaret", "Perakende"),
    ("MPARK", "MLP Sağlık (Medical Park)", "Sağlık & İlaç"),
    ("OBAMS", "Oba Makarnacılık", "Gıda & İçecek"),
    ("ODAS", "Odaş Elektrik", "Enerji"),
    ("OTKAR", "Otokar", "Otomotiv"),
    ("OYAKC", "Oyak Çimento", "Çimento & İnşaat"),
    ("PAHOL", "Pasifik Holding", "Holding"),
    ("PETKM", "Petkim", "Kimya & Sanayi"),
    ("PGSUS", "Pegasus Hava Taşımacılığı", "Ulaştırma & Havacılık"),
    ("RGYAS", "Rönesans Gayrimenkul", "GYO"),
    ("RYSAS", "Reysaş Lojistik", "Ulaştırma & Havacılık"),
    ("SAHOL", "Sabancı Holding", "Holding"),
    ("SASA", "Sasa Polyester", "Kimya & Sanayi"),
    ("SISE", "Şişecam", "Kimya & Sanayi"),
    ("SNGYO", "Sinpaş GYO", "GYO"),
    ("SOKM", "Şok Marketler", "Perakende"),
    ("TABGD", "TAB Gıda", "Gıda & İçecek"),
    ("TAVHL", "TAV Havalimanları", "Ulaştırma & Havacılık"),
    ("TCELL", "Turkcell", "Telekomünikasyon"),
    ("TCKRC", "Kıraç Galvaniz", "Demir-Çelik & Metal"),
    ("THYAO", "Türk Hava Yolları", "Ulaştırma & Havacılık"),
    ("TKFEN", "Tekfen Holding", "Holding"),
    ("TOASO", "Tofaş Oto Fabrika", "Otomotiv"),
    ("TRALT", "Türk Altın İşletmeleri", "Madencilik"),
    ("TRENJ", "TR Doğal Enerji", "Madencilik"),
    ("TRGYO", "Torunlar GYO", "GYO"),
    ("TRMET", "TR Anadolu Metal", "Madencilik"),
    ("TSKB", "TSKB", "Bankacılık"),
    ("TTKOM", "Türk Telekom", "Telekomünikasyon"),
    ("TTRAK", "Türk Traktör", "Otomotiv"),
    ("TUKAS", "Tukaş Gıda", "Gıda & İçecek"),
    ("TUPRS", "Tüpraş", "Enerji"),
    ("TURSG", "Türkiye Sigorta", "Sigorta & Finans"),
    ("ULKER", "Ülker Bisküvi", "Gıda & İçecek"),
    ("VAKBN", "VakıfBank", "Bankacılık"),
    ("VESTL", "Vestel Elektronik", "Dayanıklı Tüketim"),
    ("YKBNK", "Yapı Kredi Bankası", "Bankacılık"),
    ("ZOREN", "Zorlu Enerji", "Enerji"),
]

BIST_SYMBOLS = [
    {
        "symbol": sym,
        "ticker": f"{sym}.IS",
        "name": name,
        "sector": sector,
        "bist30": sym in BIST30_SET,
    }
    for sym, name, sector in _RAW_BIST100
]
SYMBOL_SET = {m["symbol"] for m in BIST_SYMBOLS}

BASE_CACHE_TTL = 900  # 15 dk geçmiş mum önbelleği
_BASE_CACHE: Dict[str, Any] = {"ts": 0.0, "stocks": [], "errors": []}
_BASE_LOCK = threading.Lock()

KAP_CACHE_TTL = 300  # 5 dk hisse bazlı KAP önbelleği
_KAP_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}

# Arka planda tek WebSocket üzerinden canlı TradingView fiyat akışı
_TV_LOCK = threading.Lock()
_TV_QUOTES: Dict[str, Dict[str, Any]] = {}
_TV_STATE: Dict[str, Any] = {
    "started": False,
    "authActive": False,
    "connected": False,
    "error": "",
    "lastQuoteAt": 0.0,
}

app = FastAPI(title="BIST Spot — Kişisel Tarama", docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1000)


class AiRequest(BaseModel):
    question: str
    symbol: Optional[str] = None


def _tv_stream_worker() -> None:
    if bp is None:
        _TV_STATE["error"] = "borsapy yüklü değil"
        return

    tv_session = os.getenv("TV_SESSION", "").strip()
    tv_sign = os.getenv("TV_SESSION_SIGN", "").strip()
    tv_user = os.getenv("TV_USERNAME", "").strip()
    tv_pass = os.getenv("TV_PASSWORD", "").strip()

    try:
        if tv_session and tv_sign:
            bp.set_tradingview_auth(session=tv_session, session_sign=tv_sign)
            _TV_STATE["authActive"] = True
        elif tv_user and tv_pass:
            bp.set_tradingview_auth(username=tv_user, password=tv_pass)
            _TV_STATE["authActive"] = True
    except Exception as exc:
        _TV_STATE["authActive"] = False
        _TV_STATE["error"] = f"Giriş hatası: {exc}"

    try:
        stream = bp.TradingViewStream()
        stream.connect()
        _TV_STATE["connected"] = True

        def on_quote(symbol: str, quote: Dict[str, Any]) -> None:
            sym = str(symbol).replace("BIST:", "").strip().upper()
            if not sym or not isinstance(quote, dict):
                return
            last = quote.get("last")
            if last is None:
                return
            with _TV_LOCK:
                _TV_QUOTES[sym] = {
                    "last": float(last),
                    "change_percent": float(quote["change_percent"]) if quote.get("change_percent") is not None else None,
                    "volume": float(quote["volume"]) if quote.get("volume") is not None else None,
                }
                _TV_STATE["lastQuoteAt"] = time.time()

        stream.on_any_quote(on_quote)
        for m in BIST_SYMBOLS:
            try:
                stream.subscribe(m["symbol"])
            except Exception:
                pass
            time.sleep(0.05)

        while True:
            time.sleep(30)
    except Exception as exc:
        _TV_STATE["connected"] = False
        if not _TV_STATE["error"]:
            _TV_STATE["error"] = f"Akış hatası: {exc}"


def ensure_tv_stream_started() -> None:
    if _TV_STATE["started"]:
        return
    _TV_STATE["started"] = True
    t = threading.Thread(target=_tv_stream_worker, daemon=True)
    t.start()


@app.on_event("startup")
def on_startup() -> None:
    ensure_tv_stream_started()


def check_pin(x_app_pin: Optional[str]) -> None:
    expected = os.getenv("APP_PIN", "").strip()
    if expected and (x_app_pin or "").strip() != expected:
        raise HTTPException(status_code=401, detail="Erişim şifresi hatalı.")


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def format_volume(v: float) -> str:
    if v >= 1_000_000_000:
        return f"{v / 1_000_000_000:.1f}B"
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}K"
    return str(int(v))


def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in needed):
        return pd.DataFrame()
    return df[needed].dropna().copy()


def analyze_symbol(meta: Dict[str, Any], df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    df = normalize_df(df)
    if len(df) < 25:
        return None

    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["RSI14"] = compute_rsi(df["Close"], 14)

    last = df.iloc[-1]
    prev = df.iloc[-2]

    price = float(last["Close"])
    prev_close = float(prev["Close"])
    change_pct = ((price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    prev20 = df.iloc[-21:-1] if len(df) >= 21 else df.iloc[:-1]
    resistance = float(prev20["High"].max())
    avg_vol20 = float(prev20["Volume"].mean()) if len(prev20) > 0 else 0.0
    last_vol = float(last["Volume"])
    rel_vol = (last_vol / avg_vol20) if avg_vol20 > 0 else 1.0

    recent10 = df.iloc[-10:]
    stop = float(recent10["Low"].min())
    if stop >= price:
        stop = price * 0.95
    stop_pct = ((stop - price) / price * 100.0) if price > 0 else 0.0

    recent60 = df.iloc[-60:]
    max_vol_row = recent60.loc[recent60["Volume"].idxmax()]
    poc = float((max_vol_row["High"] + max_vol_row["Low"] + max_vol_row["Close"]) / 3.0)

    ema50 = float(last["EMA50"])
    rsi = float(last["RSI14"])

    dist_to_res = ((resistance - price) / resistance * 100.0) if resistance > 0 else 0.0
    if price >= resistance:
        badge_type = "KIRILIM"
        badge_text = "AL Kırılım"
        reason = f"20G direnç kırılımı · Hacim {rel_vol:.2f}x"
    elif 0 < dist_to_res <= 3.5:
        badge_type = "ADAY"
        badge_text = f"Aday +{dist_to_res:.2f}%"
        reason = f"Direnç ₺{resistance:.2f} · Hacim {rel_vol:.2f}x"
    else:
        badge_type = "IZLE"
        badge_text = f"Direnç -{dist_to_res:.1f}%"
        reason = f"EMA50 ₺{ema50:.2f} · Hacim {rel_vol:.2f}x"

    tail = df.iloc[-90:]
    candles = []
    for idx, row in tail.iterrows():
        dt_str = idx.strftime("%d.%m") if hasattr(idx, "strftime") else str(idx)[:10]
        candles.append({
            "date": dt_str,
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(float(row["Volume"])),
            "ema50": round(float(row["EMA50"]), 2),
        })

    return {
        "symbol": meta["symbol"],
        "name": meta["name"],
        "sector": meta["sector"],
        "bist30": meta["bist30"],
        "price": round(price, 2),
        "changePct": round(change_pct, 2),
        "badgeType": badge_type,
        "badgeText": badge_text,
        "reason": reason,
        "relVol": round(rel_vol, 2),
        "stop": round(stop, 2),
        "stopPct": round(stop_pct, 2),
        "resistance": round(resistance, 2),
        "poc": round(poc, 2),
        "ema50": round(ema50, 2),
        "rsi": round(rsi, 1),
        "volumeText": format_volume(last_vol),
        "candles": candles,
    }


def fetch_base_history() -> Tuple[List[Dict[str, Any]], List[str]]:
    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    batch_size = 50

    for start in range(0, len(BIST_SYMBOLS), batch_size):
        chunk = BIST_SYMBOLS[start : start + batch_size]
        tickers = [m["ticker"] for m in chunk]
        raw = None
        try:
            raw = yf.download(
                tickers=tickers,
                period="6mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as exc:
            errors.append(f"Grup {start // batch_size + 1}: {exc}")

        for meta in chunk:
            t = meta["ticker"]
            sub_df = None
            try:
                if raw is not None and not raw.empty:
                    if isinstance(raw.columns, pd.MultiIndex) and t in raw.columns.get_level_values(0):
                        sub_df = raw[t]
                    elif len(tickers) == 1:
                        sub_df = raw
                item = analyze_symbol(meta, sub_df) if sub_df is not None else None
                if item:
                    results.append(item)
            except Exception as exc:
                errors.append(f"{meta['symbol']}: {exc}")

    return results, errors


def build_payload(force: int = 0) -> Dict[str, Any]:
    ensure_tv_stream_started()

    now = time.time()
    with _BASE_LOCK:
        if force or not _BASE_CACHE["stocks"] or (now - _BASE_CACHE["ts"]) >= BASE_CACHE_TTL:
            stocks, errors = fetch_base_history()
            if stocks:
                _BASE_CACHE["ts"] = now
                _BASE_CACHE["stocks"] = stocks
                _BASE_CACHE["errors"] = errors
        base_stocks = _BASE_CACHE["stocks"]
        errors = list(_BASE_CACHE["errors"])

    with _TV_LOCK:
        tv_quotes = dict(_TV_QUOTES)

    merged: List[Dict[str, Any]] = []
    tv_applied = 0
    for st in base_stocks:
        item = dict(st)
        q = tv_quotes.get(item["symbol"])
        if q and q.get("last"):
            tv_applied += 1
            live_price = round(float(q["last"]), 2)
            item["price"] = live_price
            if q.get("change_percent") is not None:
                item["changePct"] = round(float(q["change_percent"]), 2)
            if q.get("volume") is not None and q["volume"] > 0:
                item["volumeText"] = format_volume(float(q["volume"]))
            res = item["resistance"]
            dist_to_res = ((res - live_price) / res * 100.0) if res > 0 else 0.0
            if live_price >= res:
                item["badgeType"] = "KIRILIM"
                item["badgeText"] = "AL Kırılım"
            elif 0 < dist_to_res <= 3.5:
                item["badgeType"] = "ADAY"
                item["badgeText"] = f"Aday +{dist_to_res:.2f}%"
            else:
                item["badgeType"] = "IZLE"
                item["badgeText"] = f"Direnç -{dist_to_res:.1f}%"
        merged.append(item)

    priority = {"KIRILIM": 0, "ADAY": 1, "IZLE": 2}
    merged.sort(key=lambda x: (priority.get(x["badgeType"], 9), -x["changePct"]))

    up_count = sum(1 for r in merged if r["changePct"] >= 0)
    down_count = len(merged) - up_count
    pulse_pct = round((up_count / len(merged)) * 100) if merged else 0

    sector_map: Dict[str, List[float]] = {}
    for r in merged:
        sector_map.setdefault(r["sector"], []).append(r["changePct"])
    sectors = [
        {
            "name": sec,
            "pct": round(sum(vals) / len(vals), 2),
            "breadth": f"{sum(1 for v in vals if v >= 0)}/{len(vals)} ↑",
        }
        for sec, vals in sector_map.items()
    ]
    sectors.sort(key=lambda s: -s["pct"])

    if tv_applied > 0 and _TV_STATE["authActive"]:
        source_note = f"TradingView Canlı ({tv_applied}) · BIST {len(merged)}"
    elif tv_applied > 0:
        source_note = f"TradingView Akış ({tv_applied}) · BIST {len(merged)}"
    else:
        source_note = f"Yahoo Finance · BIST {len(merged)} hisse"

    now_tr = datetime.now(TR_TZ)
    return {
        "updatedAt": now_tr.strftime("%H:%M"),
        "updatedDate": now_tr.strftime("%d.%m.%Y"),
        "sourceNote": source_note,
        "stocks": merged,
        "pulse": {
            "pct": pulse_pct,
            "up": up_count,
            "down": down_count,
            "label": "Alıcı Ağırlıklı" if pulse_pct >= 60 else "Dengeli" if pulse_pct >= 40 else "Satıcı Ağırlıklı",
            "sectors": sectors,
        },
        "errors": errors,
    }


def classify_kap(title: str) -> str:
    low = title.lower()
    if any(k in low for k in ["iş ilişkisi", "sözleşme", "ihale", "sipariş", "anlaşma", "satış sözleşmesi"]):
        return "İş İlişkisi"
    if any(k in low for k in ["geri alım", "pay alım", "payların geri"]):
        return "Geri Alım"
    if any(k in low for k in ["finansal rapor", "bilanço", "faaliyet raporu", "sorumluluk beyanı", "gelir tablosu"]):
        return "Bilanço"
    if any(k in low for k in ["kar payı", "kâr payı", "temettü", "bedelsiz", "sermaye artır"]):
        return "Temettü"
    return "Genel"


def fetch_kap_for_symbol(symbol: str, limit: int = 12) -> List[Dict[str, Any]]:
    sym = symbol.strip().upper()
    now = time.time()
    cached = _KAP_CACHE.get(sym)
    if cached and (now - cached[0]) < KAP_CACHE_TTL:
        return cached[1]

    items: List[Dict[str, Any]] = []
    if bp is None:
        return items

    try:
        news = bp.Ticker(sym).news
        rows: List[Dict[str, Any]] = []
        if isinstance(news, pd.DataFrame) and not news.empty:
            rows = news.head(limit).to_dict(orient="records")
        elif isinstance(news, list):
            rows = [r for r in news[:limit] if isinstance(r, dict)]

        for row in rows:
            # Sütun adlarını esnek biçimde eşle
            norm = {str(k).strip().lower(): v for k, v in row.items()}
            title = str(
                norm.get("title")
                or norm.get("subject")
                or norm.get("headline")
                or norm.get("baslik")
                or norm.get("başlık")
                or norm.get("summary")
                or ""
            ).strip()
            if not title:
                continue
            dt_val = (
                norm.get("date")
                or norm.get("datetime")
                or norm.get("publishdate")
                or norm.get("tarih")
                or norm.get("time")
                or ""
            )
            dt_str = str(dt_val).strip()[:16] if dt_val is not None else ""
            url = str(norm.get("url") or norm.get("link") or "").strip()
            if not url.startswith("http"):
                url = "https://www.kap.org.tr/tr/bildirim-sorgu"
            items.append({
                "symbol": sym,
                "date": dt_str,
                "title": title,
                "category": classify_kap(title),
                "url": url,
            })
    except Exception:
        pass

    _KAP_CACHE[sym] = (now, items)
    return items


def call_gemini(prompt: str) -> Tuple[Optional[str], str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None, "NO_KEY"

    models = ["gemini-2.5-flash", "gemini-2.0-flash"]
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 600},
    }

    last_err = ""
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        try:
            resp = httpx.post(url, json=payload, timeout=20.0)
            if resp.status_code == 200:
                data = resp.json()
                cands = data.get("candidates") or []
                if cands:
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    text = "".join(p.get("text", "") for p in parts).strip()
                    if text:
                        return text, ""
            else:
                last_err = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)

    return None, last_err or "Gemini yanıt vermedi"


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.get("/manifest.json")
def serve_manifest() -> JSONResponse:
    return JSONResponse({
        "name": "BIST Spot",
        "short_name": "BIST Spot",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0a0d12",
        "theme_color": "#0a0d12",
        "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
    })


@app.get("/icon.svg")
def serve_icon() -> Response:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 180">'
        '<rect width="180" height="180" rx="40" fill="#0a0d12"/>'
        '<rect x="10" y="10" width="160" height="160" rx="32" fill="none" stroke="#dfc073" stroke-width="4" opacity="0.5"/>'
        '<polyline points="36,122 72,88 100,106 144,54" fill="none" stroke="#dfc073" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>'
        '<polyline points="118,54 144,54 144,80" fill="none" stroke="#dfc073" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/auth-status")
def auth_status() -> JSONResponse:
    return JSONResponse({"pinRequired": bool(os.getenv("APP_PIN", "").strip())})


@app.get("/api/status")
def api_status() -> JSONResponse:
    with _TV_LOCK:
        tv_count = len(_TV_QUOTES)
    return JSONResponse({
        "stocksCached": len(_BASE_CACHE["stocks"]),
        "tvAuthActive": _TV_STATE["authActive"],
        "tvConnected": _TV_STATE["connected"],
        "tvQuotes": tv_count,
        "geminiConfigured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "tvError": _TV_STATE["error"],
    })


@app.get("/api/scan")
def api_scan(
    force: int = Query(0, ge=0, le=1),
    x_app_pin: Optional[str] = Header(default=None),
) -> JSONResponse:
    check_pin(x_app_pin)
    return JSONResponse(build_payload(force=force))


@app.get("/api/kap")
def api_kap(
    symbol: str = Query("THYAO"),
    x_app_pin: Optional[str] = Header(default=None),
) -> JSONResponse:
    check_pin(x_app_pin)
    sym = symbol.strip().upper()
    items = fetch_kap_for_symbol(sym, limit=15)
    return JSONResponse({"symbol": sym, "items": items})


@app.post("/api/ai")
def api_ai(
    req: AiRequest,
    x_app_pin: Optional[str] = Header(default=None),
) -> JSONResponse:
    check_pin(x_app_pin)
    question = (req.question or "").strip()
    if not question:
        return JSONResponse({"answer": "Lütfen bir hisse veya soru yaz.", "mode": "local"})

    payload = build_payload(force=0)
    stocks = payload.get("stocks") or []

    # Soruda veya seçili parametrede hisse kodu bul
    target_sym = (req.symbol or "").strip().upper()
    q_up = question.upper()
    for s in stocks:
        if s["symbol"] in q_up:
            target_sym = s["symbol"]
            break

    target_stock = next((s for s in stocks if s["symbol"] == target_sym), None)

    # Bağlamı hazırla
    context_lines = [
        f"Tarih/Saat: {payload['updatedDate']} {payload['updatedAt']}",
        f"BIST 100 Tarama Nabzı: %{payload['pulse']['pct']} ({payload['pulse']['label']}, {payload['pulse']['up']} yükselen / {payload['pulse']['down']} düşen)",
    ]

    if target_stock:
        kap_items = fetch_kap_for_symbol(target_stock["symbol"], limit=3)
        kap_text = "\n".join([f"- [{k['date']}] {k['title']}" for k in kap_items]) if kap_items else "Son KAP bildirimi çekilemedi."
        context_lines.append(
            f"\nSeçili Hisse: {target_stock['symbol']} ({target_stock['name']} · {target_stock['sector']})\n"
            f"- Fiyat: ₺{target_stock['price']} ({target_stock['changePct']:+.2f}%)\n"
            f"- Durum: {target_stock['badgeText']} ({target_stock['reason']})\n"
            f"- 20G Direnç: ₺{target_stock['resistance']} | Teknik Stop: ₺{target_stock['stop']} ({target_stock['stopPct']:.2f}%)\n"
            f"- POC: ₺{target_stock['poc']} | EMA50: ₺{target_stock['ema50']} | RSI(14): {target_stock['rsi']}\n"
            f"- Hacim: {target_stock['volumeText']} ({target_stock['relVol']:.2f}x)\n"
            f"- Son KAP Başlıkları:\n{kap_text}"
        )
    else:
        breakouts = [s["symbol"] for s in stocks if s["badgeType"] == "KIRILIM"][:8]
        candidates = [s["symbol"] for s in stocks if s["badgeType"] == "ADAY"][:8]
        top_vol = [f"{s['symbol']} ({s['relVol']}x, {s['changePct']:+.2f}%)" for s in sorted(stocks, key=lambda x: -x["relVol"])[:6]]
        context_lines.append(
            f"- Kırılım hisseleri: {', '.join(breakouts) if breakouts else 'Yok'}\n"
            f"- Aday hisseler: {', '.join(candidates) if candidates else 'Yok'}\n"
            f"- En yüksek göreceli hacimler: {', '.join(top_vol)}"
        )

    prompt = (
        "Sen kişisel bir Borsa İstanbul (BIST) teknik tarama asistanısın. "
        "Sadece aşağıda verilen gerçek verilere dayanarak sade, anlaşılır ve kısa Türkçe yanıt ver (en fazla 6-8 satır, madde işaretli olabilir). "
        "Veride olmayan rakam uydurma. Kesin al/sat tavsiyesi verme; sonunda tek kısa cümleyle bilgilendirme amaçlı olduğunu belirt.\n\n"
        + "\n".join(context_lines)
        + f"\n\nKullanıcı sorusu: {question}"
    )

    ai_text, err = call_gemini(prompt)
    if ai_text:
        return JSONResponse({"answer": ai_text, "mode": "gemini"})

    # GEMINI_API_KEY yoksa veya hata olursa yerel özet dön
    if target_stock:
        fallback = (
            f"{target_stock['symbol']} ({target_stock['name']}) — Teknik Özet:\n"
            f"• Fiyat: ₺{target_stock['price']} ({target_stock['changePct']:+.2f}%)\n"
            f"• Durum: {target_stock['badgeText']} ({target_stock['reason']})\n"
            f"• Direnç: ₺{target_stock['resistance']} · Stop: ₺{target_stock['stop']} ({target_stock['stopPct']:.2f}%)\n"
            f"• EMA50: ₺{target_stock['ema50']} · RSI(14): {target_stock['rsi']} · Hacim: {target_stock['relVol']:.2f}x"
        )
    else:
        fallback = "Listeden bir hisse kodu yazabilir veya grafikteki 'YZ'ye Sor' düğmesine basabilirsin."

    if err == "NO_KEY":
        fallback += "\n\n(Not: Gerçek yapay zekâ yorumu için Render → Environment bölümüne GEMINI_API_KEY eklemen yeterli.)"
    elif err:
        fallback += f"\n\n(Not: Yapay zekâ bağlantısı geçici hata verdi: {err})"

    return JSONResponse({"answer": fallback, "mode": "local"})
