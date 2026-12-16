import logging
from fastapi.staticfiles import StaticFiles
import universe
import pivot_breakout
import trend_channel
import market_data as md
import fundamentals
import math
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
EPS = 1e-9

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

_FALLBACK = tuple(BIST_SYMBOLS)
_INDEX_DATE = None
_INDEX_NEXT = 0.0
_INDEX_FAILED = False


def refresh_index():
    """Called from the stream worker. Swap lists only after full validation."""
    global BIST_SYMBOLS, SYMBOL_SET, BIST30_SET, _INDEX_DATE, _INDEX_NEXT, _INDEX_FAILED
    if time.monotonic() < _INDEX_NEXT:
        return
    try:
        response = httpx.get(md.INDEX_URL, timeout=8, follow_redirects=True)
        response.raise_for_status()
        rows, date = md.constituents(response.content.decode("utf-8-sig", errors="replace"),
                                     _FALLBACK, datetime.now(TR_TZ).date())
        complete = universe.official(response.content.decode("utf-8-sig", errors="replace"),
                                     datetime.fromisoformat(date).strftime("%d/%m/%Y"))
        if not {m["symbol"] for m in rows} <= complete.keys():
            raise ValueError("XUTUM üyeleri eksik")
        if _INDEX_DATE and date < _INDEX_DATE:
            raise ValueError("Eski liste")
    except (httpx.HTTPError, ValueError):
        _INDEX_FAILED = True
        _INDEX_NEXT = time.monotonic() + 1800
        return
    symbols = {m["symbol"] for m in rows}
    with _BASE_LOCK:
        if symbols != SYMBOL_SET:
            _BASE_CACHE.update(phase=None, dfs={}, current=set())
        universe.set_official(complete)
        SYMBOL_SET = symbols
        BIST30_SET = {m["symbol"] for m in rows if m["bist30"]}
        BIST_SYMBOLS = rows
        _INDEX_DATE = date
        _INDEX_FAILED = False
    _INDEX_NEXT = time.monotonic() + 3600


BASE_CACHE_TTL = 900  # 15 dk geçmiş mum ve XU100 önbelleği
_BASE_CACHE: Dict[str, Any] = {
    "ts": 0.0,
    "dfs": {},          # symbol -> normalized DataFrame
    "xu100": None,      # normalized Series (Close indexed by date)
    "errors": [],
}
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

app = FastAPI(title="BIST Spot — Hibrit Tarama Motoru", docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=3)
app.mount("/assets", StaticFiles(directory=BASE_DIR / "assets"), name="assets")


class AiRequest(BaseModel):
    question: str
    symbol: Optional[str] = None


def safe_float(val: Any, digits: Optional[int] = None) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


# BIST 2026-2027 Resmî Tatil ve Yarım Gün (Arife / 28 Ekim) Takvimi
BIST_HOLIDAYS = {
    # 2026
    "2026-01-01", "2026-03-20", "2026-03-21", "2026-03-22",
    "2026-04-23", "2026-05-01", "2026-05-19",
    "2026-05-27", "2026-05-28", "2026-05-29", "2026-05-30",
    "2026-07-15", "2026-08-30", "2026-10-29",
    # 2027
    "2027-01-01", "2027-03-09", "2027-03-10", "2027-03-11",
    "2027-04-23", "2027-05-01", "2027-05-16", "2027-05-17",
    "2027-05-18", "2027-05-19", "2027-07-15", "2027-08-30", "2027-10-29",
}
BIST_HALF_DAYS = {
    "2026-03-19", "2026-05-26", "2026-10-28",
    "2027-03-08", "2027-05-15", "2027-10-28",
}


# Yahoo günlük mumlarında kesinleşme işareti yok. Gecikmeye karşı ek süre.
CLOSE_GRACE = timedelta(minutes=20)


def close_time(day):
    half = day.isoformat() in BIST_HALF_DAYS
    return datetime(day.year, day.month, day.day, 12 if half else 18,
                    45 if half else 15, tzinfo=TR_TZ)


def scan_phase(now):
    session = get_session_state(now)
    day = session["today"]
    if session["code"] in ("CLOSED", "PRE_OPEN"):
        day -= timedelta(days=1)
        while day.weekday() >= 5 or day.isoformat() in BIST_HOLIDAYS:
            day -= timedelta(days=1)
    ready = now >= close_time(day) + CLOSE_GRACE
    return session, (day, session["code"], ready)


def get_session_state(now_tr: Optional[datetime] = None) -> Dict[str, Any]:
    """BIST seans durumunu (Europe/Istanbul UTC+3 + resmî tatil / yarım gün) tespit eder."""
    now = now_tr or datetime.now(TR_TZ)
    d_str = now.strftime("%Y-%m-%d")
    wd = now.weekday()  # 0=Pzt .. 4=Cum, 5=Cmt, 6=Paz
    hm = now.hour * 60 + now.minute
    if wd >= 5:
        return {"code": "CLOSED", "isIntraday": False, "label": "Piyasa Kapalı (Hafta Sonu)", "today": now.date()}
    if d_str in BIST_HOLIDAYS:
        return {"code": "CLOSED", "isIntraday": False, "label": "Piyasa Kapalı (Resmî Tatil)", "today": now.date()}
    end = close_time(now.date())
    close_hm = end.hour * 60 + end.minute
    if 9 * 60 + 55 <= hm < close_hm:
        lbl = "Seans İçi · Yarım Gün (Geçici)" if d_str in BIST_HALF_DAYS else "Seans İçi (Geçici)"
        return {"code": "INTRADAY", "isIntraday": True, "label": lbl, "today": now.date()}
    if hm >= close_hm:
        return {"code": "POST_CLOSE", "isIntraday": False, "label": "Kapanış Sonrası", "today": now.date()}
    return {"code": "PRE_OPEN", "isIntraday": False, "label": "Seans Öncesi (Son Kapanış)", "today": now.date()}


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

    while True:
        try:
            stream = bp.TradingViewStream()
            stream.connect()
            _TV_STATE["connected"] = True
            _TV_STATE["error"] = ""

            def on_quote(symbol: str, quote: Dict[str, Any]) -> None:
                sym = str(symbol).replace("BIST:", "").strip().upper()
                if not sym or not isinstance(quote, dict):
                    return
                last = safe_float(quote.get("last"))
                if last is None or last <= 0:
                    return
                now_ts = time.time()
                trade_ts = md.trade_time(quote.get("timestamp"), now_ts)
                if trade_ts is None or sym not in SYMBOL_SET:
                    return
                with _TV_LOCK:
                    if _TV_QUOTES.get(sym, {}).get("tradeTs", 0) > trade_ts:
                        return
                    _TV_QUOTES[sym] = {
                        "last": last,
                        "open": safe_float(quote.get("open")),
                        "high": safe_float(quote.get("high")),
                        "low": safe_float(quote.get("low")),
                        "change_percent": safe_float(quote.get("change_percent")),
                        "volume": safe_float(quote.get("volume")),
                        "ts": now_ts, "tradeTs": trade_ts,
                    }
                    _TV_STATE["lastQuoteAt"] = now_ts

            stream.on_any_quote(on_quote)
            active = set()
            while True:
                desired = SYMBOL_SET.copy()
                for sym in active - desired:
                    stream.unsubscribe(sym)
                    active.remove(sym)
                    with _TV_LOCK:
                        _TV_QUOTES.pop(sym, None)
                for sym in sorted(desired - active):
                    try:
                        stream.subscribe(sym)
                        active.add(sym)
                    except Exception:
                        continue
                    time.sleep(0.05)
                time.sleep(30)
        except Exception as exc:
            _TV_STATE["connected"] = False
            _TV_STATE["error"] = f"Akış hatası: {exc}"
            time.sleep(15)


def ensure_tv_stream_started() -> None:
    if _TV_STATE["started"]:
        return
    _TV_STATE["started"] = True
    threading.Thread(target=universe.quotes_worker, args=(refresh_index,), daemon=True).start()
    threading.Thread(target=universe.history_worker, args=(lambda: BIST_SYMBOLS, scan_phase, normalize_df),
                     daemon=True).start()
    threading.Thread(target=scan_worker, daemon=True).start()
    t = threading.Thread(target=_tv_stream_worker, daemon=True)
    t.start()


@app.on_event("startup")
def on_startup() -> None:
    ensure_tv_stream_started()


def check_pin(x_app_pin: Optional[str]) -> None:
    expected = os.getenv("APP_PIN", "").strip()
    if expected and (x_app_pin or "").strip() != expected:
        raise HTTPException(status_code=401, detail="Erişim şifresi hatalı.")


def format_volume(v: Optional[float]) -> str:
    if v is None or not math.isfinite(v) or v < 0:
        return "—"
    if v >= 1_000_000_000:
        return f"{v / 1_000_000_000:.1f}B"
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}K"
    return str(int(v))


def normalize_df(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """OHLCV DataFrame'ini tarih sırasına dizer, tekrarları temizler ve bozuk satırları ayıklar."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in needed):
        return pd.DataFrame()
    out = df[needed].copy()
    for col in needed:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna()
    if out.empty:
        return pd.DataFrame()

    # Tarih indeksini normalize et (tzsiz gün bazlı)
    idx = pd.to_datetime(out.index, errors="coerce")
    valid_idx = ~idx.isna()
    out = out.loc[valid_idx].copy()
    idx = idx[valid_idx]
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()

    # Geçersiz OHLC / negatif hacim / sıfır fiyat ayıklama
    mask = (
        (out["Close"] > 0)
        & (out["Open"] > 0)
        & (out["High"] > 0)
        & (out["Low"] > 0)
        & (out["High"] + EPS >= out["Low"])
        & (out["Volume"] >= 0)
    )
    return out.loc[mask].copy()


def compute_wilder_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
    """Wilder yöntemi: ilk `period` değişim SMA ile başlatılır, ardından Wilder düzleştirmesi uygulanır."""
    n = len(closes)
    result = np.full(n, np.nan, dtype=float)
    if n <= period:
        return pd.Series(result, index=closes.index)

    vals = closes.to_numpy(dtype=float)
    diffs = np.diff(vals)
    gains = np.where(diffs > 0.0, diffs, 0.0)
    losses = np.where(diffs < 0.0, -diffs, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    def _rsi_val(ag: float, al: float) -> float:
        if al <= 0.0 and ag > 0.0:
            return 100.0
        if ag <= 0.0 and al > 0.0:
            return 0.0
        if ag <= 0.0 and al <= 0.0:
            return 50.0
        rs = ag / al
        return 100.0 - (100.0 / (1.0 + rs))

    result[period] = _rsi_val(avg_gain, avg_loss)
    for i in range(period + 1, n):
        g = gains[i - 1]
        l = losses[i - 1]
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
        result[i] = _rsi_val(avg_gain, avg_loss)

    return pd.Series(result, index=closes.index)


def compute_true_range_and_atr(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series]:
    """True Range ve Wilder SMA-başlangıçlı ATR(14) serilerini döndürür."""
    n = len(df)
    tr_vals = np.full(n, np.nan, dtype=float)
    atr_vals = np.full(n, np.nan, dtype=float)
    if n == 0:
        return pd.Series(tr_vals, index=df.index), pd.Series(atr_vals, index=df.index)

    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)

    tr_vals[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr_vals[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )

    if n > period:
        # İlk `period` geçerli TR (index 1..period; ilk bar prevClose olmadığı için index 1'den başlar)
        atr = float(np.mean(tr_vals[1 : period + 1]))
        atr_vals[period] = atr
        for i in range(period + 1, n):
            atr = (atr * (period - 1) + tr_vals[i]) / period
            atr_vals[i] = atr

    return pd.Series(tr_vals, index=df.index), pd.Series(atr_vals, index=df.index)


def compute_close_power(high: float, low: float, close: float, prev_close: Optional[float]) -> Optional[float]:
    """Mum kapanış gücü (0-100). Düz mumda (High == Low) önceki kapanışa göre yön kontrolü."""
    if not (math.isfinite(high) and math.isfinite(low) and math.isfinite(close)):
        return None
    span = high - low
    if span > EPS:
        raw = 100.0 * (close - low) / span
        return max(0.0, min(100.0, raw))
    if prev_close is None or not math.isfinite(prev_close):
        return None
    if close > prev_close + EPS:
        return 100.0
    if close < prev_close - EPS:
        return 0.0
    return 50.0


def compute_relative_strength(
    stock_closes: pd.Series,
    xu100_closes: Optional[pd.Series],
    sessions: int,
) -> Tuple[Optional[float], Optional[str]]:
    """
    Aynı işlem tarihlerine hizalanmış `sessions` seanslık (sessions+1 fiyat noktası) Göreceli Güç (RS).
    Birim: yüzde puan (Hisse % - XU100 %). Eksik veride (None, None).
    """
    if xu100_closes is None or xu100_closes.empty or stock_closes.empty:
        return None, None
    # Normalized dates are unique and sorted. Align once without allocating a DataFrame.
    st = stock_closes.to_numpy(dtype=float)
    bench = xu100_closes.to_numpy(dtype=float)
    dates = stock_closes.index
    if not dates.equals(xu100_closes.index):
        positions = xu100_closes.index.get_indexer(dates)
        matches = positions >= 0
        dates, st, bench = dates[matches], st[matches], bench[positions[matches]]
    valid = np.flatnonzero(np.isfinite(st) & np.isfinite(bench))
    if len(valid) <= sessions:
        return None, None
    a, b = valid[-sessions-1], valid[-1]
    if st[a] <= 0 or bench[a] <= 0:
        return None, None
    rs_val = (st[b] / st[a] - 1) * 100 - (bench[b] / bench[a] - 1) * 100
    end_dt = dates[b]
    dt_str = end_dt.strftime("%d.%m.%Y") if hasattr(end_dt, "strftime") else str(end_dt)[:10]
    return safe_float(rs_val), dt_str


def merge_live_bar(
    df: pd.DataFrame,
    live_quote: Optional[Dict[str, Any]],
    session: Dict[str, Any],
) -> Tuple[pd.DataFrame, bool, bool, bool]:
    """
    Canlı TradingView kotasyonunu yalnızca geçerli ve aynı seansa aitse günlük DataFrame ile birleştirir.
    Dönüş: (birleşik_df, bar_is_intraday, tv_applied, has_full_ohlc)
    """
    if df.empty:
        return df, False, False, False

    today_ts = pd.Timestamp(session["today"])
    last_bar_date = df.index[-1]
    is_intraday = bool(session["isIntraday"])
    tv_applied = False
    has_full_ohlc = True

    if not live_quote or not live_quote.get("last"):
        bar_intraday = is_intraday and (last_bar_date == today_ts)
        return df, bar_intraday, False, True

    # Hafta sonu veya seans öncesinde eski kotasyonu yeni güne taşıma
    if session["code"] in ("CLOSED", "PRE_OPEN"):
        return df, False, False, True

    # Kapanış sonrası bugünün kesinleşmiş Yahoo mumu zaten gelmişse ASLA eski TV kotasyonuyla ezme!
    if session["code"] == "POST_CLOSE" and last_bar_date == today_ts:
        return df, False, False, True

    # Kotasyon güncellik kontrolü (seans içi en fazla 20 dk taze kotasyon kabul edilir)
    q_ts = md.trade_time(live_quote.get("tradeTs"), time.time())
    if q_ts is None or datetime.fromtimestamp(q_ts, TR_TZ).date() != session["today"]:
        return df, is_intraday and (last_bar_date == today_ts), False, True

    live_price = float(live_quote["last"])
    live_open = safe_float(live_quote.get("open"))
    live_high = safe_float(live_quote.get("high"))
    live_low = safe_float(live_quote.get("low"))
    live_vol = safe_float(live_quote.get("volume"))

    out = df.copy()
    if last_bar_date == today_ts and is_intraday:
        # Seans içinde bugünün mumu zaten var: aynı günü güncelle (asla ikinci kez ekleme)
        row_open = live_open if (live_open and live_open > 0) else float(out.iloc[-1]["Open"])
        row_high = max(float(out.iloc[-1]["High"]), live_price, live_high or live_price)
        row_low = min(float(out.iloc[-1]["Low"]), live_price, live_low or live_price)
        row_vol = live_vol if (live_vol is not None and live_vol >= 0) else float(out.iloc[-1]["Volume"])
        out.iloc[-1, out.columns.get_loc("Open")] = row_open
        out.iloc[-1, out.columns.get_loc("High")] = row_high
        out.iloc[-1, out.columns.get_loc("Low")] = row_low
        out.iloc[-1, out.columns.get_loc("Close")] = live_price
        out.iloc[-1, out.columns.get_loc("Volume")] = row_vol
        tv_applied = True
        has_full_ohlc = True
        return out, is_intraday, tv_applied, has_full_ohlc

    if last_bar_date < today_ts:
        # Bugünün Yahoo mumu henüz oluşmamış: geçici bugünkü barı yalnızca seans içi / kapanış beklemede ekle
        prev_close = float(out.iloc[-1]["Close"])
        has_full_ohlc = bool(
            live_open and live_open > 0
            and live_high and live_high > 0
            and live_low and live_low > 0
            and live_high + EPS >= live_low
        )
        o_val = live_open if (live_open and live_open > 0) else prev_close
        h_val = max(live_high or live_price, o_val, live_price)
        l_val = min(live_low or live_price, o_val, live_price)
        v_val = live_vol if (live_vol is not None and live_vol >= 0) else 0.0
        new_row = pd.DataFrame(
            [{"Open": o_val, "High": h_val, "Low": l_val, "Close": live_price, "Volume": v_val}],
            index=[today_ts],
        )
        out = pd.concat([out, new_row])
        tv_applied = True
        # Kapanış sonrası Yahoo henüz bugünü vermediyse hâlâ kesinleşmemiş (bar_intraday=True) sayılır
        return out, True, tv_applied, has_full_ohlc

    return out, is_intraday, False, True


def analyze_symbol(
    meta: Dict[str, Any],
    base_df: pd.DataFrame,
    xu100_closes: Optional[pd.Series] = None,
    live_quote: Optional[Dict[str, Any]] = None,
    session: Optional[Dict[str, Any]] = None,
    pending_day=None,
    index_pending=False,
    normalized=False,
) -> Optional[Dict[str, Any]]:
    """Geçmiş ve canlı veriler için tek ortak tarama ve gösterge motoru."""
    sess = session or get_session_state()
    norm_df = base_df if normalized else normalize_df(base_df)
    if len(norm_df) < 22:
        return None

    df, bar_is_intraday, tv_applied, has_full_ohlc = merge_live_bar(norm_df, live_quote, sess)
    if len(df) < 22:
        return None

    waiting = pending_day is not None and not (sess["isIntraday"] and bar_is_intraday)
    # Göstergeler
    ema20_series = df["Close"].ewm(span=20, adjust=False).mean()
    ema50_series = df["Close"].ewm(span=50, adjust=False).mean()
    rsi_series = compute_wilder_rsi(df["Close"], 14)
    tr_series, atr_series = compute_true_range_and_atr(df, 14)

    last = df.iloc[-1]
    prev = df.iloc[-2]
    price = float(last["Close"])
    prev_close = float(prev["Close"])
    if tv_applied and live_quote and live_quote.get("change_percent") is not None:
        change_pct = float(live_quote["change_percent"])
    else:
        change_pct = ((price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    # Look-ahead korumalı önceki 20 tamamlanmış bar (mevcut bar HARİÇ)
    prev20 = df.iloc[-21:-1]
    resistance = safe_float(prev20["High"].max()) if len(prev20) >= 20 else None
    avg_vol20 = safe_float(prev20["Volume"].mean()) if len(prev20) >= 20 else None
    last_vol = safe_float(last["Volume"])
    rel_vol = (last_vol / avg_vol20) if (avg_vol20 is not None and avg_vol20 > 0 and last_vol is not None and last_vol >= 0) else None

    # EMA20 / EMA50 (yetersiz veriyle trend onayı üretme)
    ema20 = safe_float(ema20_series.iloc[-1]) if len(df) >= 20 else None
    ema50 = safe_float(ema50_series.iloc[-1]) if len(df) >= 50 else None
    rsi = safe_float(rsi_series.iloc[-1])
    atr14 = safe_float(atr_series.iloc[-1])

    # Volatilite daralması (TR5 < TR20) yalnızca tamamlanmış referans barları üzerinden
    tr_prev20 = tr_series.iloc[-21:-1].dropna()
    tr_prev5 = tr_series.iloc[-6:-1].dropna()
    tr5 = safe_float(tr_prev5.mean()) if len(tr_prev5) == 5 else None
    tr20 = safe_float(tr_prev20.mean()) if len(tr_prev20) == 20 else None
    tr_contraction = ((tr5 / tr20) <= 0.85 + EPS) if (tr5 is not None and tr20 is not None and tr20 > 0) else False
    tr_ratio = safe_float(tr5 / tr20, 2) if (tr5 is not None and tr20 is not None and tr20 > 0) else None

    # Mum kapanış gücü (0-100)
    close_power = compute_close_power(float(last["High"]), float(last["Low"]), price, prev_close) if has_full_ohlc else None

    # Dirence mesafe (%)
    dist_to_res = (100.0 * (resistance - price) / resistance) if (resistance is not None and resistance > 0) else None

    # POC (son 60 günün en yüksek hacimli barının tipik fiyatı)
    recent60 = df.iloc[-60:]
    max_vol_row = recent60.loc[recent60["Volume"].idxmax()]
    poc = safe_float((max_vol_row["High"] + max_vol_row["Low"] + max_vol_row["Close"]) / 3.0)

    # Çift Teknik Risk Referansı (Ayrı ayrı — otomatik "en iyisi" iddiası yok)
    atr_stop_raw = (price - 1.5 * atr14) if atr14 is not None else None
    atr_stop = atr_stop_raw if (atr_stop_raw is not None and 0 < atr_stop_raw < price - EPS) else None
    atr_stop_risk = (100.0 * (price - atr_stop) / price) if atr_stop is not None else None

    prev10 = df.iloc[-11:-1] if len(df) >= 11 else df.iloc[:-1]
    struct_stop_raw = safe_float(prev10["Low"].min()) if len(prev10) >= 5 else None
    struct_stop = struct_stop_raw if (struct_stop_raw is not None and 0 < struct_stop_raw < price - EPS) else None
    struct_stop_risk = (100.0 * (price - struct_stop) / price) if struct_stop is not None else None

    # Grafik çizgisi ve geriye dönük uyumluluk için birincil gösterim stopu (geçerli yapısal stop, yoksa ATR)
    display_stop = struct_stop if struct_stop is not None else atr_stop
    display_stop_pct = (-100.0 * (price - display_stop) / price) if display_stop is not None else None

    # Göreceli Güç (RS60 ana liderlik + RS20 yakın dönem) — seans içindeyken bugünün tamamlanmamış barı hariç tutulur
    today_ts = pd.Timestamp(sess["today"])
    if sess["isIntraday"] or waiting or index_pending:
        today_ts = pd.Timestamp(pending_day or sess.get("targetDay", sess["today"]))
        completed_closes = norm_df.loc[norm_df.index < today_ts, "Close"]
        completed_xu100 = xu100_closes.loc[xu100_closes.index < today_ts] if xu100_closes is not None else None
    else:
        completed_closes = norm_df["Close"]
        completed_xu100 = xu100_closes
    rs60, rs60_date = compute_relative_strength(completed_closes, completed_xu100, 60)
    rs20, rs20_date = compute_relative_strength(completed_closes, completed_xu100, 20)
    rs_date = rs60_date or rs20_date

    # 4 Kapı Kontrolü (geçti: "pass", kaldı: "fail", seans içi bekliyor: "pending", veri yok: "na")
    # Gerçek kırılım: dirence dokunmak (eşitlik) değil, direncin üstüne geçmek gerekir
    gate_res = "na" if resistance is None else ("pass" if price > resistance + EPS else "fail")

    if bar_is_intraday:
        if rel_vol is not None and rel_vol + EPS >= 1.5:
            gate_vol = "pass"
        else:
            gate_vol = "pending"
    else:
        if rel_vol is None:
            gate_vol = "na"
        else:
            gate_vol = "pass" if rel_vol + EPS >= 1.5 else "fail"

    price_above_ema50 = (price > ema50 + EPS) if ema50 is not None else None
    ema20_above_ema50 = (ema20 > ema50 + EPS) if (ema20 is not None and ema50 is not None) else None
    if price_above_ema50 is None or ema20_above_ema50 is None:
        gate_trend = "na"
    elif price_above_ema50 and ema20_above_ema50:
        gate_trend = "pass"
    else:
        gate_trend = "fail"

    rsi_ok = (rsi + EPS >= 52.0) if rsi is not None else None
    rsi_high_warn = bool(rsi is not None and rsi > 78.0 + EPS)
    if bar_is_intraday:
        cp_state = "pending"
    elif close_power is None:
        cp_state = "na"
    else:
        cp_state = "pass" if close_power + EPS >= 65.0 else "fail"

    if rsi_ok is None:
        gate_mom = "na"
    elif not rsi_ok:
        gate_mom = "fail"
    elif cp_state == "fail":
        gate_mom = "fail"
    elif cp_state == "pending":
        gate_mom = "pending"
    elif cp_state == "na":
        gate_mom = "na"
    else:
        gate_mom = "pass"

    # 5 Sınıflı Hibrit Sınıflandırma
    trap_risk = False
    trap_reasons: List[str] = []

    if waiting:
        badge_type = "IZLE"
        badge_text = "Kapanış Bekleniyor"
        reason = f"{pending_day:%d.%m.%Y} kapanışı doğrulanamadı · Son mum {df.index[-1]:%d.%m.%Y}"
        gate_res = gate_vol = gate_trend = gate_mom = cp_state = "pending"
        price_above_ema50 = ema20_above_ema50 = rsi_ok = None
    elif gate_res == "pass":
        if not bar_is_intraday and gate_vol == "pass" and gate_trend == "pass" and gate_mom == "pass":
            badge_type = "KIRILIM"
            badge_text = "Onaylı Kırılım"
            reason = f"Kapanış onayı · 20G direnç üstü · Hacim {rel_vol:.2f}x"
        elif bar_is_intraday and gate_trend == "pass" and rsi_ok is True:
            badge_type = "GECICI_KIRILIM"
            badge_text = "Geçici Kırılım"
            vol_note = f"Hacim {rel_vol:.2f}x" if rel_vol is not None else "Hacim bekleniyor"
            reason = f"Seans içi direnç üstü · Kapanış onayı bekleniyor · {vol_note}"
        else:
            badge_type = "ZAYIF_KIRILIM"
            badge_text = "Tuzak Riski"
            trap_risk = True
            if gate_vol == "fail":
                trap_reasons.append(f"Hacim yetersiz ({rel_vol:.2f}x < 1.50x)")
            elif gate_vol == "na":
                trap_reasons.append("Hacim verisi doğrulanamadı")
            if gate_trend == "fail":
                if not price_above_ema50:
                    trap_reasons.append("Fiyat EMA50 altında")
                if not ema20_above_ema50:
                    trap_reasons.append("EMA20, EMA50 altında")
            elif gate_trend == "na":
                trap_reasons.append("EMA50 için yeterli geçmiş veri yok")
            if rsi_ok is False:
                trap_reasons.append(f"RSI zayıf ({rsi:.1f} < 52)")
            elif rsi_ok is None:
                trap_reasons.append("RSI hesaplanamadı")
            if cp_state == "fail" and close_power is not None:
                trap_reasons.append(f"Zayıf kapanış / üst fitil (%{close_power:.0f} < %65)")
            elif cp_state == "na":
                trap_reasons.append("Mum gücü doğrulanamadı")
            reason = " · ".join(trap_reasons[:2]) if trap_reasons else "Onay şartları eksik"
    elif (
        dist_to_res is not None
        and (0.1 - EPS <= dist_to_res <= 3.5 + EPS)
        and price_above_ema50 is True
        and tr_contraction
    ):
        badge_type = "SIKISMA"
        badge_text = f"Sıkışma +{dist_to_res:.1f}%"
        ratio_txt = f"{tr_ratio:.2f}x" if tr_ratio is not None else "daraldı"
        reason = f"Dirence %{dist_to_res:.2f} · Volatilite daraldı (TR5/TR20: {ratio_txt})"
    else:
        badge_type = "IZLE"
        if dist_to_res is not None:
            badge_text = f"Direnç -{dist_to_res:.1f}%"
        else:
            badge_text = "Veri Yetersiz"
        ema_txt = f"EMA50 ₺{ema50:.2f}" if ema50 is not None else "EMA50 —"
        vol_txt = f"Hacim {rel_vol:.2f}x" if rel_vol is not None else "Hacim —"
        reason = f"{ema_txt} · {vol_txt}"

    # Geçen kapı sayacı (şeffaf 0..4 — sahte kalite puanı değil)
    gate_list = [gate_res, gate_vol, gate_trend, gate_mom]
    gates_passed = sum(1 for g in gate_list if g == "pass")
    gates_pending = sum(1 for g in gate_list if g == "pending")

    # Son 90 mum
    tail = df.iloc[-90:]
    ema50_tail = ema50_series.iloc[-90:]
    candles = []
    for row, e50 in zip(tail.itertuples(), ema50_tail):
        idx = row.Index
        dt_str = idx.strftime("%d.%m") if hasattr(idx, "strftime") else str(idx)[:10]
        candles.append({
            "date": dt_str,
            "open": round(float(row.Open), 2),
            "high": round(float(row.High), 2),
            "low": round(float(row.Low), 2),
            "close": round(float(row.Close), 2),
            "volume": int(float(row.Volume)),
            "ema50": round(float(e50), 2) if math.isfinite(float(e50)) else round(float(row.Close), 2),
        })

    last_bar_date_str = df.index[-1].strftime("%d.%m.%Y") if hasattr(df.index[-1], "strftime") else str(df.index[-1])[:10]
    pb_summary, pb_chart = pivot_breakout.analyze_df(df, last_bar_confirmed=not (waiting or bar_is_intraday), chart_bars=90)
    tc_summary, tc_chart = trend_channel.analyze_df(df, last_bar_confirmed=not (waiting or bar_is_intraday), chart_bars=90)

    return {
        "symbol": meta["symbol"],
        "name": meta["name"],
        "sector": meta["sector"],
        "bist30": meta["bist30"],
        "price": round(price, 2),
        "changePct": round(change_pct, 2),
        "badgeType": badge_type,
        "badgeText": badge_text,
        "trapRisk": trap_risk,
        "trapReasons": trap_reasons,
        "reason": reason,
        "isIntraday": bar_is_intraday and not waiting,
        "barDate": last_bar_date_str,
        "closePending": waiting,
        "tvApplied": tv_applied,
        "tradeAgeSec": max(0, int(time.time() - live_quote["tradeTs"])) if tv_applied else None,
        "tradeAt": datetime.fromtimestamp(live_quote["tradeTs"], TR_TZ).strftime("%H:%M:%S") if tv_applied else None,
        "receivedAt": datetime.fromtimestamp(live_quote["ts"], TR_TZ).strftime("%H:%M:%S") if tv_applied else None,
        "gates": {
            "resistance": gate_res,
            "volume": gate_vol,
            "trend": gate_trend,
            "momentum": gate_mom,
            "priceAboveEma50": price_above_ema50,
            "ema20AboveEma50": ema20_above_ema50,
            "rsiOk": rsi_ok,
            "closePowerState": cp_state,
        },
        "gatesPassed": gates_passed,
        "gatesPending": gates_pending,
        "rsiHighWarning": rsi_high_warn,
        "relVol": safe_float(rel_vol, 2),
        "volFilterPass": bool(not waiting and rel_vol is not None and rel_vol + EPS >= 1.5),
        "rsFilterPass": bool(rs60 is not None and rs60 > EPS),
        "distToRes": safe_float(dist_to_res, 2),
        "resistance": safe_float(resistance, 2),
        "poc": safe_float(poc, 2),
        "ema20": safe_float(ema20, 2),
        "ema50": safe_float(ema50, 2),
        "rsi": safe_float(rsi, 1),
        "atr14": safe_float(atr14, 2),
        "closePower": safe_float(close_power, 1),
        "tr5": safe_float(tr5, 2),
        "tr20": safe_float(tr20, 2),
        "trRatio": tr_ratio,
        "rs60": safe_float(rs60, 1),
        "rs20": safe_float(rs20, 1),
        "rsDate": rs_date,
        "structStop": safe_float(struct_stop, 2),
        "structStopRisk": safe_float(struct_stop_risk, 2),
        "atrStop": safe_float(atr_stop, 2),
        "atrStopRisk": safe_float(atr_stop_risk, 2),
        "stop": safe_float(display_stop, 2),
        "stopPct": safe_float(display_stop_pct, 2),
        "volumeText": format_volume(last_vol),
        "candles": candles,
        "pb": pb_summary,
        "pbChart": pb_chart,
        "tc": tc_summary,
        "tcChart": tc_chart,
    }


_BENCHMARK = (None, None)


def fetch_base_history():
    """Only consume data acquired for the current settlement phase."""
    _, (day, _, ready) = scan_phase(datetime.now(TR_TZ))
    _, frames, _, _ = universe.snapshot()
    current = {s: df for s, (key,df) in frames.items() if key == (day,ready)}
    global _BENCHMARK
    index = current.pop("XU100", None)
    if index is not _BENCHMARK[0]:
        _BENCHMARK = (index, index["Close"] if index is not None else None)
    return ({m["symbol"]:current[m["symbol"]] for m in BIST_SYMBOLS if m["symbol"] in current},
            _BENCHMARK[1], [])


_ANALYSIS = {}


def analyze_cached(meta, base_df, xu100, live, sess, pending, index_pending):
    """Keep references to the actual frames; two different frames never share a key."""
    symbol = meta["symbol"]
    fields = ("last","open","high","low","volume","change_percent","scanner","delay")
    key = (tuple(meta.items()), sess["today"], sess["code"], pending, index_pending,
           tuple(live.get(k) for k in fields) if live else None)
    prior = _ANALYSIS.get(symbol)
    if prior and prior[0] is base_df and prior[1] is xu100 and prior[2] == key:
        item = prior[3].copy()
        if item["tvApplied"]:
            item.update(tradeAgeSec=max(0,int(time.time()-live["tradeTs"])),
                        tradeAt=datetime.fromtimestamp(live["tradeTs"],TR_TZ).strftime("%H:%M:%S"),
                        receivedAt=datetime.fromtimestamp(live["ts"],TR_TZ).strftime("%H:%M:%S"))
        return item
    item = analyze_symbol(meta=meta, base_df=base_df, xu100_closes=xu100,
                          live_quote=live, session=sess, pending_day=pending,
                          index_pending=index_pending, normalized=True)
    if item:
        _ANALYSIS[symbol] = (base_df,xu100,key,item.copy())
    return item


def sort_stocks(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """5 sınıfa göre şeffaf ve deterministik sıralama (çifte sayan yapay puan yok)."""
    priority = {
        "KIRILIM": 0,
        "GECICI_KIRILIM": 1,
        "SIKISMA": 2,
        "ZAYIF_KIRILIM": 3,
        "IZLE": 4,
    }

    def _key(x: Dict[str, Any]) -> Tuple[Any, ...]:
        bt = x["badgeType"]
        p = priority.get(bt, 9)
        rs60 = x["rs60"] if x["rs60"] is not None else -9999.0
        rvol = x["relVol"] if x["relVol"] is not None else -1.0
        if bt in ("KIRILIM", "GECICI_KIRILIM", "ZAYIF_KIRILIM"):
            return (p, -x["gatesPassed"], -rvol, -rs60, x["symbol"])
        if bt == "SIKISMA":
            tr_r = x["trRatio"] if x["trRatio"] is not None else 9.99
            dist = x["distToRes"] if x["distToRes"] is not None else 99.0
            return (p, tr_r, dist, -rs60, x["symbol"])
        return (p, -rs60, -(x["changePct"] or 0), x["symbol"])

    return sorted(items, key=_key)


def pending_stock(meta, quote, frame):
    q = quote or {}
    count = 0 if frame is None else len(frame)
    day = q.get("date")
    price, change = q.get("last"), q.get("change_percent")
    if q and time.time()-q["ts"] > 180:
        price, change = None, None
    if count and (not price or not day or day < frame.index[-1].date()):
        day = frame.index[-1].date()
        price = float(frame.Close.iloc[-1])
        change = 100*(price/frame.Close.iloc[-2]-1) if count > 1 else None
        q = {}
    label = f"Geçmiş {count}/50" if count else "Geçmiş bekleniyor"
    return {**meta, "price":safe_float(price,2), "changePct":safe_float(change,2),
            "barDate":day.strftime("%d.%m.%Y") if day else "—", "candles":[],
            "badgeType":"BEKLE", "badgeText":label, "limited":True, "tvApplied":False,
            "scanner":bool(q), "delay":q.get("delay"), "closePending":False,
            "reason":"Teknik sınıflandırma için en az 50 günlük mum gerekli.",
            "rs60":None, "relVol":None, "gatesPassed":0, "gatesPending":4,
            "structStop":None,"atrStop":None,"tr5":None,"tr20":None,"closePower":None,
            "pb":None,"pbChart":{"zones":[],"markers":[],"trail":[]},"tc":None,"tcChart":{"res":None,"sup":None,"history":[]}}


def build_payload(force: int = 0) -> Dict[str, Any]:
    ensure_tv_stream_started()

    revision = universe.revision()
    with _BASE_LOCK:
        # İndirme kapanış sınırını aşarsa eski aşamanın verisini onaylama.
        for attempt in range(2):
            now = datetime.now(TR_TZ)
            sess, phase = scan_phase(now)
            age = now.timestamp() - _BASE_CACHE["ts"]
            ttl = 120 if _BASE_CACHE.get("retry") else BASE_CACHE_TTL
            if not force and _BASE_CACHE.get("rev") == revision and _BASE_CACHE.get("phase") == phase and 0 <= age < ttl:
                break
            try:
                dfs, index, errors = fetch_base_history()
            except Exception as exc:
                dfs, index, errors = {}, None, [f"Güncelleme başarısız: {exc}"]
            day, mode, ready = phase
            # Önceki kayıtlar yalnızca görüntüleme için saklanır.
            current = {sym for sym, frame in dfs.items()
                       if not frame.empty and frame.index[-1].date() == day}
            index_ok = index is not None and not index.empty and index.index[-1].date() == day
            retry = not dfs or (ready and (len(current) < len(BIST_SYMBOLS) or not index_ok))
            _BASE_CACHE.update(ts=now.timestamp(), rev=revision, phase=phase, retry=retry,
                               dfs={**_BASE_CACHE["dfs"], **dfs}, current=current,
                               xu100=index, index_ok=index_ok, errors=errors)
            sess, phase = scan_phase(datetime.now(TR_TZ))
            if phase == _BASE_CACHE["phase"]:
                break
        target, mode, ready = phase
        sess["targetDay"] = target
        eligible = ready and phase == _BASE_CACHE["phase"]
        valid = _BASE_CACHE["current"] if eligible else set()
        index_pending = not (eligible and _BASE_CACHE["index_ok"])
        members = universe.catalog(BIST_SYMBOLS)
        list_date, failed = _INDEX_DATE, _INDEX_FAILED
        cached_dfs = dict(_BASE_CACHE["dfs"])
        xu100_closes = _BASE_CACHE["xu100"]
        errors = list(_BASE_CACHE["errors"])

    with _TV_LOCK:
        tv_quotes = dict(_TV_QUOTES)

    merged: List[Dict[str, Any]] = []
    tv_applied = 0
    quotes, history, updated, list_failed = universe.snapshot()
    for obsolete in _ANALYSIS.keys() - members.keys():
        _ANALYSIS.pop(obsolete, None)
    for sym, meta in members.items():
        quote = quotes.get(sym)
        live = tv_quotes.get(sym)
        if not live or md.trade_time(live.get("tradeTs"), time.time()) is None:
            live = universe.daily_quote(quote, sess)
        if meta.get("bist100"):
            base_df = cached_dfs.get(sym)
            confirmed = sym in valid
        else:
            key, base_df = history.get(sym, (None, None))
            confirmed = (eligible and key == (target, True) and base_df is not None
                         and base_df.index[-1].date() == target)
        item = None
        if base_df is not None and len(base_df) >= 50:
            item = analyze_cached(meta,base_df,xu100_closes,live,sess,
                                  None if confirmed else target,index_pending)
        if item is None:
            item = pending_stock(meta, quote, base_df)
        elif item["tvApplied"]:
            tv_applied += 1
            if live.get("scanner"):
                item.update(scanner=True, delay=live.get("delay"), tradeAt=None, tradeAgeSec=None)
        item.update(bist100=bool(meta.get("bist100")), xutum=meta["xutum"],
                    ipo=meta["ipo"], recent=meta["recent"], firstBar=meta["firstBar"])
        merged.append(item)

    merged = sort_stocks(merged)

    priced = [r for r in merged if r["changePct"] is not None and
              r["barDate"] == target.strftime("%d.%m.%Y")]
    up_count = sum(1 for r in priced if r["changePct"] >= 0)
    down_count = len(priced) - up_count
    pulse_pct = round((up_count / len(priced)) * 100) if priced else 0

    sector_map: Dict[str, List[float]] = {}
    for r in priced:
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

    if tv_applied > 0:
        source_note = f"TradingView ({tv_applied}) · {sess['label']}"
    else:
        source_note = f"Günlük Veri ({len(merged)}) · {sess['label']}"

    if not sess["isIntraday"] and (not merged or any(row["closePending"] for row in merged)):
        source_note += " · Kapanış Bekleniyor"
    now_tr = datetime.now(TR_TZ)
    return {
        "updatedAt": now_tr.strftime("%H:%M"),
        "updatedDate": now_tr.strftime("%d.%m.%Y"),
        "sessionMode": sess["code"],
        "sessionLabel": sess["label"],
        "sourceNote": source_note,
        "catalogCount": len(merged),
        "catalogFailed": list_failed or not updated or time.time()-updated > 180,
        "catalogAt": datetime.fromtimestamp(updated, TR_TZ).isoformat() if updated else None,
        "analyzed": sum(not r.get("limited") for r in merged),
        "indexDate": list_date,
        "indexFallback": failed or not list_date,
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
    low = title.replace("İ", "i").replace("I", "ı").lower()
    if any(k in low for k in ("bedelli", "bedelsiz", "sermaye art", "sermaye azalt", "rüçhan")):
        return "Sermaye"
    if any(k in low for k in ["iş ilişkisi", "sözleşme", "ihale", "sipariş", "anlaşma", "satış sözleşmesi"]):
        return "İş İlişkisi"
    if any(k in low for k in ["geri alım", "pay alım", "payların geri"]):
        return "Geri Alım"
    if any(k in low for k in ["finansal rapor", "bilanço", "gelir tablosu", "finansal tablo"]):
        return "Bilanço"
    if any(k in low for k in ["kar payı", "kâr payı", "temettü", "kar dağıt", "kâr dağıt"]):
        return "Temettü"
    return "Genel"


def fetch_kap_for_symbol(symbol: str, limit: int = 12) -> List[Dict[str, Any]]:
    sym = symbol.strip().upper()
    now = time.time()
    cached = _KAP_CACHE.get(sym)
    if cached and (now - cached[0]) < KAP_CACHE_TTL:
        return cached[1][:limit]

    items: List[Dict[str, Any]] = []
    if bp is None:
        return items

    try:
        news = bp.Ticker(sym).news
        rows: List[Dict[str, Any]] = []
        if isinstance(news, pd.DataFrame) and not news.empty:
            rows = news.head(max(15, limit)).to_dict(orient="records")
        elif isinstance(news, list):
            rows = [r for r in news[:max(15, limit)] if isinstance(r, dict)]

        for row in rows:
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
    return items[:limit]


def call_gemini(prompt: str) -> Tuple[Optional[str], str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None, "NO_KEY"

    models = ["gemini-2.5-flash", "gemini-2.0-flash"]
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.35, "maxOutputTokens": 650},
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


@app.get("/sw.js")
def service_worker():
    return FileResponse(BASE_DIR / "sw.js", media_type="text/javascript",
                        headers={"Cache-Control":"no-cache"})


@app.get("/manifest.json")
def serve_manifest() -> JSONResponse:
    return JSONResponse({
        "name": "BIST Spot",
        "short_name": "BIST Spot",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#07080a",
        "theme_color": "#07080a",
        "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
    })


@app.get("/icon.svg")
def serve_icon() -> Response:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 180">'
        '<rect width="180" height="180" rx="18" fill="#07080a"/>'
        '<rect x="10" y="10" width="160" height="160" rx="12" fill="none" stroke="#d6b25e" stroke-width="4" opacity="0.6"/>'
        '<polyline points="36,122 72,88 100,106 144,54" fill="none" stroke="#d6b25e" stroke-width="11" stroke-linecap="square" stroke-linejoin="miter"/>'
        '<polyline points="118,54 144,54 144,80" fill="none" stroke="#d6b25e" stroke-width="11" stroke-linecap="square" stroke-linejoin="miter"/>'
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
    with _BASE_LOCK:
        cached_count = len(_BASE_CACHE["dfs"])
        has_xu100 = _BASE_CACHE["xu100"] is not None
    sess = get_session_state()
    return JSONResponse({
        "version": "hibrit-v3.4",
        "catalogCount": len(universe.catalog(BIST_SYMBOLS)),
        "scanReady": bool(_READY),
        "analyzed": _READY[1]["analyzed"] if _READY else 0,
        "commit": os.getenv("RENDER_GIT_COMMIT", "")[:12],
        "stocksCached": cached_count,
        "xu100Loaded": has_xu100,
        "sessionMode": sess["code"],
        "tvAuthActive": _TV_STATE["authActive"],
        "tvConnected": _TV_STATE["connected"],
        "tvQuotes": tv_count,
        "indexDate": _INDEX_DATE,
        "indexFallback": _INDEX_FAILED or not _INDEX_DATE,
        "geminiConfigured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "tvError": _TV_STATE["error"],
    })


_READY = None
_PB_CHARTS: Dict[str, Any] = {}
_TC_CHARTS: Dict[str, Any] = {}
_WAKE = threading.Event()
_LAST_FORCE = 0.0


def publish_scan():
    global _READY, _PB_CHARTS, _TC_CHARTS
    start = time.monotonic()
    phase = scan_phase(datetime.now(TR_TZ))[1]
    payload = build_payload()
    if phase != scan_phase(datetime.now(TR_TZ))[1]:
        _WAKE.set()
        return
    charts = {row["symbol"]:row.pop("candles") for row in payload["stocks"]}
    pb_charts = {row["symbol"]:row.pop("pbChart", {"zones":[],"markers":[],"trail":[]}) for row in payload["stocks"]}
    tc_charts = {row["symbol"]:row.pop("tcChart", {"res":None,"sup":None,"history":[]}) for row in payload["stocks"]}
    payload.update(generatedAt=int(time.time()*1000), buildMs=round((time.monotonic()-start)*1000),
                   partial=not payload["analyzed"] or payload["catalogFailed"],
                   warming=payload["analyzed"] < len(payload["stocks"])*0.97)
    # Swap the entire snapshot in one assignment. Readers never wait on network I/O.
    _PB_CHARTS = pb_charts
    _TC_CHARTS = tc_charts
    _READY = (phase,payload,charts)


def scan_worker():
    last_rev = -1
    last_run = 0
    while True:
        try:
            now = time.monotonic()
            phase = scan_phase(datetime.now(TR_TZ))[1]
            rev = universe.revision()
            if (_WAKE.is_set() or not _READY or _READY[0] != phase or
                    now-last_run >= 45 or (now-last_run >= 5 and
                    (rev != last_rev or _READY[1]["catalogCount"] != len(universe.catalog(BIST_SYMBOLS))))):
                _WAKE.clear()
                publish_scan()
                last_rev, last_run = rev, time.monotonic()
        except Exception:
            logging.exception("Tarama yenilenemedi")
            time.sleep(4)
        _WAKE.wait(1)


def latest():
    snapshot = _READY
    if snapshot and snapshot[0] == scan_phase(datetime.now(TR_TZ))[1]:
        return snapshot
    _WAKE.set()
    return None


@app.get("/api/scan")
def api_scan(force: int = Query(0, ge=0, le=1),
             x_app_pin: Optional[str] = Header(default=None),
             x_priority: Optional[str] = Header(default=None)):
    global _LAST_FORCE
    check_pin(x_app_pin)
    if x_priority:
        universe.prioritize(x_priority[:350].split(","))
    snapshot = latest()
    headers = {"Cache-Control":"private, no-store"}
    if not snapshot:
        return JSONResponse({"warming":True}, status_code=202, headers=headers)
    if force and time.monotonic()-_LAST_FORCE >= 5:
        _LAST_FORCE = time.monotonic()
        _WAKE.set()
    payload = dict(snapshot[1], cacheAllowed=not os.getenv("APP_PIN","").strip())
    if x_priority:
        selected = x_priority.split(",",1)[0]
        if selected in snapshot[2]:
            payload["stocks"] = [dict(row,candles=snapshot[2][selected],pbChart=_PB_CHARTS.get(selected),tcChart=_TC_CHARTS.get(selected)) if row["symbol"] == selected
                                 else row for row in payload["stocks"]]
    return JSONResponse(payload, headers=headers)


@app.get("/api/chart")
def api_chart(symbol: str, x_app_pin: Optional[str] = Header(default=None)):
    check_pin(x_app_pin)
    current = latest()
    if not current:
        return JSONResponse({"candles":[]},status_code=202)
    sym = symbol.upper()
    return JSONResponse({"candles":current[2].get(sym, []),
                         "pbChart":_PB_CHARTS.get(sym, {"zones":[],"markers":[],"trail":[]}),
                         "tcChart":_TC_CHARTS.get(sym, {"res":None,"sup":None,"history":[]}),
                         "generatedAt":current[1]["generatedAt"]},headers={"Cache-Control":"no-store"})


def company_snapshot(symbol):
    members = universe.catalog(BIST_SYMBOLS)
    meta = members.get(symbol)
    if not meta:
        raise HTTPException(404, "Şirket bulunamadı")
    return fundamentals.snapshot(meta, set(members))


@app.get("/api/fundamentals")
def api_fundamentals(symbol: str, x_app_pin: Optional[str] = Header(default=None)):
    check_pin(x_app_pin)
    data = company_snapshot(symbol.strip().upper())
    if not data:
        raise HTTPException(503, "Temel veriler şu an alınamıyor")
    return JSONResponse(data, headers={"Cache-Control": "private, no-store"})


@app.get("/api/company")
def api_company(symbol: str, kind: str = Query(pattern="^(calendar|dividends|splits|compare)$"),
                x_app_pin: Optional[str] = Header(default=None)):
    check_pin(x_app_pin)
    sym = symbol.strip().upper()
    meta = universe.catalog(BIST_SYMBOLS).get(sym)
    if not meta:
        raise HTTPException(404, "Şirket bulunamadı")
    if kind == "compare":
        snapshot = company_snapshot(sym)
        if not snapshot:
            raise HTTPException(503, "Bilanço alınamadı")
        result = md.comparison(meta, snapshot)
    else:
        result = md.cached((sym, kind), lambda: md.events(bp.Ticker(sym), kind),
                           21600 if kind == "calendar" else 86400)
        result = dict(result, symbol=sym, kind=kind)
    return JSONResponse(result, headers={"Cache-Control": "private, no-store"})


@app.get("/api/kap")
def api_kap(
    symbol: str = Query("THYAO"),
    x_app_pin: Optional[str] = Header(default=None),
) -> JSONResponse:
    check_pin(x_app_pin)
    sym = symbol.strip().upper()
    if sym not in universe.catalog(BIST_SYMBOLS):
        raise HTTPException(404, "Şirket bulunamadı")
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

    current = latest()
    if not current or time.time()*1000-current[1]["generatedAt"] > 120000:
        return JSONResponse({"answer":"Tarama yenileniyor. Biraz sonra tekrar deneyin.", "mode":"local"})
    payload = current[1]
    stocks = payload.get("stocks") or []

    target_sym = (req.symbol or "").strip().upper()
    q_up = question.upper()
    for s in stocks:
        if s["symbol"] in q_up.replace(",", " ").replace("?", " ").replace(":", " ").split():
            target_sym = s["symbol"]
            break

    target_stock = next((s for s in stocks if s["symbol"] == target_sym), None)

    def _v(val: Any, suffix: str = "") -> str:
        return f"{val}{suffix}" if val is not None else "Veri yetersiz"

    context_lines = [
        f"Tarih/Saat: {payload['updatedDate']} {payload['updatedAt']} ({payload['sessionLabel']})",
        f"BIST Pay Tarama Nabzı: %{payload['pulse']['pct']} ({payload['pulse']['label']}, {payload['pulse']['up']} yükselen / {payload['pulse']['down']} düşen)",
    ]

    if target_stock and target_stock.get("limited"):
        return JSONResponse({"mode":"local","answer":target_sym + " · " + target_stock["reason"] +
                            " Temel analiz ve şirket olayları sekmelerini kullanabilirsin."})
    if target_stock:
        financials = company_snapshot(target_stock["symbol"])
        context_lines.append(fundamentals.summary(financials))
        kap_items = fetch_kap_for_symbol(target_stock["symbol"], limit=3)
        kap_text = "\n".join([f"- [{k['date']}] {k['title']}" for k in kap_items]) if kap_items else "Son KAP bildirimi çekilemedi."
        traps = ", ".join(target_stock["trapReasons"]) if target_stock["trapReasons"] else "Yok"
        high_mom = "Evet (RSI > 78 yüksek momentum uyarısı)" if target_stock["rsiHighWarning"] else "Hayır"
        context_lines.append(
            f"\nSeçili Hisse: {target_stock['symbol']} ({target_stock['name']} · {target_stock['sector']})\n"
            f"- Fiyat: ₺{target_stock['price']} ({target_stock['changePct']:+.2f}%) · Bar Tarihi: {target_stock['barDate']} ({'Kapanış Bekleniyor' if target_stock['closePending'] else 'Seans İçi Geçici' if target_stock['isIntraday'] else 'Günlük kapanış'})\n"
            f"- Sınıf: {target_stock['badgeText']} ({target_stock['reason']}) · Onay Kapıları: {target_stock['gatesPassed']}/4\n"
            f"- Tuzak / Eksik Şartlar: {traps}\n"
            f"- 20G Direnç: ₺{_v(target_stock['resistance'])} | POC: ₺{_v(target_stock['poc'])}\n"
            f"- EMA20: ₺{_v(target_stock['ema20'])} | EMA50: ₺{_v(target_stock['ema50'])} | RSI(14): {_v(target_stock['rsi'])} | Yüksek Momentum: {high_mom}\n"
            f"- Hacim: {target_stock['volumeText']} (RVOL: {_v(target_stock['relVol'], 'x')}) | Mum Gücü: %{_v(target_stock['closePower'])}\n"
            f"- Volatilite (TR5/TR20): {_v(target_stock['tr5'])} / {_v(target_stock['tr20'])} (Oran: {_v(target_stock['trRatio'], 'x')})\n"
            f"- Endekse Göre Güç (XU100, {target_stock['rsDate'] or '—'}): RS60={_v(target_stock['rs60'], ' puan')} · RS20={_v(target_stock['rs20'], ' puan')}\n"
            f"- Teknik Risk Referansları: Yapısal 10G Dip=₺{_v(target_stock['structStop'])} (-%{_v(target_stock['structStopRisk'])}) | 1.5xATR14=₺{_v(target_stock['atrStop'])} (-%{_v(target_stock['atrStopRisk'])})\n"
            f"- Son KAP Başlıkları:\n{kap_text}"
        )
    else:
        confirmed = [s["symbol"] for s in stocks if s["badgeType"] == "KIRILIM"][:8]
        provisional = [s["symbol"] for s in stocks if s["badgeType"] == "GECICI_KIRILIM"][:8]
        squeeze = [s["symbol"] for s in stocks if s["badgeType"] == "SIKISMA"][:8]
        context_lines.append(
            f"- Onaylı Kırılım: {', '.join(confirmed) if confirmed else 'Yok'}\n"
            f"- Geçici Kırılım (Seans İçi): {', '.join(provisional) if provisional else 'Yok'}\n"
            f"- Sıkışma Adayları: {', '.join(squeeze) if squeeze else 'Yok'}"
        )

    prompt = (
        "Sen kişisel bir Borsa İstanbul (BIST) teknik ve temel analiz asistanısın. Dönemleri karıştırma. "
        "Sadece aşağıda verilen gerçek verilere dayanarak sade, dürüst ve kısa Türkçe yanıt ver (en fazla 6-8 satır). "
        "'Kapanış Bekleniyor', 'Veri yetersiz' yazan veya seans içi geçici olan değerleri kesinleşmiş gibi yorumlama, rakam uydurma. "
        "Kesin al/sat tavsiyesi verme; sonunda tek kısa cümleyle bilgilendirme amaçlı olduğunu belirt.\n\n"
        + "\n".join(context_lines)
        + f"\n\nKullanıcı sorusu: {question}"
    )

    ai_text, err = call_gemini(prompt)
    if ai_text:
        return JSONResponse({"answer": ai_text, "mode": "gemini"})

    if target_stock:
        fallback = (
            f"{target_stock['symbol']} ({target_stock['name']}) — Teknik Özet:\n"
            f"• Fiyat: ₺{target_stock['price']} ({target_stock['changePct']:+.2f}%)\n"
            f"• Durum: {target_stock['badgeText']} ({target_stock['reason']})\n"
            f"• Direnç: ₺{_v(target_stock['resistance'])} · EMA20/50: ₺{_v(target_stock['ema20'])} / ₺{_v(target_stock['ema50'])}\n"
            f"• RSI(14): {_v(target_stock['rsi'])} · Hacim: {_v(target_stock['relVol'], 'x')} · RS60: {_v(target_stock['rs60'])}\n"
            f"• Risk Referansları: 10G Dip ₺{_v(target_stock['structStop'])} | ATR Stop ₺{_v(target_stock['atrStop'])}"
        )
        if financials and not financials["stale"] and not financials["oldPeriod"]:
            fallback += f"\n• TradingView ({financials['quarter']}) · Son 12 ay"
            for item in financials["groups"]["Son 12 ay"][:2]:
                if item["value"] is not None:
                    amount = f"{item['value'] / 1e6:.2f}".replace(".", ",")
                    fallback += f" · {item['label']} {amount} mn TL"
    else:
        fallback = "Listeden bir hisse kodu yazabilir veya grafikteki 'YZ'ye Sor' düğmesine basabilirsin."

    if err == "NO_KEY":
        fallback += "\n\n(Not: Gerçek yapay zekâ yorumu için Render → Environment bölümüne GEMINI_API_KEY eklemen yeterli.)"
    elif err:
        fallback += f"\n\n(Not: Yapay zekâ bağlantısı geçici hata verdi: {err})"

    return JSONResponse({"answer": fallback, "mode": "local"})
