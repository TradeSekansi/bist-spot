import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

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

_CACHE: Dict[str, Any] = {"ts": 0.0, "payload": None}
_TV_AUTH_DONE = False
_TV_AUTH_ACTIVE = False
_TV_AUTH_ERROR = ""

app = FastAPI(title="BIST Spot — Kişisel Tarama", docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1000)


def init_tradingview_auth() -> Tuple[bool, str]:
    global _TV_AUTH_DONE, _TV_AUTH_ACTIVE, _TV_AUTH_ERROR
    if _TV_AUTH_DONE:
        return _TV_AUTH_ACTIVE, _TV_AUTH_ERROR
    _TV_AUTH_DONE = True
    if bp is None:
        _TV_AUTH_ERROR = "borsapy yüklü değil"
        return False, _TV_AUTH_ERROR

    tv_session = os.getenv("TV_SESSION", "").strip()
    tv_sign = os.getenv("TV_SESSION_SIGN", "").strip()
    tv_user = os.getenv("TV_USERNAME", "").strip()
    tv_pass = os.getenv("TV_PASSWORD", "").strip()

    try:
        if tv_session and tv_sign:
            bp.set_tradingview_auth(session=tv_session, session_sign=tv_sign)
            _TV_AUTH_ACTIVE = True
        elif tv_user and tv_pass:
            bp.set_tradingview_auth(username=tv_user, password=tv_pass)
            _TV_AUTH_ACTIVE = True
    except Exception as exc:
        _TV_AUTH_ACTIVE = False
        _TV_AUTH_ERROR = str(exc)

    return _TV_AUTH_ACTIVE, _TV_AUTH_ERROR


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
    # Sütun adlarını standartlaştır (open -> Open vb.)
    rename_map = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low == "open":
            rename_map[col] = "Open"
        elif low == "high":
            rename_map[col] = "High"
        elif low == "low":
            rename_map[col] = "Low"
        elif low == "close":
            rename_map[col] = "Close"
        elif low == "volume":
            rename_map[col] = "Volume"
    if rename_map:
        df = df.rename(columns=rename_map)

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

    # Önceki 20 işlem günü direnç ve hacim ortalaması
    prev20 = df.iloc[-21:-1] if len(df) >= 21 else df.iloc[:-1]
    resistance = float(prev20["High"].max())
    avg_vol20 = float(prev20["Volume"].mean()) if len(prev20) > 0 else 0.0
    last_vol = float(last["Volume"])
    rel_vol = (last_vol / avg_vol20) if avg_vol20 > 0 else 1.0

    # Teknik stop: son 10 günün en düşüğü (fiyattan yüksekse %5 altı)
    recent10 = df.iloc[-10:]
    stop = float(recent10["Low"].min())
    if stop >= price:
        stop = price * 0.95
    stop_pct = ((stop - price) / price * 100.0) if price > 0 else 0.0

    # POC yaklaşımı: son 60 günde en yüksek hacimli barın tipik fiyatı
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


def _fetch_via_borsapy(metas: List[Dict[str, Any]], errors: List[str]) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    if bp is None:
        return out
    batch_size = 25
    for start in range(0, len(metas), batch_size):
        chunk = metas[start : start + batch_size]
        syms = [m["symbol"] for m in chunk]
        try:
            raw = bp.download(syms, period="6mo", group_by="ticker")
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                lvl0 = set(raw.columns.get_level_values(0))
                for sym in syms:
                    if sym in lvl0:
                        sub = raw[sym]
                        if sub is not None and not sub.empty:
                            out[sym] = sub
            elif len(syms) == 1:
                out[syms[0]] = raw
        except Exception as exc:
            errors.append(f"TradingView grup {start // batch_size + 1}: {exc}")
    return out


def _fetch_via_yfinance(metas: List[Dict[str, Any]], errors: List[str]) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    if not metas:
        return out
    batch_size = 50
    for start in range(0, len(metas), batch_size):
        chunk = metas[start : start + batch_size]
        tickers = [m["ticker"] for m in chunk]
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
            if raw is None or raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                lvl0 = set(raw.columns.get_level_values(0))
                for m in chunk:
                    if m["ticker"] in lvl0:
                        sub = raw[m["ticker"]]
                        if sub is not None and not sub.empty:
                            out[m["symbol"]] = sub
            elif len(chunk) == 1:
                out[chunk[0]["symbol"]] = raw
        except Exception as exc:
            errors.append(f"Yahoo yedek grup {start // batch_size + 1}: {exc}")
    return out


def fetch_bist_data() -> Dict[str, Any]:
    tv_active, tv_err = init_tradingview_auth()
    errors: List[str] = []
    if tv_err:
        errors.append(f"TV Oturum: {tv_err}")

    # 1) Önce TradingView (borsapy) dene
    frames = _fetch_via_borsapy(BIST_SYMBOLS, errors)
    tv_count = len(frames)

    # 2) Eksik kalan hisseler için otomatik Yahoo Finance yedeği
    missing_metas = [m for m in BIST_SYMBOLS if m["symbol"] not in frames]
    if missing_metas:
        yf_frames = _fetch_via_yfinance(missing_metas, errors)
        frames.update(yf_frames)

    results: List[Dict[str, Any]] = []
    for meta in BIST_SYMBOLS:
        sub_df = frames.get(meta["symbol"])
        try:
            item = analyze_symbol(meta, sub_df) if sub_df is not None else None
            if item:
                results.append(item)
            else:
                errors.append(f"{meta['symbol']}: yeterli veri alınamadı")
        except Exception as exc:
            errors.append(f"{meta['symbol']}: {exc}")

    priority = {"KIRILIM": 0, "ADAY": 1, "IZLE": 2}
    results.sort(key=lambda x: (priority.get(x["badgeType"], 9), -x["changePct"]))

    up_count = sum(1 for r in results if r["changePct"] >= 0)
    down_count = len(results) - up_count
    pulse_pct = round((up_count / len(results)) * 100) if results else 0

    sector_map: Dict[str, List[float]] = {}
    for r in results:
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

    if tv_count > 0 and tv_active:
        source_note = f"TradingView (Canlı Oturum) · BIST {len(results)} hisse"
    elif tv_count > 0:
        source_note = f"TradingView (Gecikmeli) · BIST {len(results)} hisse"
    else:
        source_note = f"Yahoo Finance (Yedek) · BIST {len(results)} hisse"

    now_tr = datetime.now(TR_TZ)
    return {
        "updatedAt": now_tr.strftime("%H:%M"),
        "updatedDate": now_tr.strftime("%d.%m.%Y"),
        "sourceNote": source_note,
        "stocks": results,
        "pulse": {
            "pct": pulse_pct,
            "up": up_count,
            "down": down_count,
            "label": "Alıcı Ağırlıklı" if pulse_pct >= 60 else "Dengeli" if pulse_pct >= 40 else "Satıcı Ağırlıklı",
            "sectors": sectors,
        },
        "errors": errors,
    }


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


@app.get("/api/scan")
def api_scan(
    force: int = Query(0, ge=0, le=1),
    x_app_pin: Optional[str] = Header(default=None),
) -> JSONResponse:
    check_pin(x_app_pin)
    tv_active, _ = init_tradingview_auth()
    ttl = 60 if tv_active else 600
    now = time.time()
    if not force and _CACHE["payload"] is not None and (now - _CACHE["ts"]) < ttl:
        return JSONResponse(_CACHE["payload"])

    payload = fetch_bist_data()
    if payload["stocks"]:
        _CACHE["ts"] = now
        _CACHE["payload"] = payload
    return JSONResponse(payload)
