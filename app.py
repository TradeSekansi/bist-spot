import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response

BASE_DIR = Path(__file__).resolve().parent
TR_TZ = timezone(timedelta(hours=3))

# İlk aşama 10 BIST hissesi (istersen buraya yeni hisse ekleyebilirsin)
BIST_SYMBOLS = [
    {"symbol": "THYAO", "ticker": "THYAO.IS", "name": "Türk Hava Yolları", "sector": "Havacılık", "bist30": True},
    {"symbol": "ASELS", "ticker": "ASELS.IS", "name": "Aselsan", "sector": "Savunma", "bist30": True},
    {"symbol": "EREGL", "ticker": "EREGL.IS", "name": "Ereğli Demir Çelik", "sector": "Demir-Çelik", "bist30": True},
    {"symbol": "TUPRS", "ticker": "TUPRS.IS", "name": "Tüpraş", "sector": "Enerji", "bist30": True},
    {"symbol": "AKBNK", "ticker": "AKBNK.IS", "name": "Akbank", "sector": "Bankacılık", "bist30": True},
    {"symbol": "KCHOL", "ticker": "KCHOL.IS", "name": "Koç Holding", "sector": "Holding", "bist30": True},
    {"symbol": "SISE", "ticker": "SISE.IS", "name": "Şişecam", "sector": "Cam & Sanayi", "bist30": True},
    {"symbol": "GARAN", "ticker": "GARAN.IS", "name": "Garanti BBVA", "sector": "Bankacılık", "bist30": True},
    {"symbol": "BIMAS", "ticker": "BIMAS.IS", "name": "BİM Mağazalar", "sector": "Perakende", "bist30": True},
    {"symbol": "SAHOL", "ticker": "SAHOL.IS", "name": "Sabancı Holding", "sector": "Holding", "bist30": True},
]

CACHE_TTL_SECONDS = 600  # 10 dakika bellek önbelleği
_CACHE: Dict[str, Any] = {"ts": 0.0, "payload": None}

app = FastAPI(title="BIST Spot — Kişisel Tarama", docs_url=None, redoc_url=None)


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
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if not all(col in df.columns for col in needed):
        return pd.DataFrame()
    out = df[needed].dropna().copy()
    return out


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

    # Durum sınıflandırması (kapanmış son günlük bar üzerinden)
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

    # Son 90 günlük mum verisi (istemcide anında geçiş için)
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


def fetch_bist_data() -> Dict[str, Any]:
    tickers = [m["ticker"] for m in BIST_SYMBOLS]
    results: List[Dict[str, Any]] = []
    errors: List[str] = []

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
        raw = None
        errors.append(str(exc))

    for meta in BIST_SYMBOLS:
        t = meta["ticker"]
        sub_df = None
        try:
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex) and t in raw.columns.get_level_values(0):
                    sub_df = raw[t]
                elif len(tickers) == 1:
                    sub_df = raw
            if sub_df is None or sub_df.empty:
                sub_df = yf.Ticker(t).history(period="6mo", interval="1d", auto_adjust=True)
            item = analyze_symbol(meta, sub_df)
            if item:
                results.append(item)
            else:
                errors.append(f"{meta['symbol']}: yeterli veri alınamadı")
        except Exception as exc:
            errors.append(f"{meta['symbol']}: {exc}")

    # Önce AL Kırılım, sonra Aday, sonra günlük % değişime göre sırala
    priority = {"KIRILIM": 0, "ADAY": 1, "IZLE": 2}
    results.sort(key=lambda x: (priority.get(x["badgeType"], 9), -x["changePct"]))

    # Gerçek veriden Nabız özeti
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

    now_tr = datetime.now(TR_TZ)
    return {
        "updatedAt": now_tr.strftime("%H:%M"),
        "updatedDate": now_tr.strftime("%d.%m.%Y"),
        "sourceNote": "Yahoo Finance · Gecikmeli günlük veri",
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
    now = time.time()
    if not force and _CACHE["payload"] is not None and (now - _CACHE["ts"]) < CACHE_TTL_SECONDS:
        return JSONResponse(_CACHE["payload"])

    payload = fetch_bist_data()
    if payload["stocks"]:
        _CACHE["ts"] = now
        _CACHE["payload"] = payload
    return JSONResponse(payload)
