"""PivotBreakout v6.7 (Hisse / Sadece AL) motoru — BIST Spot entegrasyonu.

Pine Script v6.7 kurallarının birebir Python karşılığı:
- Pivot kümeleme (LEFT=5, RIGHT=4, WINDOW=120, MAX_AGE=160, MIN_AGE=20, max_zones=5)
- Hisse profili: yalnız AL (Long-only), 0 ATR taşma, zayıf kırılımda kutu koruma
- Yol açıklığı kontrolü (1.2 ATR), tüketilen pivot temizliği, birleşik kutu üst sınırı (1.5x band)
- Chandelier iz süren stop (ilk 2.5 ATR, iz süren 3.0 ATR, boşluklu açılış korumalı çıkış)
- Pine Screener hazır taramaları (T0–T3, T5, E01–E07, E10) ve grafik katmanları
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


LEFT = 5
RIGHT = 4
WINDOW = 120
MAX_AGE = 160
MIN_AGE = 20
MAX_ZONES = 5
NEAR_PCT = 1.5
RVOL_MIN = 1.2
CLV_MIN = 0.60
SL_ATR = 2.5
TRAIL_ATR = 3.0
CLEAR_ATR = 1.2


def bist_tick_size(price: float) -> float:
    if not math.isfinite(price) or price <= 0:
        return 0.01
    if price < 20.0:
        return 0.01
    if price < 50.0:
        return 0.02
    if price < 100.0:
        return 0.05
    if price < 250.0:
        return 0.10
    if price < 500.0:
        return 0.25
    if price < 1000.0:
        return 0.50
    return 1.00


def _round_tick(val: float, tick: float) -> float:
    return round(val / tick) * tick


def _safe(val: Optional[float], digits: int = 2) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _calc_rma(values: np.ndarray, length: int) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < length:
        return out
    out[length - 1] = float(np.mean(values[:length]))
    alpha = 1.0 / length
    for i in range(length, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _calc_ema(values: np.ndarray, length: int) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n < length:
        return out
    out[length - 1] = float(np.mean(values[:length]))
    alpha = 2.0 / (length + 1.0)
    for i in range(length, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _calc_sma(values: np.ndarray, length: int) -> np.ndarray:
    return pd.Series(values, dtype=float).rolling(length, min_periods=length).mean().to_numpy()


def _calc_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(close)
    tr = np.empty(n, dtype=float)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
    return _calc_rma(tr, length)


def _calc_pivots(high: np.ndarray, low: np.ndarray, left: int = LEFT, right: int = RIGHT) -> Tuple[np.ndarray, np.ndarray]:
    n = len(high)
    ph = np.full(n, np.nan, dtype=float)
    pl = np.full(n, np.nan, dtype=float)
    for i in range(left + right, n):
        c = i - right
        hv = high[c]
        if np.all(high[c - left:c] <= hv) and np.all(high[c + 1:i + 1] < hv):
            ph[i] = hv
        lv = low[c]
        if np.all(low[c - left:c] >= lv) and np.all(low[c + 1:i + 1] > lv):
            pl[i] = lv
    return ph, pl


def _trend_dir(price: float, avg: float) -> int:
    if not (math.isfinite(price) and math.isfinite(avg)):
        return 0
    if price > avg:
        return 1
    if price < avg:
        return -1
    return 0


def analyze_df(
    df: Optional[pd.DataFrame],
    *,
    last_bar_confirmed: bool = True,
    chart_bars: int = 90,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """OHLCV DataFrame üzerinde PivotBreakout v6.7 (Hisse / Sadece AL) analizi çalıştırır."""
    empty_chart: Dict[str, Any] = {"zones": [], "markers": [], "trail": []}
    if df is None or len(df) < 50:
        return None, empty_chart

    o = df["Open"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    v = df["Volume"].to_numpy(dtype=float)
    n = len(c)

    tick = bist_tick_size(float(np.nanmedian(c[-min(n, 60):])))
    atr = _calc_atr(h, l, c, 14)
    vol_sma = _calc_sma(v, 20)
    avg_vol = np.roll(vol_sma, 1)
    avg_vol[0] = np.nan
    ph, pl = _calc_pivots(h, l, LEFT, RIGHT)
    ema50 = _calc_ema(c, 50)

    # Onaylı son mum indeksi (seans içi açık mumda bir önceki kapanış esas alınır)
    confirmed_end = n - 1 if last_bar_confirmed else max(0, n - 2)

    tops: List[Tuple[float, int]] = []
    bottoms: List[Tuple[float, int]] = []
    resist: List[Dict[str, Any]] = []
    support: List[Dict[str, Any]] = []

    def f_expire(zones: List[Dict[str, Any]], bar_i: int) -> None:
        j = len(zones) - 1
        while j >= 0:
            if bar_i - zones[j]["updated"] > MAX_AGE:
                zones.pop(j)
            j -= 1

    def f_cluster(pool: List[Tuple[float, int]], zones: List[Dict[str, Any]], price: float, direction: int, bar_i: int, atr_val: float) -> None:
        idx = bar_i - RIGHT
        pool.insert(0, (price, idx))
        while pool and bar_i - pool[-1][1] > WINDOW:
            pool.pop()
        if not math.isfinite(atr_val) or atr_val <= 0:
            return
        band = 0.85 * atr_val
        min_w = max(0.15 * atr_val, 2.0 * tick)
        upper = price + band * (0.5 if direction == 1 else 1.0)
        lower = price - band * (1.0 if direction == 1 else 0.5)
        hi = price
        lo = price
        first = idx
        hits = 0
        for p_val, p_idx in pool:
            if lower <= p_val <= upper:
                hits += 1
                if p_val > hi:
                    hi = p_val
                if p_val < lo:
                    lo = p_val
                if p_idx < first:
                    first = p_idx
        if hits >= 2:
            width = max(min_w, min(band, hi - lo))
            if direction == 1:
                lo = hi - width
            else:
                hi = lo + width
            max_merge = max(min_w, band * 1.5)
            j = len(zones) - 1
            while j >= 0:
                z = zones[j]
                new_hi = max(hi, z["hi"])
                new_lo = min(lo, z["lo"])
                if hi >= z["lo"] and lo <= z["hi"] and (new_hi - new_lo) <= max_merge:
                    hi = new_hi
                    lo = new_lo
                    if z["born"] < first:
                        first = z["born"]
                    zones.pop(j)
                    j = len(zones) - 1
                else:
                    j -= 1
            if len(zones) >= MAX_ZONES:
                zones.pop()
            tests = sum(1 for p_val, _ in pool if lo <= p_val <= hi)
            zones.insert(0, {"hi": hi, "lo": lo, "born": first, "updated": bar_i, "tests": tests, "margin": None})

    def f_clear(zones: List[Dict[str, Any]], skip_i: int, direction: int, price: float, atr_val: float) -> bool:
        for i_z, other in enumerate(zones):
            if i_z != skip_i:
                edge_o = other["hi"] if direction == 1 else other["lo"]
                ahead = direction * (edge_o - price) >= 0
                gap = (other["lo"] - price) if direction == 1 else (price - other["hi"])
                if ahead and gap < CLEAR_ATR * atr_val:
                    return False
        return True

    def f_consume(pool: List[Tuple[float, int]], z: Dict[str, Any]) -> None:
        j = len(pool) - 1
        while j >= 0:
            if z["lo"] <= pool[j][0] <= z["hi"]:
                pool.pop(j)
            j -= 1

    def f_break_long(zones: List[Dict[str, Any]], pool: List[Tuple[float, int]], can_enter: bool, quality: bool, bar_i: int, close_val: float, prev_close: float, atr_val: float) -> Optional[float]:
        chosen = None
        for i_z, z in enumerate(zones):
            edge = z["hi"]
            beyond = close_val - edge
            if beyond <= 0:
                z["margin"] = None
            elif (prev_close - edge) <= 0:
                z["margin"] = 0.0
            crossed = (z["margin"] is not None) and (beyond > z["margin"])
            if crossed and quality and can_enter and (bar_i - z["born"] >= MIN_AGE):
                if (chosen is None or edge > chosen) and f_clear(zones, i_z, 1, close_val, atr_val):
                    chosen = edge
        j = len(zones) - 1
        while j >= 0:
            z = zones[j]
            edge = z["hi"]
            broken = (z["margin"] is not None) and ((close_val - edge) > z["margin"])
            if broken and quality:
                f_consume(pool, z)
                zones.pop(j)
            elif broken:
                z["margin"] = None
            j -= 1
        return chosen

    def f_scan(zones: List[Dict[str, Any]], direction: int, price: float, bar_i: int, atr_val: float) -> Tuple[Optional[float], bool, Optional[int], Optional[float]]:
        nearest = None
        candidate = False
        tests = None
        width_pct = None
        for i_z, z in enumerate(zones):
            edge = z["hi"] if direction == 1 else z["lo"]
            gap = direction * (edge - price)
            if gap >= 0 and price != 0:
                d = 100.0 * gap / abs(price)
                if nearest is None or d < nearest:
                    nearest = d
                    tests = z["tests"]
                    width_pct = (100.0 * (z["hi"] - z["lo"]) / abs(edge)) if abs(edge) > 0 else None
                if not candidate and d <= NEAR_PCT and (bar_i - z["born"] >= MIN_AGE) and f_clear(zones, i_z, direction, edge, atr_val):
                    candidate = True
        return nearest, candidate, tests, width_pct

    side = 0
    entry: Optional[float] = None
    stop: Optional[float] = None
    risk: Optional[float] = None
    best: Optional[float] = None
    last_buy_bar: Optional[int] = None
    last_signal_bar: Optional[int] = None

    last_signal = 0
    last_exited = 0
    last_exit_price: Optional[float] = None
    last_exit_r: Optional[float] = None
    last_level: Optional[float] = None

    # Grafik overlay serileri
    tail_start = max(0, n - chart_bars)
    trail_entry: List[Optional[float]] = [None] * n
    trail_stop: List[Optional[float]] = [None] * n
    markers: List[Dict[str, Any]] = []

    for i in range(1, confirmed_end + 1):
        atr_i = float(atr[i]) if math.isfinite(atr[i]) else float("nan")
        ready = math.isfinite(atr_i) and atr_i > 0
        exited = 0
        sig = 0
        exit_px: Optional[float] = None
        exit_r: Optional[float] = None
        level: Optional[float] = None

        if side == 1 and stop is not None and l[i] <= stop:
            exited = 1
            exit_px = min(o[i], stop)
            exit_r = ((exit_px - entry) / risk) if (entry is not None and risk and risk > 0) else None
            if i >= tail_start:
                markers.append({
                    "idx": i - tail_start,
                    "type": "CIK",
                    "price": round(float(exit_px), 2),
                    "r": _safe(exit_r, 2),
                })
            side = 0
            entry = None
            stop = None
            risk = None
            best = None
        elif side == 1 and ready and stop is not None and best is not None:
            if h[i] > best:
                best = float(h[i])
            trail = _round_tick(best - TRAIL_ATR * atr_i, tick)
            bound = _round_tick(float(c[i]) - tick, tick)
            stop = max(stop, min(trail, bound))

        f_expire(resist, i)
        f_expire(support, i)
        if math.isfinite(ph[i]):
            f_cluster(tops, resist, float(ph[i]), 1, i, atr_i)
        if math.isfinite(pl[i]):
            f_cluster(bottoms, support, float(pl[i]), -1, i, atr_i)

        vol_valid = math.isfinite(avg_vol[i]) and avg_vol[i] > 0
        rvol_i = (float(v[i]) / float(avg_vol[i])) if vol_valid else None
        clv_i = ((float(c[i]) - float(l[i])) / (float(h[i]) - float(l[i]))) if h[i] > l[i] else 0.5
        strong_up = bool(vol_valid and rvol_i is not None and rvol_i >= RVOL_MIN and clv_i >= CLV_MIN)

        free = (side == 0) and (exited == 0) and ready
        up = f_break_long(resist, tops, free, strong_up, i, float(c[i]), float(c[i - 1]), atr_i)
        if up is not None:
            sig = 1
            last_signal_bar = i
            last_buy_bar = i
            side = 1
            level = float(up)
            entry = float(c[i])
            best = float(c[i])
            ticks = max(1, math.ceil(SL_ATR * atr_i / tick))
            stop = _round_tick(entry - ticks * tick, tick)
            risk = abs(entry - stop)
            if risk <= 0:
                side = 0
                entry = None
                stop = None
                risk = None
                best = None
                sig = 0
            elif i >= tail_start:
                markers.append({
                    "idx": i - tail_start,
                    "type": "AL",
                    "price": round(float(entry), 2),
                    "r": None,
                })

        trail_entry[i] = _safe(entry, 2) if side == 1 else None
        trail_stop[i] = _safe(stop, 2) if side == 1 else None

        if i == confirmed_end:
            last_signal = sig
            last_exited = exited
            last_exit_price = exit_px
            last_exit_r = exit_r
            last_level = level

    # Açık (seans içi) mum varsa mevcut pozisyonun iz süren stop çizgisini son bara taşı
    if not last_bar_confirmed and n > confirmed_end + 1:
        trail_entry[n - 1] = _safe(entry, 2) if side == 1 else None
        trail_stop[n - 1] = _safe(stop, 2) if side == 1 else None

    ci = confirmed_end
    atr_c = float(atr[ci]) if math.isfinite(atr[ci]) else float("nan")
    ready_c = math.isfinite(atr_c) and atr_c > 0
    vol_valid_c = math.isfinite(avg_vol[ci]) and avg_vol[ci] > 0
    rvol_c = (float(v[ci]) / float(avg_vol[ci])) if vol_valid_c else None
    clv_c = ((float(c[ci]) - float(l[ci])) / (float(h[ci]) - float(l[ci]))) if h[ci] > l[ci] else 0.5
    trend_c = _trend_dir(float(c[ci - 1]), float(ema50[ci - 1])) if ci >= 1 else 0

    res_gap, res_cand, res_tests, res_width = f_scan(resist, 1, float(c[ci]), ci, atr_c)
    sup_gap, _, sup_tests, sup_width = f_scan(support, -1, float(c[ci]), ci, atr_c)

    available = (side == 0) and (last_exited == 0) and ready_c and vol_valid_c
    near_long = bool(available and res_cand)
    active_long = side == 1
    live_r_c = ((float(c[ci]) - entry) / risk) if (active_long and entry is not None and risk and risk > 0) else None
    live_r_now = ((float(c[n - 1]) - entry) / risk) if (active_long and entry is not None and risk and risk > 0) else live_r_c

    use_res = (res_gap is not None) and (sup_gap is None or res_gap <= sup_gap)
    box_tests = res_tests if use_res else sup_tests
    box_width = res_width if use_res else sup_width
    buy_age = (ci - last_buy_bar) if last_buy_bar is not None else None
    signal_age = (ci - last_signal_bar) if last_signal_bar is not None else None
    entry_dist = (100.0 * abs(float(c[ci]) - entry) / abs(entry)) if (active_long and entry) else None
    stop_dist = (100.0 * abs(float(c[ci]) - stop) / abs(float(c[ci]))) if (active_long and stop is not None and c[ci] != 0) else None
    stop_in_profit = bool(active_long and entry is not None and stop is not None and stop > entry)

    # PivotBreakout v6.7 BIST (Sadece AL) Hazır Taramaları
    t1 = bool(near_long and trend_c == 1 and res_gap is not None and res_gap <= 1.0 and rvol_c is not None and rvol_c >= 1.0)
    t2 = bool(last_signal == 1 and rvol_c is not None and rvol_c >= 1.5 and clv_c >= 0.70 and trend_c == 1)
    t3 = bool(active_long and live_r_c is not None and 0.0 <= live_r_c <= 1.0 and trend_c == 1)
    t5 = bool(active_long and rvol_c is not None and rvol_c >= 2.0 and clv_c >= 0.65)
    t0 = bool(t1 or t2 or t3 or t5)

    e01 = bool(buy_age is not None and buy_age < 3)
    e02 = bool(buy_age is not None and buy_age < 5)
    e03 = bool(active_long and signal_age is not None and signal_age <= 3)
    e04 = bool(active_long and entry_dist is not None and entry_dist <= 2.0)
    e05 = bool(active_long and stop_dist is not None and stop_dist <= 2.0)
    e06 = bool(box_tests is not None and box_tests >= 3)
    e07 = bool(box_width is not None and box_width <= 1.0)
    e10 = stop_in_profit

    # Rozet ve durum metni
    if last_signal == 1:
        pb_badge_type = "PB_AL"
        pb_badge_text = "PB · Yeni AL"
        pb_reason = f"Direnç kırıldı (₺{_safe(last_level, 2)}) · RVOL {_safe(rvol_c, 2)}x"
    elif active_long:
        pb_badge_type = "PB_AKTIF"
        r_txt = f"{'+' if (live_r_now or 0) >= 0 else ''}{_safe(live_r_now, 1)}R" if live_r_now is not None else ""
        pb_badge_text = f"PB · AL {r_txt}".strip()
        pb_reason = f"Giriş ₺{_safe(entry, 2)} · Stop ₺{_safe(stop, 2)}"
    elif last_exited == 1:
        pb_badge_type = "PB_CIK"
        r_txt = f"{'+' if (last_exit_r or 0) >= 0 else ''}{_safe(last_exit_r, 1)}R" if last_exit_r is not None else ""
        pb_badge_text = f"PB · ÇIK {r_txt}".strip()
        pb_reason = f"Stop dolumu ₺{_safe(last_exit_price, 2)}"
    elif near_long and res_gap is not None:
        pb_badge_type = "PB_ADAY"
        pb_badge_text = f"PB · Aday +{_safe(res_gap, 1)}%"
        pb_reason = f"Dirence %{_safe(res_gap, 2)} · Pivot {res_tests or 2}"
    else:
        pb_badge_type = "PB_BEKLE"
        pb_badge_text = f"DİR +{_safe(res_gap, 1)}%" if res_gap is not None else "PB · Bekle"
        pb_reason = f"EMA50 {'Boğa' if trend_c == 1 else 'Ayı' if trend_c == -1 else 'Nötr'}"

    # Aktif kutular (grafik için son 90 muma kırpılmış indekslerle)
    last_px_now = float(c[n - 1])
    zones_out: List[Dict[str, Any]] = []
    for is_res, zlist in ((True, resist), (False, support)):
        for z in zlist:
            edge = z["hi"] if is_res else z["lo"]
            gap = (edge - last_px_now) if is_res else (last_px_now - edge)
            dist_pct = (100.0 * gap / abs(last_px_now)) if (gap >= 0 and last_px_now != 0) else None
            hot = bool(dist_pct is not None and dist_pct <= NEAR_PCT)
            zones_out.append({
                "isRes": is_res,
                "hi": round(float(z["hi"]), 2),
                "lo": round(float(z["lo"]), 2),
                "startIdx": max(0, z["born"] - tail_start),
                "hot": hot,
                "tests": z["tests"],
                "distPct": _safe(dist_pct, 1),
            })

    summary = {
        "side": side,
        "signal": last_signal,
        "exited": last_exited,
        "badgeType": pb_badge_type,
        "badgeText": pb_badge_text,
        "reason": pb_reason,
        "entry": _safe(entry, 2),
        "stop": _safe(stop, 2),
        "liveR": _safe(live_r_now, 2),
        "exitPrice": _safe(last_exit_price, 2),
        "exitR": _safe(last_exit_r, 2),
        "level": _safe(last_level, 2),
        "stopInProfit": stop_in_profit,
        "distRes": _safe(res_gap, 2),
        "distSup": _safe(sup_gap, 2),
        "boxTests": box_tests,
        "boxWidth": _safe(box_width, 2),
        "signalAge": signal_age,
        "buyAge": buy_age,
        "entryDist": _safe(entry_dist, 2),
        "stopDist": _safe(stop_dist, 2),
        "rvol": _safe(rvol_c, 2),
        "clv": _safe(clv_c, 2),
        "trend": trend_c,
        "scans": {
            "t0": t0,
            "t1": t1,
            "t2": t2,
            "t3": t3,
            "t5": t5,
            "e01": e01,
            "e02": e02,
            "e03": e03,
            "e04": e04,
            "e05": e05,
            "e06": e06,
            "e07": e07,
            "e10": e10,
            "nearLong": near_long,
            "activeLong": active_long,
        },
    }

    pb_chart = {
        "zones": zones_out,
        "markers": markers,
        "trail": [[trail_entry[k], trail_stop[k]] for k in range(tail_start, n)],
    }

    return summary, pb_chart
