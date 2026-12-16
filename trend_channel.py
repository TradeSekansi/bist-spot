"""
Trend Çizgisi ve Kanal (v1.1) — Otomatik Trend Çizgisi ve Paralel Kanal Motoru
TradingView Pine Script v6 (Edolab Markets — Edo Trendlines Auto rev 1.1) birebir Python uyarlaması.

Özellikler:
- Onaylı swing yüksek/düşük (pivLen=8) tabanlı direnç ve destek trend çizgileri
- Temas (+10 puan) / ihlal (-15 puan) skorlaması, kırılan çiftlerin dışlanması
- En güçlü çizgi için 3. karşı swing üzerinden paralel kanal oluşturma
- Kapanmamış canlı mumda olası kırılım / test tespiti (sinyal üretmeden)
- Grafik katmanı (noktalı geçmiş + elmas onay + düz canlı çizgi + paralel kanal) ve tarayıcı özet verisi
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


ATR_LEN = 14
PROJ_ATR = 1.5
TOUCH_PTS = 10
PIERCE_PTS = 15
PIV_CAP = 30
PROOF_W = 12


@dataclass(frozen=True)
class TrendChannelConfig:
    piv_len: int = 8
    lookback: int = 300
    max_pivots: int = 8
    tol_atr: float = 0.15
    min_touches: int = 3
    max_pierces: int = 2
    max_dist_atr: float = 6.0
    block_broken: bool = True
    expire_weak: bool = False
    slope_filter: str = "Any"  # "Any" | "Support rising, resistance falling"
    channel_mode: str = "Strongest Line"  # "Strongest Line" | "Both Lines" | "None"
    ch_min_atr: float = 1.0
    ch_max_atr: float = 12.0
    show_broken: bool = True
    broken_life: int = 60
    max_history: int = 2
    extend_r: int = 6
    flat_atr: float = 0.015


DEFAULT_CFG = TrendChannelConfig()


@dataclass
class _Piv:
    b: int
    p: float
    proof: List[int] = field(default_factory=lambda: [0] * (PIV_CAP * PROOF_W))


@dataclass
class _TLine:
    side: int  # 1 = Direnç (swing high), -1 = Destek (swing low)
    b1: int
    p1: float
    b2: int
    p2: float
    tol: float
    touches: int
    pierces: int
    prev_touch: bool
    usable_bar: int
    broken: bool = False
    break_bar: int = -1
    replaced: bool = False
    has_ch: bool = False
    ch_off: float = 0.0
    ch_note: str = ""
    ch_prev_touch: bool = False
    ch_out: bool = False
    ch_shown: bool = False

    def slope(self) -> float:
        return (self.p2 - self.p1) / (self.b2 - self.b1)

    def y_at(self, b: int) -> float:
        return self.p1 + self.slope() * (b - self.b1)

    def score(self) -> int:
        return self.touches * TOUCH_PTS - self.pierces * PIERCE_PTS

    def reach(self, bar_index: int, close_val: float) -> float:
        y = self.y_at(bar_index)
        d = abs(y - close_val)
        if self.ch_shown:
            return min(d, abs(y + self.ch_off - close_val))
        return d

    def slope_atr(self, tol_atr: float) -> float:
        return (self.slope() * tol_atr / self.tol) if self.tol > 0 else 0.0

    def ch_dir(self, cfg: TrendChannelConfig) -> int:
        sa = self.slope_atr(cfg.tol_atr)
        if sa == 0.0 or abs(sa) < cfg.flat_atr:
            return 0
        return 1 if sa > 0 else -1

    def ch_word(self, cfg: TrendChannelConfig) -> str:
        sa = abs(self.slope_atr(cfg.tol_atr))
        d = self.ch_dir(cfg)
        if d == 0:
            return "Yatay"
        base = "Yükselen" if d == 1 else "Düşen"
        if sa < 0.03:
            return f"{base} · hafif"
        if sa < 0.08:
            return base
        return f"{base} · dik"

    def name(self) -> str:
        return "Direnç" if self.side == 1 else "Destek"

    def proj(self, atr_val: float, cfg: TrendChannelConfig) -> int:
        sl = abs(self.slope())
        if not math.isfinite(atr_val) or atr_val <= 0 or sl <= 0:
            return cfg.extend_r
        cap = (atr_val * PROJ_ATR) / sl
        return max(1, min(cfg.extend_r, int(math.floor(cap))))


def _wilder_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, length: int = ATR_LEN) -> np.ndarray:
    n = len(closes)
    atr = np.full(n, np.nan, dtype=np.float64)
    if n < length:
        return atr
    tr = np.empty(n, dtype=np.float64)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        hl = highs[i] - lows[i]
        hc = abs(highs[i] - closes[i - 1])
        lc = abs(lows[i] - closes[i - 1])
        tr[i] = max(hl, hc, lc)
    atr[length - 1] = float(np.mean(tr[:length]))
    alpha = 1.0 / length
    for i in range(length, n):
        atr[i] = atr[i - 1] * (1.0 - alpha) + tr[i] * alpha
    return atr


def _pivot_highs_lows(highs: np.ndarray, lows: np.ndarray, piv_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pine Script ta.pivothigh(high, L, L) / ta.pivotlow(low, L, L) ile eşdeğer."""
    n = len(highs)
    ph = np.full(n, np.nan, dtype=np.float64)
    pl = np.full(n, np.nan, dtype=np.float64)
    if n < 2 * piv_len + 1:
        return ph, pl
    for b in range(2 * piv_len, n):
        c = b - piv_len
        hv = highs[c]
        lv = lows[c]
        if not (math.isfinite(hv) and math.isfinite(lv)):
            continue
        is_ph = True
        for j in range(c - piv_len, c):
            if highs[j] > hv:
                is_ph = False
                break
        if is_ph:
            for j in range(c + 1, c + piv_len + 1):
                if highs[j] >= hv:
                    is_ph = False
                    break
        if is_ph:
            ph[b] = hv

        is_pl = True
        for j in range(c - piv_len, c):
            if lows[j] < lv:
                is_pl = False
                break
        if is_pl:
            for j in range(c + 1, c + piv_len + 1):
                if lows[j] <= lv:
                    is_pl = False
                    break
        if is_pl:
            pl[b] = lv
    return ph, pl


def _score_line(
    b1: int,
    p1: float,
    b2: int,
    p2: float,
    side: int,
    tol: float,
    bar_index: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    proof: List[int],
    base: int,
    max_pierces: int,
) -> Tuple[int, int, bool, bool]:
    touches = 0
    pierces = 0
    valid = True
    prev_touch = False
    sl = (p2 - p1) / (b2 - b1)
    tol2 = 2.0 * tol

    if side == 1:
        for b in range(b1, bar_index + 1):
            y = p1 + sl * (b - b1)
            o = opens[b]
            c = closes[b]
            w = highs[b]
            if c > y + tol and b > b2:
                valid = False
                proof[base + 1] = b
                proof[base] = 1
                break
            body_hi = o if o >= c else c
            if body_hi > y + tol or w > y + tol2:
                pierces += 1
                prev_touch = False
                if pierces < PROOF_W:
                    proof[base + pierces] = b
                if pierces > max_pierces:
                    valid = False
                    proof[base] = 2
                    break
            else:
                wick_in = (w >= y - tol) and (w <= y + tol2)
                if wick_in and not prev_touch:
                    touches += 1
                prev_touch = wick_in
    else:
        for b in range(b1, bar_index + 1):
            y = p1 + sl * (b - b1)
            o = opens[b]
            c = closes[b]
            w = lows[b]
            if c < y - tol and b > b2:
                valid = False
                proof[base + 1] = b
                proof[base] = 1
                break
            body_lo = o if o <= c else c
            if body_lo < y - tol or w < y - tol2:
                pierces += 1
                prev_touch = False
                if pierces < PROOF_W:
                    proof[base + pierces] = b
                if pierces > max_pierces:
                    valid = False
                    proof[base] = 2
                    break
            else:
                wick_in = (w <= y + tol) and (w >= y - tol2)
                if wick_in and not prev_touch:
                    touches += 1
                prev_touch = wick_in
    return touches, pierces, valid, prev_touch


def _proof_holds(
    a: _Piv,
    c: _Piv,
    side: int,
    tol: float,
    base: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    max_pierces: int,
) -> bool:
    kind = a.proof[base]
    if kind == 3:
        return True
    if kind <= 0:
        return False
    sl = (c.p - a.p) / (c.b - a.b)
    if kind == 1:
        wb = a.proof[base + 1]
        if wb > c.b:
            y = a.p + sl * (wb - a.b)
            return (closes[wb] > y + tol) if side == 1 else (closes[wb] < y - tol)
        return False
    cnt = 0
    tol2 = 2.0 * tol
    for s in range(1, max_pierces + 2):
        if s >= PROOF_W:
            break
        wb = a.proof[base + s]
        if wb >= a.b:
            y = a.p + sl * (wb - a.b)
            o = opens[wb]
            cl = closes[wb]
            if side == 1:
                if (o if o >= cl else cl) > y + tol or highs[wb] > y + tol2:
                    cnt += 1
            else:
                if (o if o <= cl else cl) < y - tol or lows[wb] < y - tol2:
                    cnt += 1
    return cnt > max_pierces


def _swing_reject(
    pv: List[_Piv],
    i: int,
    a: _Piv,
    c: _Piv,
    side: int,
    tol: float,
    base: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    max_pierces: int,
) -> bool:
    sl = (c.p - a.p) / (c.b - a.b)
    pierces = 0
    tol2 = 2.0 * tol
    for m in range(i, len(pv)):
        q = pv[m]
        qb = q.b
        y = a.p + sl * (qb - a.b)
        o = opens[qb]
        cl = closes[qb]
        if side == 1:
            if cl > y + tol and qb > c.b:
                a.proof[base + 1] = qb
                a.proof[base] = 1
                return True
            if (o if o >= cl else cl) > y + tol or highs[qb] > y + tol2:
                pierces += 1
                if pierces < PROOF_W:
                    a.proof[base + pierces] = qb
                if pierces > max_pierces:
                    a.proof[base] = 2
                    return True
        else:
            if cl < y - tol and qb > c.b:
                a.proof[base + 1] = qb
                a.proof[base] = 1
                return True
            if (o if o <= cl else cl) < y - tol or lows[qb] < y - tol2:
                pierces += 1
                if pierces < PROOF_W:
                    a.proof[base + pierces] = qb
                if pierces > max_pierces:
                    a.proof[base] = 2
                    return True
    return False


def _best_line(
    pv: List[_Piv],
    side: int,
    tol: float,
    atr_now: float,
    pool: int,
    bar_index: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    cfg: TrendChannelConfig,
) -> Tuple[int, int, int, int, bool]:
    n = len(pv)
    start = max(0, n - pool)
    bi = -1
    bj = -1
    bt = 0
    bp = 0
    bprev = False
    best_score: Optional[int] = None
    best_b2 = -1
    close_now = closes[bar_index]
    max_dist = cfg.max_dist_atr * atr_now

    if n - start < 2:
        return bi, bj, bt, bp, bprev

    for i in range(start, n - 1):
        a = pv[i]
        for j in range(i + 1, n):
            c = pv[j]
            sl = (c.p - a.p) / (c.b - a.b)
            if cfg.slope_filter != "Any":
                if side == 1 and sl > 0:
                    continue
                if side == -1 and sl < 0:
                    continue
            y_now = a.p + sl * (bar_index - a.b)
            if abs(y_now - close_now) > max_dist:
                continue
            base = (j - i) * PROOF_W
            if _proof_holds(a, c, side, tol, base, opens, highs, lows, closes, cfg.max_pierces):
                continue
            a.proof[base] = 0
            if _swing_reject(pv, i, a, c, side, tol, base, opens, highs, lows, closes, cfg.max_pierces):
                continue
            tc, pc, ok, pt = _score_line(
                a.b, a.p, c.b, c.p, side, tol, bar_index,
                opens, highs, lows, closes, a.proof, base, cfg.max_pierces,
            )
            if ok and tc >= cfg.min_touches and pc <= cfg.max_pierces:
                sc = tc * TOUCH_PTS - pc * PIERCE_PTS
                if best_score is None or sc > best_score or (sc == best_score and c.b > best_b2):
                    best_score = sc
                    best_b2 = c.b
                    bi, bj, bt, bp, bprev = i, j, tc, pc, pt
    return bi, bj, bt, bp, bprev


def _build_channel(
    t: _TLine,
    opp: List[_Piv],
    atr_now: float,
    bar_index: int,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    cfg: TrendChannelConfig,
) -> bool:
    off: Optional[float] = None
    for pv in opp:
        if t.b1 < pv.b < t.b2:
            d = pv.p - t.y_at(pv.b)
            if t.side == -1:
                if d > 0 and (off is None or d > off):
                    off = d
            else:
                if d < 0 and (off is None or d < off):
                    off = d
    if off is None:
        t.ch_note = "Arada karşı pivot yok"
        return False
    if abs(off) < cfg.ch_min_atr * atr_now:
        t.ch_note = "Kanal çok dar"
        return False
    if abs(off) > cfg.ch_max_atr * atr_now:
        t.ch_note = "Kanal çok geniş"
        return False

    clean = True
    for b in range(t.b1, bar_index + 1):
        yc = t.y_at(b) + off
        cl = closes[b]
        if (t.side == -1 and cl > yc + t.tol) or (t.side == 1 and cl < yc - t.tol):
            clean = False
            break
    if not clean:
        t.ch_note = "Paralel dışında kapanış"
        return False

    t.has_ch = True
    t.ch_off = off
    edge = t.y_at(bar_index) + off
    if t.side == -1:
        t.ch_prev_touch = (highs[bar_index] >= edge - t.tol) and (highs[bar_index] <= edge + 2.0 * t.tol)
    else:
        t.ch_prev_touch = (lows[bar_index] <= edge + t.tol) and (lows[bar_index] >= edge - 2.0 * t.tol)
    return True


def _step_line(t: _TLine, b: int, o: float, h: float, l: float, c: float) -> int:
    if t.broken or b <= t.usable_bar:
        return 0
    y = t.y_at(b)
    if t.side == 1:
        close_beyond = c > y + t.tol
        body_beyond = max(o, c) > y + t.tol or h > y + 2.0 * t.tol
        wick_in = (h >= y - t.tol) and (h <= y + 2.0 * t.tol)
    else:
        close_beyond = c < y - t.tol
        body_beyond = min(o, c) < y - t.tol or l < y - 2.0 * t.tol
        wick_in = (l <= y + t.tol) and (l >= y - 2.0 * t.tol)
    if close_beyond:
        t.broken = True
        t.break_bar = b
        t.ch_shown = False
        return 2
    if body_beyond:
        t.pierces += 1
        t.prev_touch = False
        return 0
    ev = 0
    if wick_in and not t.prev_touch:
        t.touches += 1
        ev = 1
    t.prev_touch = wick_in
    return ev


def _step_channel(t: _TLine, b: int, h: float, l: float, c: float) -> int:
    if not t.has_ch or t.broken or b <= t.usable_bar:
        return 0
    yc = t.y_at(b) + t.ch_off
    if t.side == -1:
        out = c > yc + t.tol
        wick_in = (h >= yc - t.tol) and (h <= yc + 2.0 * t.tol)
    else:
        out = c < yc - t.tol
        wick_in = (l <= yc + t.tol) and (l >= yc - 2.0 * t.tol)
    ev = 0
    if out:
        if not t.ch_out:
            ev = 2
        t.ch_out = True
        t.ch_prev_touch = False
    else:
        t.ch_out = False
        if wick_in and not t.ch_prev_touch:
            ev = 1
        t.ch_prev_touch = wick_in
    return ev


def _exclude_pair(pivots: List[_Piv], active_line: _TLine) -> None:
    first_idx = -1
    for idx, pt in enumerate(pivots):
        if pt.b == active_line.b1:
            first_idx = idx
        if pt.b == active_line.b2 and first_idx >= 0:
            pivots[first_idx].proof[(idx - first_idx) * PROOF_W] = 3
            break


def _state_of(t: _TLine, b: int, h: float, l: float, c: float) -> Tuple[int, str]:
    if t.broken:
        return 4, f"{t.name()} kırıldı"
    y = t.y_at(b)
    beyond = (c > y + t.tol) if t.side == 1 else (c < y - t.tol)
    at_line = (h >= y - t.tol) if t.side == 1 else (l <= y + t.tol)
    if beyond:
        return 4, f"Olası kırılım · {t.name().lower()} · kapanış bekleniyor"
    if at_line:
        return 3, f"Test edilen seviye · {t.name().lower()}"
    if t.ch_shown:
        yc = y + t.ch_off
        out_ch = (c > yc + t.tol) if t.side == -1 else (c < yc - t.tol)
        at_ch = (h >= yc - t.tol) if t.side == -1 else (l <= yc + t.tol)
        edge = "üst sınır" if t.side == -1 else "alt sınır"
        if out_ch:
            return 0, ("Kanalın üzerinde" if t.side == -1 else "Kanalın altında")
        if at_ch:
            return 1, f"Kanal testi · {edge}"
        return 2, "Kanal içinde"
    pos_txt = "desteğin üzerinde" if t.side == -1 else "direncin altında"
    return 2, f"Fiyat {pos_txt}" + ("" if t.has_ch else " · kanal yok")


def _empty_result() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    summary = {
        "badgeType": "TC_BEKLE",
        "badgeText": "Çizgi Yok",
        "stateCode": 2,
        "stateText": "Pivotlar bekleniyor",
        "lastEvent": "Henüz yok",
        "lastEventType": None,
        "lastEventAgo": None,
        "refSide": 0,
        "res": None,
        "sup": None,
        "channel": None,
        "scans": {
            "anySignal": False,
            "resBreak": False,
            "supBreak": False,
            "supTouch": False,
            "resTouch": False,
            "nearRes": False,
            "nearSup": False,
            "upChannel": False,
            "downChannel": False,
            "flatChannel": False,
            "chBreakout": False,
            "strongLine": False,
        },
    }
    chart = {"res": None, "sup": None, "history": []}
    return summary, chart


def _sf(v: Optional[float], ndigits: int = 2) -> Optional[float]:
    if v is None or not math.isfinite(v):
        return None
    return round(float(v), ndigits)


def analyze_df(
    df: pd.DataFrame,
    last_bar_confirmed: bool = True,
    chart_bars: int = 90,
    cfg: TrendChannelConfig = DEFAULT_CFG,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if df is None or len(df) < max(ATR_LEN + 2, 2 * cfg.piv_len + 2):
        return _empty_result()

    opens = df["Open"].to_numpy(dtype=np.float64)
    highs = df["High"].to_numpy(dtype=np.float64)
    lows = df["Low"].to_numpy(dtype=np.float64)
    closes = df["Close"].to_numpy(dtype=np.float64)
    n = len(closes)

    atr = _wilder_atr(highs, lows, closes, ATR_LEN).tolist()
    ph, pl = _pivot_highs_lows(highs, lows, cfg.piv_len)
    ph = ph.tolist()
    pl = pl.tolist()
    opens = opens.tolist()
    highs = highs.tolist()
    lows = lows.tolist()
    closes = closes.tolist()

    hi_piv: List[_Piv] = []
    lo_piv: List[_Piv] = []
    res_l: Optional[_TLine] = None
    sup_l: Optional[_TLine] = None
    history: List[_TLine] = []

    last_ev_txt = "Henüz yok"
    last_ev_type: Optional[str] = None
    last_ev_b: Optional[int] = None

    last_break_res_b = -9999
    last_break_sup_b = -9999
    last_touch_res_b = -9999
    last_touch_sup_b = -9999
    last_ch_out_b = -9999

    def retire(t: _TLine, b: int) -> None:
        if cfg.show_broken and cfg.max_history > 0:
            if not t.broken:
                t.replaced = True
                t.break_bar = b
                t.ch_shown = False
            history.append(t)
            while len(history) > cfg.max_history:
                history.pop(0)

    confirm_end = n if last_bar_confirmed else max(0, n - 1)
    eval_start = max(0, n - 1 - 3000)

    for b in range(confirm_end):
        ev_new_res = False
        ev_new_sup = False
        ev_touch_res = False
        ev_touch_sup = False
        ev_break_res = False
        ev_break_sup = False
        ev_ch_touch = False
        ev_ch_out = False

        o, h, l, c = opens[b], highs[b], lows[b], closes[b]
        atr_v = atr[b]
        atr_ready = math.isfinite(atr_v) and atr_v > 0.0

        # 1. Step existing lines
        if res_l is not None:
            e = _step_line(res_l, b, o, h, l, c)
            ev_touch_res = e == 1
            ev_break_res = e == 2
            ce = _step_channel(res_l, b, h, l, c)
            if res_l.ch_shown:
                ev_ch_touch = ev_ch_touch or (ce == 1)
                ev_ch_out = ev_ch_out or (ce == 2)
            if e == 2 and cfg.block_broken:
                _exclude_pair(hi_piv, res_l)
            if cfg.expire_weak and not res_l.broken and res_l.pierces > cfg.max_pierces:
                _exclude_pair(hi_piv, res_l)
                res_l = None

        if sup_l is not None:
            e = _step_line(sup_l, b, o, h, l, c)
            ev_touch_sup = e == 1
            ev_break_sup = e == 2
            ce = _step_channel(sup_l, b, h, l, c)
            if sup_l.ch_shown:
                ev_ch_touch = ev_ch_touch or (ce == 1)
                ev_ch_out = ev_ch_out or (ce == 2)
            if e == 2 and cfg.block_broken:
                _exclude_pair(lo_piv, sup_l)
            if cfg.expire_weak and not sup_l.broken and sup_l.pierces > cfg.max_pierces:
                _exclude_pair(lo_piv, sup_l)
                sup_l = None

        # 2. New confirmed swings
        has_ph = math.isfinite(ph[b])
        has_pl = math.isfinite(pl[b])
        if has_ph:
            hi_piv.append(_Piv(b - cfg.piv_len, float(ph[b])))
        if has_pl:
            lo_piv.append(_Piv(b - cfg.piv_len, float(pl[b])))
        while hi_piv and (hi_piv[0].b < b - cfg.lookback or len(hi_piv) > PIV_CAP):
            hi_piv.pop(0)
        while lo_piv and (lo_piv[0].b < b - cfg.lookback or len(lo_piv) > PIV_CAP):
            lo_piv.pop(0)

        tol_now = cfg.tol_atr * atr_v if atr_ready else 0.0

        # 3. Distance relevance
        res_far = False
        sup_far = False
        if res_l is not None and not res_l.broken and atr_ready:
            if res_l.reach(b, c) > cfg.max_dist_atr * atr_v:
                res_l = None
                res_far = True
        if sup_l is not None and not sup_l.broken and atr_ready:
            if sup_l.reach(b, c) > cfg.max_dist_atr * atr_v:
                sup_l = None
                sup_far = True

        # 4. Broken expiry
        res_gone = False
        sup_gone = False
        if res_l is not None and res_l.broken and (b - res_l.break_bar > cfg.broken_life or not cfg.show_broken):
            res_l = None
            res_gone = True
        if sup_l is not None and sup_l.broken and (b - sup_l.break_bar > cfg.broken_life or not cfg.show_broken):
            sup_l = None
            sup_gone = True

        eval_ok = b >= eval_start

        # 5. Resistance search
        res_empty = (res_l is None) or res_l.broken
        if (has_ph or ev_break_res or res_far or res_gone or res_empty) and eval_ok and atr_ready:
            pool = len(hi_piv) if res_empty else cfg.max_pivots
            bi, bj, tc, pc, pt = _best_line(
                hi_piv, 1, tol_now, atr_v, pool, b, opens, highs, lows, closes, cfg
            )
            if bi >= 0:
                a_p = hi_piv[bi]
                c_p = hi_piv[bj]
                cur_ok = res_l is not None and not res_l.broken
                same = cur_ok and res_l.b1 == a_p.b and res_l.b2 == c_p.b
                stronger = True
                if cur_ok:
                    stronger = (tc * TOUCH_PTS - pc * PIERCE_PTS) > res_l.score()
                if not same and stronger:
                    if res_l is not None:
                        retire(res_l, b)
                    res_l = _TLine(1, a_p.b, a_p.p, c_p.b, c_p.p, tol_now, tc, pc, pt, b)
                    _build_channel(res_l, lo_piv, atr_v, b, highs, lows, closes, cfg)
                    ev_new_res = True

        # 6. Support search
        sup_empty = (sup_l is None) or sup_l.broken
        if (has_pl or ev_break_sup or sup_far or sup_gone or sup_empty) and eval_ok and atr_ready:
            pool = len(lo_piv) if sup_empty else cfg.max_pivots
            bi, bj, tc, pc, pt = _best_line(
                lo_piv, -1, tol_now, atr_v, pool, b, opens, highs, lows, closes, cfg
            )
            if bi >= 0:
                a_p = lo_piv[bi]
                c_p = lo_piv[bj]
                cur_ok = sup_l is not None and not sup_l.broken
                same = cur_ok and sup_l.b1 == a_p.b and sup_l.b2 == c_p.b
                stronger = True
                if cur_ok:
                    stronger = (tc * TOUCH_PTS - pc * PIERCE_PTS) > sup_l.score()
                if not same and stronger:
                    if sup_l is not None:
                        retire(sup_l, b)
                    sup_l = _TLine(-1, a_p.b, a_p.p, c_p.b, c_p.p, tol_now, tc, pc, pt, b)
                    _build_channel(sup_l, hi_piv, atr_v, b, highs, lows, closes, cfg)
                    ev_new_sup = True

        # 7. History expiry
        if history:
            history = [hl for hl in history if b - hl.break_bar <= cfg.broken_life]

        # 8. Update channel visibility per bar (Strongest Line rule)
        res_ok = res_l is not None and not res_l.broken
        sup_ok = sup_l is not None and not sup_l.broken
        ref_side = 0
        if res_ok and sup_ok:
            ref_side = 1 if res_l.score() >= sup_l.score() else -1
        elif res_ok:
            ref_side = 1
        elif sup_ok:
            ref_side = -1
        elif res_l is not None and sup_l is not None:
            ref_side = 1 if res_l.break_bar >= sup_l.break_bar else -1
        elif res_l is not None:
            ref_side = 1
        elif sup_l is not None:
            ref_side = -1

        if res_l is not None:
            res_l.ch_shown = (
                not res_l.broken
                and res_l.has_ch
                and (cfg.channel_mode == "Both Lines" or (cfg.channel_mode == "Strongest Line" and ref_side == 1))
            )
        if sup_l is not None:
            sup_l.ch_shown = (
                not sup_l.broken
                and sup_l.has_ch
                and (cfg.channel_mode == "Both Lines" or (cfg.channel_mode == "Strongest Line" and ref_side == -1))
            )

        # 9. Track recent events
        if ev_break_res:
            last_break_res_b = b
        if ev_break_sup:
            last_break_sup_b = b
        if ev_touch_res:
            last_touch_res_b = b
        if ev_touch_sup:
            last_touch_sup_b = b
        if ev_ch_out:
            last_ch_out_b = b

        if ev_break_res or ev_break_sup or ev_new_res or ev_new_sup or ev_touch_res or ev_touch_sup or ev_ch_out or ev_ch_touch:
            last_ev_b = b
            if ev_break_res:
                last_ev_txt, last_ev_type = "Direnç kırıldı", "BREAK_RES"
            elif ev_break_sup:
                last_ev_txt, last_ev_type = "Destek kırıldı", "BREAK_SUP"
            elif ev_new_res:
                last_ev_txt, last_ev_type = "Yeni direnç", "NEW_RES"
            elif ev_new_sup:
                last_ev_txt, last_ev_type = "Yeni destek", "NEW_SUP"
            elif ev_touch_res:
                last_ev_txt, last_ev_type = "Dirence temas", "TOUCH_RES"
            elif ev_touch_sup:
                last_ev_txt, last_ev_type = "Desteğe temas", "TOUCH_SUP"
            elif ev_ch_out:
                last_ev_txt, last_ev_type = "Kanal dışında kapanış", "CH_OUT"
            else:
                last_ev_txt, last_ev_type = "Kanal sınırına temas", "CH_TOUCH"

    # Final evaluation on last bar (n - 1)
    last_idx = n - 1
    c_last = float(closes[last_idx])
    h_last = float(highs[last_idx])
    l_last = float(lows[last_idx])
    atr_last = float(atr[last_idx]) if math.isfinite(atr[last_idx]) else 0.0

    res_ok = res_l is not None and not res_l.broken
    sup_ok = sup_l is not None and not sup_l.broken
    ref_side = 0
    if res_ok and sup_ok:
        ref_side = 1 if res_l.score() >= sup_l.score() else -1
    elif res_ok:
        ref_side = 1
    elif sup_ok:
        ref_side = -1
    elif res_l is not None and sup_l is not None:
        ref_side = 1 if res_l.break_bar >= sup_l.break_bar else -1
    elif res_l is not None:
        ref_side = 1
    elif sup_l is not None:
        ref_side = -1

    ref_l = res_l if ref_side == 1 else (sup_l if ref_side == -1 else None)
    if ref_l is not None:
        state_code, state_txt = _state_of(ref_l, last_idx, h_last, l_last, c_last)
    else:
        state_code, state_txt = 2, "Pivotlar bekleniyor"

    def line_info(t: Optional[_TLine]) -> Optional[Dict[str, Any]]:
        if t is None:
            return None
        y = t.y_at(last_idx)
        dist_pct = ((y - c_last) / c_last * 100.0) if c_last > 0 else None
        d = t.ch_dir(cfg)
        dir_word = "Yatay" if d == 0 else ("Yükselen" if d == 1 else "Düşen")
        return {
            "level": _sf(y, 2),
            "distPct": _sf(dist_pct, 2),
            "slopeDir": d,
            "slopeWord": dir_word,
            "score": int(t.score()),
            "touches": int(t.touches),
            "pierces": int(t.pierces),
            "broken": bool(t.broken),
            "breakAgo": (last_idx - t.break_bar) if t.broken and t.break_bar >= 0 else None,
        }

    res_info = line_info(res_l)
    sup_info = line_info(sup_l)

    ch_line = res_l if (res_l is not None and res_l.ch_shown) else (sup_l if (sup_l is not None and sup_l.ch_shown) else None)
    ch_info: Optional[Dict[str, Any]] = None
    if ch_line is not None:
        par_lvl = ch_line.y_at(last_idx) + ch_line.ch_off
        width_pct = (abs(ch_line.ch_off) / c_last * 100.0) if c_last > 0 else None
        dist_par = ((par_lvl - c_last) / c_last * 100.0) if c_last > 0 else None
        ch_info = {
            "side": ch_line.side,
            "dir": ch_line.ch_dir(cfg),
            "word": ch_line.ch_word(cfg),
            "widthPct": _sf(width_pct, 2),
            "parallelLevel": _sf(par_lvl, 2),
            "distToParallelPct": _sf(dist_par, 2),
            "edgeName": "Üst Sınır" if ch_line.side == -1 else "Alt Sınır",
        }

    # Scanner flags
    live_res_break = (
        res_l is not None and not res_l.broken and c_last > res_l.y_at(last_idx) + res_l.tol
    )
    live_sup_break = (
        sup_l is not None and not sup_l.broken and c_last < sup_l.y_at(last_idx) - sup_l.tol
    )
    live_res_touch = (
        res_l is not None and not res_l.broken and not live_res_break and h_last >= res_l.y_at(last_idx) - res_l.tol
    )
    live_sup_touch = (
        sup_l is not None and not sup_l.broken and not live_sup_break and l_last <= sup_l.y_at(last_idx) + sup_l.tol
    )

    res_break = (last_idx - last_break_res_b <= 5) or live_res_break
    sup_break = (last_idx - last_break_sup_b <= 5) or live_sup_break
    sup_touch = (last_idx - last_touch_sup_b <= 3) or live_sup_touch
    res_touch = (last_idx - last_touch_res_b <= 3) or live_res_touch
    near_res = bool(res_info and not res_info["broken"] and res_info["distPct"] is not None and 0.0 <= res_info["distPct"] <= 2.5)
    near_sup = bool(sup_info and not sup_info["broken"] and sup_info["distPct"] is not None and -2.5 <= sup_info["distPct"] <= 0.0)
    up_ch = bool(ch_info and ch_info["dir"] == 1)
    down_ch = bool(ch_info and ch_info["dir"] == -1)
    flat_ch = bool(ch_info and ch_info["dir"] == 0)
    ch_breakout = (last_idx - last_ch_out_b <= 3) or (ch_line is not None and state_code == 0)
    strong_line = bool(
        (res_info and not res_info["broken"] and res_info["score"] >= 30 and res_info["touches"] >= 3)
        or (sup_info and not sup_info["broken"] and sup_info["score"] >= 30 and sup_info["touches"] >= 3)
    )
    any_signal = bool(res_break or sup_touch or res_touch or near_res or near_sup or ch_breakout)

    # Priority badge
    if live_res_break:
        badge_type, badge_text = "TC_OLASI_KIR", "Olası Direnç Kırılımı"
    elif last_idx - last_break_res_b <= 5:
        ago = last_idx - last_break_res_b
        badge_type = "TC_KIR_YUKARI"
        badge_text = "Direnç Kırıldı" if ago == 0 else f"Direnç Kır. ({ago}g)"
    elif sup_touch:
        badge_type, badge_text = "TC_TEMAS_DES", "Desteğe Temas"
    elif res_touch:
        badge_type, badge_text = "TC_TEMAS_DIR", "Dirence Temas"
    elif ch_breakout:
        badge_type, badge_text = "TC_KIR_YUKARI", "Kanal Üstü" if (ch_info and ch_info["side"] == -1) else "Kanal Dışı"
    elif near_res:
        badge_type, badge_text = "TC_TEMAS_DIR", f"Dirence +%{res_info['distPct']:.1f}"
    elif near_sup:
        badge_type, badge_text = "TC_TEMAS_DES", f"Desteğe %{abs(sup_info['distPct']):.1f}"
    elif sup_break:
        badge_type, badge_text = "TC_KIR_ASAGI", "Destek Kırıldı"
    elif ch_info is not None:
        badge_type, badge_text = "TC_KANAL", f"{ch_info['word'].split(' · ')[0]} Kanal"
    elif res_ok or sup_ok:
        badge_type = "TC_KANAL"
        badge_text = f"Direnç · P{res_info['score']}" if ref_side == 1 and res_info else f"Destek · P{sup_info['score']}"
    else:
        badge_type, badge_text = "TC_BEKLE", "Çizgi Yok"

    summary = {
        "badgeType": badge_type,
        "badgeText": badge_text,
        "stateCode": state_code,
        "stateText": state_txt,
        "lastEvent": last_ev_txt,
        "lastEventType": last_ev_type,
        "lastEventAgo": (last_idx - last_ev_b) if last_ev_b is not None else None,
        "refSide": ref_side,
        "res": res_info,
        "sup": sup_info,
        "channel": ch_info,
        "scans": {
            "anySignal": any_signal,
            "resBreak": res_break,
            "supBreak": sup_break,
            "supTouch": sup_touch,
            "resTouch": res_touch,
            "nearRes": near_res,
            "nearSup": near_sup,
            "upChannel": up_ch,
            "downChannel": down_ch,
            "flatChannel": flat_ch,
            "chBreakout": ch_breakout,
            "strongLine": strong_line,
        },
    }

    # Chart geometry mapped to the last `chart_bars` window (0 .. chart_bars - 1)
    chart_start = max(0, n - chart_bars)

    def line_chart(t: Optional[_TLine]) -> Optional[Dict[str, Any]]:
        if t is None:
            return None
        end_b = t.break_bar if t.broken else last_idx + t.proj(atr_last, cfg)
        return {
            "side": t.side,
            "b1": t.b1 - chart_start,
            "p1": _sf(t.p1, 4),
            "b2": t.b2 - chart_start,
            "p2": _sf(t.p2, 4),
            "usableBar": t.usable_bar - chart_start,
            "endBar": end_b - chart_start,
            "broken": bool(t.broken),
            "breakBar": (t.break_bar - chart_start) if t.broken else None,
            "score": int(t.score()),
            "touches": int(t.touches),
            "pierces": int(t.pierces),
            "hasCh": bool(t.has_ch),
            "chShown": bool(t.ch_shown),
            "chOff": _sf(t.ch_off, 4) if t.has_ch else None,
            "chDir": t.ch_dir(cfg),
        }

    hist_chart = []
    for hl in history:
        if hl.break_bar >= chart_start:
            hist_chart.append({
                "side": hl.side,
                "b1": hl.b1 - chart_start,
                "p1": _sf(hl.p1, 4),
                "b2": hl.b2 - chart_start,
                "p2": _sf(hl.p2, 4),
                "usableBar": hl.usable_bar - chart_start,
                "breakBar": hl.break_bar - chart_start,
                "broken": bool(hl.broken),
                "replaced": bool(hl.replaced),
            })

    chart = {
        "res": line_chart(res_l),
        "sup": line_chart(sup_l),
        "history": hist_chart,
    }
    return summary, chart
