"""Technical indicators and multi-method support/resistance detection."""

from typing import Dict, List

import numpy as np

from src.schemas import PriceBar, SupportResistance


def _cluster_levels(levels: List[float], tolerance_pct: float = 0.012) -> List[float]:
    """Merge nearby price levels within tolerance_pct into representative centroids."""
    if not levels:
        return []
    sorted_lvls = sorted(levels)
    clusters: List[List[float]] = [[sorted_lvls[0]]]
    for lvl in sorted_lvls[1:]:
        anchor = clusters[-1][-1]
        if abs(lvl - anchor) / max(anchor, 1e-8) <= tolerance_pct:
            clusters[-1].append(lvl)
        else:
            clusters.append([lvl])
    return [round(float(np.mean(c)), 2) for c in clusters]


def compute_support_resistance(bars: List[PriceBar]) -> SupportResistance:
    """
    Extract support and resistance levels combining:
      1. Swing high / swing low fractals
      2. Volume-weighted price profile nodes (high-volume congestion zones)
      3. Classic floor pivot levels (P, S1, S2, R1, R2)
    """
    closes = np.array([b.close for b in bars], dtype=float)
    highs = np.array([b.high for b in bars], dtype=float)
    lows = np.array([b.low for b in bars], dtype=float)
    vols = np.array([b.volume for b in bars], dtype=float)

    current = float(closes[-1])
    window = min(len(bars), 45)
    h_w = highs[-window:]
    l_w = lows[-window:]
    c_w = closes[-window:]
    v_w = vols[-window:]

    raw_supports: List[float] = []
    raw_resistances: List[float] = []

    # 1. Swing fractal pivots (3-bar neighborhood)
    for i in range(2, len(h_w) - 2):
        if l_w[i] <= min(l_w[i - 1], l_w[i - 2], l_w[i + 1], l_w[i + 2]):
            if l_w[i] < current:
                raw_supports.append(float(l_w[i]))
            else:
                raw_resistances.append(float(l_w[i]))
        if h_w[i] >= max(h_w[i - 1], h_w[i - 2], h_w[i + 1], h_w[i + 2]):
            if h_w[i] > current:
                raw_resistances.append(float(h_w[i]))
            else:
                raw_supports.append(float(h_w[i]))

    # 2. Volume-by-price nodes (12 bins)
    lo_min, hi_max = float(np.min(l_w)), float(np.max(h_w))
    if hi_max > lo_min:
        edges = np.linspace(lo_min, hi_max, 13)
        bin_vols = np.zeros(12)
        for p, v in zip(c_w, v_w):
            idx = min(11, max(0, int((p - lo_min) / (hi_max - lo_min) * 12)))
            bin_vols[idx] += v
        top_bins = np.argsort(bin_vols)[-4:]
        for b_idx in top_bins:
            node_price = float(0.5 * (edges[b_idx] + edges[b_idx + 1]))
            if node_price < current * 0.995:
                raw_supports.append(node_price)
            elif node_price > current * 1.005:
                raw_resistances.append(node_price)

    # 3. Floor pivot levels from most recent completed bar
    prev = bars[-1]
    pivot = (prev.high + prev.low + prev.close) / 3.0
    s1 = 2 * pivot - prev.high
    s2 = pivot - (prev.high - prev.low)
    r1 = 2 * pivot - prev.low
    r2 = pivot + (prev.high - prev.low)
    for lvl in (s1, s2):
        if lvl < current:
            raw_supports.append(float(lvl))
    for lvl in (r1, r2):
        if lvl > current:
            raw_resistances.append(float(lvl))

    supports = _cluster_levels([s for s in raw_supports if s < current * 0.998])
    resistances = _cluster_levels([r for r in raw_resistances if r > current * 1.002])

    # Keep nearest 3 supports (descending) and nearest 3 resistances (ascending)
    supports = sorted(supports, reverse=True)[:3]
    resistances = sorted(resistances)[:3]

    if not supports:
        supports = [round(current * 0.965, 2), round(current * 0.935, 2)]
    if not resistances:
        resistances = [round(current * 1.035, 2), round(current * 1.065, 2)]

    nearest_sup = supports[0]
    nearest_res = resistances[0]
    dist_sup_pct = round((current - nearest_sup) / current * 100.0, 2)
    dist_res_pct = round((nearest_res - current) / current * 100.0, 2)

    return SupportResistance(
        support_levels=supports,
        resistance_levels=resistances,
        nearest_support=nearest_sup,
        nearest_resistance=nearest_res,
        pivot_point=round(pivot, 2),
        distance_to_support_pct=dist_sup_pct,
        distance_to_resistance_pct=dist_res_pct,
    )


def compute_daily_technicals(bars: List[PriceBar]) -> List[Dict[str, float]]:
    """Compute strictly causal daily technical indicators aligned index-for-index with bars."""
    n = len(bars)
    closes = np.array([b.close for b in bars], dtype=float)
    highs = np.array([b.high for b in bars], dtype=float)
    lows = np.array([b.low for b in bars], dtype=float)
    vols = np.array([b.volume for b in bars], dtype=float)

    log_rets = np.zeros(n)
    log_rets[1:] = np.log(closes[1:] / np.maximum(closes[:-1], 1e-8))

    out: List[Dict[str, float]] = []
    for i in range(n):
        ret_1d = float(log_rets[i])
        ret_5d = float(np.log(closes[i] / closes[max(0, i - 5)])) if i >= 5 else float(np.sum(log_rets[: i + 1]))

        # RSI-14
        start_r = max(1, i - 13)
        diffs = np.diff(closes[start_r - 1 : i + 1]) if i >= 1 else np.array([0.0])
        gains = np.mean(np.maximum(diffs, 0.0)) if len(diffs) else 0.0
        losses = np.mean(np.maximum(-diffs, 0.0)) if len(diffs) else 0.0
        if losses < 1e-9:
            rsi = 70.0 if gains > 0 else 50.0
        else:
            rs = gains / losses
            rsi = 100.0 - (100.0 / (1.0 + rs))

        # ATR-14
        tr_vals = []
        for j in range(max(1, i - 13), i + 1):
            tr = max(
                highs[j] - lows[j],
                abs(highs[j] - closes[j - 1]),
                abs(lows[j] - closes[j - 1]),
            )
            tr_vals.append(tr)
        atr_14 = float(np.mean(tr_vals)) if tr_vals else float(highs[i] - lows[i])

        # 10d Volatility & Volume Ratio
        vol_window = log_rets[max(1, i - 9) : i + 1]
        vol_10d = float(np.std(vol_window)) if len(vol_window) >= 2 else 0.015

        vol_hist = vols[max(0, i - 19) : i + 1]
        vol_ratio = float(vols[i] / max(np.mean(vol_hist), 1.0))

        # Bollinger z-score (20d)
        c_win = closes[max(0, i - 19) : i + 1]
        c_std = float(np.std(c_win))
        bb_z = float((closes[i] - np.mean(c_win)) / c_std) if c_std > 1e-8 else 0.0

        out.append(
            {
                "ret_1d": ret_1d,
                "ret_5d": ret_5d,
                "rsi_14": float(rsi),
                "atr_14": float(atr_14),
                "atr_pct": float(atr_14 / max(closes[i], 1e-8)),
                "volatility_10d": vol_10d,
                "volume_ratio": float(np.clip(vol_ratio, 0.2, 5.0)),
                "bb_zscore": float(np.clip(bb_z, -3.5, 3.5)),
            }
        )
    return out
