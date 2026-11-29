"""Pairwise relation classification shared by the paper's Relationator and trig_rl's DTM builder.

Priority (as in the paper): synergy (both high) -> bottleneck (both low) -> tilt (one dimension
tends to exceed the other on the trade-off region) -> dispersion (weak correlation) -> undefined.

`classify_pair` is the paper's rule with absolute score thresholds. `classify_pair_calibrated` is
the judge-independent version used by trig_rl: scores are first mapped to percentiles of their own
dimension (`reference_quantiles` / `to_percentile`), so "high" and "low" mean the top and bottom
share of that dimension, and a region counts when it holds `lift` times the share expected if the
two dimensions were independent.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy import stats

THRESHOLDS: Dict[str, float] = dict(
    synergy=0.8,            # both scores above this -> synergy region
    bottleneck=0.5,         # both scores below this -> bottleneck region
    synergy_density=0.4,    # share of points in the synergy region needed
    bottleneck_density=0.4, # share of points in the bottleneck region needed
    dominance_ratio=1.5,    # |above| / |below| the regression line on the trade-off region
    tradeoff_corr=0.7,      # correlation below this -> dispersion
)
NAME_TO_CODE = {"synergy": 0, "dispersion": 1, "tilt_a": 2, "tilt_b": -2, "bottleneck": 3, "undefined": -1}


def spearman(s1, s2) -> float:
    if np.std(s1) == 0 or np.std(s2) == 0:
        return 0.0
    return float(stats.spearmanr(s1, s2)[0])


def classify_pair(s1: np.ndarray, s2: np.ndarray, thresholds: Optional[Dict[str, float]] = None,
                  corr_fn: Callable = spearman) -> Tuple[str, Optional[int], dict]:
    """Return (relation, dominant_index, info). dominant_index is 0 or 1 for ``tilt`` (which of
    the two dimensions tends to win), else None."""
    thr = {**THRESHOLDS, **(thresholds or {})}
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    syn = (s1 > thr["synergy"]) & (s2 > thr["synergy"])
    bot = (s1 < thr["bottleneck"]) & (s2 < thr["bottleneck"])
    other = ~(syn | bot)
    rho = corr_fn(s1, s2)
    info = {"n": int(len(s1)), "mean_a": round(float(s1.mean()), 2), "mean_b": round(float(s2.mean()), 2),
            "synergy_density": round(float(syn.mean()), 2), "bottleneck_density": round(float(bot.mean()), 2),
            "corr": round(rho, 2)}
    if info["synergy_density"] >= thr["synergy_density"]:
        return "synergy", None, info
    if info["bottleneck_density"] >= thr["bottleneck_density"]:
        return "bottleneck", None, info
    if other.sum() >= 10:
        x, y = s1[other], s2[other]
        slope, intercept = np.polyfit(x, y, 1)
        above = int((y > slope * x + intercept).sum())
        below = int(len(y) - above)
        ratio = max(above, below) / max(1, min(above, below))
        info.update({"above": above, "below": below, "ratio": round(float(ratio), 2)})
        if ratio > thr["dominance_ratio"]:
            # more points above the line: dim B exceeds what A predicts -> B dominates (index 1)
            return "tilt", (1 if above > below else 0), info
    if rho < thr["tradeoff_corr"]:
        return "dispersion", None, info
    return "undefined", None, info


CALIBRATED: Dict[str, float] = dict(
    q_low=1 / 3,            # percentile below this -> low for that dimension
    q_high=2 / 3,           # percentile above this -> high
    lift=2.0,               # region share needed, as a multiple of the share under independence
    dominance_ratio=1.5,    # (A high, B low) share over (A low, B high) share, or the inverse
    tradeoff_corr=0.7,      # correlation below this -> dispersion
)
_GRID = np.linspace(0.0, 1.0, 101)


def reference_quantiles(scores) -> np.ndarray:
    """101-point quantile table of one dimension's scores (the percentile lookup)."""
    return np.quantile(np.asarray(scores, float), _GRID)


def to_percentile(x, quantiles) -> np.ndarray:
    return np.interp(np.asarray(x, float), np.asarray(quantiles, float), _GRID)


def region_stats(u1, u2, thresholds: Optional[Dict[str, float]] = None, corr_fn: Callable = spearman) -> dict:
    """Unrounded shares of the four corner regions of the percentile square, and the correlation."""
    thr = {**CALIBRATED, **(thresholds or {})}
    u1, u2 = np.asarray(u1, float), np.asarray(u2, float)
    lo, hi = thr["q_low"], thr["q_high"]
    return {"synergy_density": float(((u1 > hi) & (u2 > hi)).mean()), "bottleneck_density": float(((u1 < lo) & (u2 < lo)).mean()),
            "a_high_b_low": float(((u1 > hi) & (u2 < lo)).mean()), "a_low_b_high": float(((u1 < lo) & (u2 > hi)).mean()),
            "corr": float(corr_fn(u1, u2))}


def label_from_stats(st: dict, thresholds: Optional[Dict[str, float]] = None) -> Tuple[str, Optional[int]]:
    """(relation, dominant_index) from `region_stats` output (or a blend of several)."""
    thr = {**CALIBRATED, **(thresholds or {})}
    lo, hi, lift = thr["q_low"], thr["q_high"], thr["lift"]
    if st["synergy_density"] >= lift * (1 - hi) ** 2:
        return "synergy", None
    if st["bottleneck_density"] >= lift * lo ** 2:
        return "bottleneck", None
    a_wins, b_wins = st["a_high_b_low"], st["a_low_b_high"]
    if max(a_wins, b_wins) >= lift * (1 - hi) * lo and max(a_wins, b_wins) > thr["dominance_ratio"] * min(a_wins, b_wins):
        return "tilt", (0 if a_wins > b_wins else 1)
    return ("dispersion" if st["corr"] < thr["tradeoff_corr"] else "undefined"), None


def classify_pair_calibrated(u1: np.ndarray, u2: np.ndarray, thresholds: Optional[Dict[str, float]] = None,
                             corr_fn: Callable = spearman) -> Tuple[str, Optional[int], dict]:
    """Same output as `classify_pair`, on per-dimension percentiles u1, u2 in [0, 1]. Tilt is read
    from the two trade-off corners: A high while B low (A dominates, index 0) against the reverse."""
    st = region_stats(u1, u2, thresholds, corr_fn)
    rel, dom = label_from_stats(st, thresholds)
    info = {"n": int(len(u1)), "pct_a": round(float(np.mean(u1)), 2), "pct_b": round(float(np.mean(u2)), 2),
            **{k: round(v, 2) for k, v in st.items()}}
    return rel, dom, info
