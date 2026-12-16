"""Binned evaluation: recognition quality as a function of ego-motion magnitude.

Core diagnostic of the paper:
  P1 (pollution): verb AP falls as ego-motion magnitude rises, instrument AP flat.
Implemented as multi-label AP computed per ego-motion bin (numpy only).
"""

from __future__ import annotations

import numpy as np


def multilabel_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mean average precision over columns (classes), macro average.

    y_true : (N, C) binary; scores : (N, C) real. NaN-safe: drops empty classes.
    """
    aps = []
    for c in range(y_true.shape[1]):
        t, s = y_true[:, c], scores[:, c]
        if t.sum() == 0:
            continue
        order = np.argsort(-s)
        t = t[order]
        precision = np.cumsum(t) / (np.arange(len(t)) + 1)
        aps.append(float((precision * t).sum() / t.sum()))
    return float(np.mean(aps)) if aps else float("nan")


def bin_by_ego(ego: np.ndarray, n_bins: int = 5,
               quantile: bool = True) -> np.ndarray:
    """Assign each frame a bin index by its ego-motion magnitude.

    Frames with NaN ego are assigned bin -1 (excluded from curves).
    """
    bins = np.full(len(ego), -1, dtype=int)
    valid = np.isfinite(ego)
    if valid.sum() < n_bins:
        return bins
    v = ego[valid]
    edges = np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1]) if quantile \
        else np.linspace(v.min(), v.max(), n_bins + 1)[1:-1]
    bins[valid] = np.searchsorted(edges, v, side="right")
    return bins


def binned_ap_table(y_true: np.ndarray, scores: np.ndarray, ego: np.ndarray,
                    n_bins: int = 5) -> list[dict]:
    """Return rows: bin, count, ego_range, AP. NaN-ego frames excluded."""
    bins = bin_by_ego(ego, n_bins)
    rows = []
    for b in range(n_bins):
        sel = bins == b
        if sel.sum() < 5:  # not enough samples for a stable AP
            rows.append({"bin": b, "count": int(sel.sum()),
                         "ego_lo": np.nan, "ego_hi": np.nan, "ap": np.nan})
            continue
        e = ego[sel]
        rows.append({"bin": b, "count": int(sel.sum()),
                     "ego_lo": float(e.min()), "ego_hi": float(e.max()),
                     "ap": multilabel_ap(y_true[sel], scores[sel])})
    return rows
