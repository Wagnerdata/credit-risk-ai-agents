"""
Model & data drift utilities — Basel III flavored.

- PSI (Population Stability Index): measures shift in the *score* distribution
  between a reference period (training) and a current period.
  PSI < 0.1: stable.  0.1-0.25: moderate shift.  > 0.25: significant shift.

- CSI (Characteristic Stability Index): same idea but per input feature —
  useful to localize *which* variable is drifting.

These are the standard regulator-accepted drift metrics for PD models.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPS = 1e-6


def _bucket_proportions(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=bins)
    props = counts / max(counts.sum(), 1)
    return np.clip(props, EPS, None)


def psi(reference: np.ndarray | list[float],
        current: np.ndarray | list[float],
        buckets: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.size == 0 or cur.size == 0:
        return 0.0
    quantiles = np.linspace(0, 1, buckets + 1)
    bins = np.unique(np.quantile(ref, quantiles))
    if bins.size < 3:
        return 0.0
    bins[0], bins[-1] = -np.inf, np.inf
    p_ref = _bucket_proportions(ref, bins)
    p_cur = _bucket_proportions(cur, bins)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def csi(reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        features: list[str],
        buckets: int = 10) -> dict[str, float]:
    return {
        f: psi(reference_df[f].dropna().to_numpy(),
               current_df[f].dropna().to_numpy(),
               buckets=buckets)
        for f in features if f in reference_df and f in current_df
    }


@dataclass
class DriftLevel:
    name: str
    threshold_low: float = 0.10
    threshold_high: float = 0.25

    def classify(self, value: float) -> str:
        if value < self.threshold_low: return "stable"
        if value < self.threshold_high: return "moderate"
        return "significant"


def score_distribution(scores: np.ndarray | list[float], buckets: int = 10) -> pd.DataFrame:
    arr = np.asarray(scores, dtype=float)
    if arr.size == 0:
        return pd.DataFrame(columns=["bucket", "lower", "upper", "count", "share"])
    quantiles = np.linspace(0, 1, buckets + 1)
    edges = np.unique(np.quantile(arr, quantiles))
    if edges.size < 3:
        edges = np.linspace(arr.min(), arr.max() + EPS, buckets + 1)
    counts, _ = np.histogram(arr, bins=edges)
    return pd.DataFrame({
        "bucket": range(len(counts)),
        "lower": edges[:-1],
        "upper": edges[1:],
        "count": counts,
        "share": counts / max(counts.sum(), 1),
    })
