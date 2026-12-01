"""Lightweight population stability monitoring (PSI)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def population_stability_index(
    reference: pd.Series, current: pd.Series, bins: int = 10
) -> float:
    """Compute PSI with reference quantile bins; epsilon avoids log(0)."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if len(ref) < 2 or len(cur) < 2:
        raise ValueError("PSI requires at least two non-null observations per sample.")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        low, high = float(np.min(ref)), float(np.max(ref))
        edges = np.linspace(low - 1e-6, high + 1e-6, bins + 1)
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    epsilon = 1e-6
    ref_pct = np.clip(ref_counts / ref_counts.sum(), epsilon, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for column in columns:
        psi = population_stability_index(reference[column], current[column])
        rows.append({
            "feature": column,
            "psi": psi,
            "status": "stable" if psi < 0.10 else "watch" if psi < 0.25 else "investigate",
        })
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
