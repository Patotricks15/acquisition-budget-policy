"""Discounted CLV and maximum acquisition cost per value quartile (LT06).

CLV_i = sum_k E[purchases_ik] * spend_i * v_k,  v_k = (1 + d) ** (-k / 12)     (revenue, discounted)
max CAC_q = margin * mean(CLV_i for i in q) - retention_PV_q
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .probabilistic import ProbabilisticCLV, expected_purchases

QUARTILE_LABELS = ["Q1 lowest", "Q2", "Q3", "Q4 highest"]


def discount_factors(annual_rate: float, n_months: int) -> np.ndarray:
    """Monthly discount factors v_k = (1 + d) ** (-k / 12) for k = 1..n_months, end-of-month timing."""
    if annual_rate < 0:
        raise ValueError("annual discount rate must be non-negative")
    if n_months < 1:
        raise ValueError("n_months must be at least 1")
    k = np.arange(1, n_months + 1, dtype=float)
    return (1.0 + annual_rate) ** (-k / 12.0)


def monthly_expected_purchases(model: ProbabilisticCLV, rfm: pd.DataFrame, n_months: int) -> np.ndarray:
    """Expected purchase days per customer in each of the next `n_months` months, shape (customers, months).

    BG/NBD gives expected purchases up to a horizon, so monthly values are successive differences of the
    cumulative curve. Month boundaries use 365.25 / 12 days.
    """
    days_per_month = 365.25 / 12.0
    cumulative = np.column_stack(
        [expected_purchases(model, rfm, int(round(k * days_per_month))) for k in range(1, n_months + 1)]
    )
    increments = np.diff(cumulative, axis=1, prepend=0.0)
    return np.clip(increments, 0.0, None)


def discounted_revenue(purchases: np.ndarray, spend: np.ndarray, v: np.ndarray, calibration: float = 1.0) -> np.ndarray:
    """Discounted expected revenue per customer.

    `purchases` is (customers, months); `spend` is per customer; `v` is the monthly discount factor.
    `calibration` scales expected purchases (for example, observed / expected from the holdout).
    """
    if purchases.shape[1] != v.shape[0]:
        raise ValueError("purchases and discount factors must cover the same months")
    if calibration < 0:
        raise ValueError("calibration must be non-negative")
    return calibration * (purchases * v[np.newaxis, :]).sum(axis=1) * spend


def retention_pv(annual_cost_per_customer: float, v: np.ndarray) -> float:
    """Present value of a flat per-customer retention cost paid monthly over the horizon."""
    if annual_cost_per_customer < 0:
        raise ValueError("retention cost must be non-negative")
    return float(annual_cost_per_customer / 12.0 * v.sum())


def max_cac(clv_revenue: np.ndarray, margin: float, retention_cost_pv: float) -> np.ndarray:
    """Maximum acquisition cost per customer: margin times discounted revenue, minus retention PV."""
    if not 0.0 <= margin <= 1.0:
        raise ValueError("margin must be between 0 and 1")
    return margin * clv_revenue - retention_cost_pv


def assign_quartiles(clv_revenue: np.ndarray) -> np.ndarray:
    """Equal-count quartiles by CLV; ties are broken by position so each quartile has the same size.

    Returns integer codes 0..3 in the order of QUARTILE_LABELS.
    """
    ranks = pd.Series(clv_revenue).rank(method="first").to_numpy()
    n = len(ranks)
    return np.minimum(((ranks - 1) * 4 // n).astype(int), 3)


def quartile_table(clv_revenue: np.ndarray, realised_revenue: np.ndarray | None = None) -> pd.DataFrame:
    """Per-quartile size and mean predicted CLV; optionally mean realised holdout revenue for comparison."""
    codes = assign_quartiles(clv_revenue)
    rows = []
    for q, label in enumerate(QUARTILE_LABELS):
        mask = codes == q
        row = {"quartile": label, "customers": int(mask.sum()), "mean_pred_clv": float(clv_revenue[mask].mean())}
        if realised_revenue is not None:
            row["mean_realised_holdout_revenue"] = float(realised_revenue[mask].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def cac_by_quartile(
    clv_revenue: np.ndarray, margin: float, retention_cost_pv: float
) -> pd.DataFrame:
    """Maximum CAC per quartile, using the quartile mean of discounted CLV."""
    codes = assign_quartiles(clv_revenue)
    rows = []
    for q, label in enumerate(QUARTILE_LABELS):
        mean_clv = float(clv_revenue[codes == q].mean())
        rows.append(
            {
                "quartile": label,
                "mean_clv_revenue": mean_clv,
                "retention_pv": retention_cost_pv,
                "max_cac": float(max_cac(np.array([mean_clv]), margin, retention_cost_pv)[0]),
            }
        )
    return pd.DataFrame(rows)
