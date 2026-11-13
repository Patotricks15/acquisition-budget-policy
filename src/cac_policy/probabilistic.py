"""BG/NBD purchase model and Gamma-Gamma spend model (LT02)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter


@dataclass
class ProbabilisticCLV:
    bgf: BetaGeoFitter
    ggf: GammaGammaFitter
    spend_fallback: float


def lifetimes_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    """Convert the RFM table to the lifetimes convention.

    BG/NBD measures recency as the span between first and last purchase
    (zero for one-time buyers) and T as the age since the first purchase.
    """
    return pd.DataFrame(
        {
            "frequency": rfm["frequency"],
            "recency": (rfm["last_day"] - rfm["first_day"]).dt.days,
            "T": rfm["T_days"],
            "monetary_value": rfm["monetary_avg"],
        },
        index=rfm.index,
    )


def fit_probabilistic(rfm: pd.DataFrame) -> ProbabilisticCLV:
    """Fit BG/NBD on all observed customers and Gamma-Gamma on repeat buyers only."""
    summary = lifetimes_summary(rfm)
    bgf = BetaGeoFitter()
    bgf.fit(summary["frequency"], summary["recency"], summary["T"])
    repeaters = summary[summary["frequency"] > 0]
    ggf = GammaGammaFitter()
    ggf.fit(repeaters["frequency"], repeaters["monetary_value"])
    return ProbabilisticCLV(bgf=bgf, ggf=ggf, spend_fallback=float(rfm["monetary_avg"].mean()))


def expected_purchases(model: ProbabilisticCLV, rfm: pd.DataFrame, horizon_days: int) -> np.ndarray:
    """Expected number of purchase days in the next ``horizon_days`` days."""
    summary = lifetimes_summary(rfm)
    values = model.bgf.conditional_expected_number_of_purchases_up_to_time(
        horizon_days, summary["frequency"], summary["recency"], summary["T"]
    )
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("BG/NBD returned non-finite purchase predictions; check the fitted parameters")
    return np.clip(values, 0.0, None)


def expected_spend(model: ProbabilisticCLV, rfm: pd.DataFrame) -> np.ndarray:
    """Expected spend per purchase. Customers with no repeat purchase get the population mean."""
    summary = lifetimes_summary(rfm)
    spend = np.full(len(summary), model.spend_fallback, dtype=float)
    repeat = (summary["frequency"] > 0).to_numpy()
    if repeat.any():
        subset = summary.loc[repeat]
        spend[repeat] = np.asarray(
            model.ggf.conditional_expected_average_profit(subset["frequency"], subset["monetary_value"]),
            dtype=float,
        )
    return spend


def predict_value(model: ProbabilisticCLV, rfm: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """Expected purchases, expected spend and expected holdout value (undiscounted revenue)."""
    purchases = expected_purchases(model, rfm, horizon_days)
    spend = expected_spend(model, rfm)
    return pd.DataFrame(
        {
            "expected_purchases": purchases,
            "expected_spend": spend,
            "expected_value": purchases * spend,
        },
        index=rfm.index,
    )
