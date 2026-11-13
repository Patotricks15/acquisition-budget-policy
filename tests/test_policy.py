import numpy as np
import pandas as pd
import pytest

from cac_policy.policy import (
    assign_quartiles,
    cac_by_quartile,
    discount_factors,
    discounted_revenue,
    max_cac,
    quartile_table,
    retention_pv,
)


def test_discount_factors_match_annual_rate_after_twelve_months():
    v = discount_factors(0.10, 12)
    assert v[-1] == pytest.approx(1 / 1.10)
    assert len(v) == 12
    assert np.all(np.diff(v) < 0)


def test_zero_discount_rate_gives_unit_factors():
    assert np.allclose(discount_factors(0.0, 24), 1.0)


def test_negative_discount_rate_rejected():
    with pytest.raises(ValueError):
        discount_factors(-0.01, 12)


def test_discounted_revenue_without_discount_is_purchases_times_spend():
    purchases = np.array([[0.5, 0.5], [1.0, 0.0]])
    spend = np.array([10.0, 20.0])
    v = np.ones(2)
    assert np.allclose(discounted_revenue(purchases, spend, v), [10.0, 20.0])


def test_calibration_scales_revenue_linearly():
    purchases = np.array([[1.0, 1.0, 1.0]])
    spend = np.array([5.0])
    v = discount_factors(0.1, 3)
    base = discounted_revenue(purchases, spend, v)
    scaled = discounted_revenue(purchases, spend, v, calibration=0.67)
    assert scaled == pytest.approx(0.67 * base)


def test_mismatched_months_rejected():
    with pytest.raises(ValueError):
        discounted_revenue(np.ones((2, 3)), np.ones(2), np.ones(4))


def test_retention_pv_is_monthly_cost_discounted():
    v = np.ones(12)
    assert retention_pv(12.0, v) == pytest.approx(12.0)
    assert retention_pv(0.0, v) == 0.0


def test_max_cac_subtracts_retention_after_margin():
    clv = np.array([100.0, 200.0])
    assert np.allclose(max_cac(clv, 0.3, 5.0), [25.0, 55.0])


def test_max_cac_falls_with_margin_and_retention():
    clv = np.array([100.0])
    assert max_cac(clv, 0.5, 0.0)[0] > max_cac(clv, 0.3, 0.0)[0]
    assert max_cac(clv, 0.3, 0.0)[0] > max_cac(clv, 0.3, 10.0)[0]


def test_invalid_margin_rejected():
    with pytest.raises(ValueError):
        max_cac(np.array([1.0]), 1.5, 0.0)


def test_quartiles_are_equal_size_and_ordered():
    clv = np.arange(1, 41, dtype=float)
    codes = assign_quartiles(clv)
    counts = np.bincount(codes, minlength=4)
    assert counts.tolist() == [10, 10, 10, 10]
    assert clv[codes == 0].max() < clv[codes == 3].min()


def test_quartile_table_reports_realised_revenue_when_given():
    clv = np.arange(1, 9, dtype=float)
    realised = clv * 2
    table = quartile_table(clv, realised)
    assert table["customers"].tolist() == [2, 2, 2, 2]
    assert "mean_realised_holdout_revenue" in table.columns


def test_cac_by_quartile_uses_quartile_mean_clv():
    clv = np.arange(1, 9, dtype=float)
    table = cac_by_quartile(clv, margin=0.5, retention_cost_pv=1.0).set_index("quartile")
    assert table.loc["Q1 lowest", "mean_clv_revenue"] == pytest.approx(1.5)
    assert table.loc["Q1 lowest", "max_cac"] == pytest.approx(0.5 * 1.5 - 1.0)
    assert table["max_cac"].is_monotonic_increasing
