# %% [markdown]
# # LT06 — Acquisition budget policy (maximum CAC from discounted CLV)
#
# Question: given the LT02 probabilistic CLV on real Online Retail II data, what is the most a business could pay to acquire a customer in each value quartile, and how sensitive is that number to the assumptions the data cannot supply?
#
# Data: Online Retail II (UCI), read locally. Observation window: first 12 months. Holdout: the next 12 months. The policy starts at the observation cutoff and runs 24 months forward.
# Assumptions not in the data: gross margin, discount rate, retention cost. Each is stated and swept below.

# %%
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cac_policy.data import load_online_retail, make_windows, split_windows
from cac_policy.policy import (
    cac_by_quartile,
    discount_factors,
    discounted_revenue,
    monthly_expected_purchases,
    quartile_table,
    retention_pv,
)
from cac_policy.probabilistic import expected_purchases, expected_spend, fit_probabilistic
from cac_policy.rfm import build_rfm

DATA_PATH = Path(os.environ.get("CLV_DATA_PATH", Path.home() / ".local/share/clv-data/online-retail-ii/online_retail_II.csv"))
REPORTS = Path("../reports")
REPORTS.mkdir(parents=True, exist_ok=True)

BASE_MARGIN = 0.30
BASE_DISCOUNT = 0.10
BASE_RETENTION_PER_YEAR = 0.0
HORIZON_MONTHS = 24
CALIBRATION_FROM_LT02 = 0.67  # observed / expected purchase days in the 12-month holdout (LT02, reports/lt02_summary.json)

# %% [markdown]
# ## 1. Load, clean, cut, fit

# %%
tx = load_online_retail(DATA_PATH)
windows = make_windows(tx["day"].min(), t_obs_months=12, t_hold_months=12)
obs, hold = split_windows(tx, windows)
print(f"clean rows: {len(tx):,} | customers: {tx['customer_id'].nunique():,} | observation rows {len(obs):,} | holdout rows {len(hold):,}")

# %%
rfm = build_rfm(obs, windows.obs_end)
model = fit_probabilistic(rfm)
print("BG/NBD:", model.bgf.params_.round(4).to_dict())
print("Gamma-Gamma:", model.ggf.params_.round(4).to_dict())

# %% [markdown]
# ## 2. Discounted CLV per customer
#
# Monthly expected purchases come from differences of the BG/NBD cumulative curve. Each purchase is worth the Gamma-Gamma expected spend. Revenue is discounted monthly at the base rate.

# %%
spend = expected_spend(model, rfm)
purchases = monthly_expected_purchases(model, rfm, HORIZON_MONTHS)
v_base = discount_factors(BASE_DISCOUNT, HORIZON_MONTHS)
clv = discounted_revenue(purchases, spend, v_base)
rfm = rfm.assign(clv_discounted_revenue=clv, expected_spend=spend)

# %%
holdout_rev = hold.groupby("customer_id")["revenue"].sum().reindex(rfm.index, fill_value=0.0).to_numpy()
holdout_days = hold.groupby(["customer_id", "day"]).size().groupby(level="customer_id").size()
holdout_days = holdout_days.reindex(rfm.index, fill_value=0).to_numpy(dtype=float)
expected_12m = expected_purchases(model, rfm, 365)
print(f"mean purchase days in holdout: observed {holdout_days.mean():.3f} | expected (365d) {expected_12m.mean():.3f}")

# %% [markdown]
# ## 3. Validation: does predicted value rank customers by realised holdout revenue?
#
# The 24-month CLV is compared with the 12-month realised holdout revenue. The 12-month check is a ranking test only, because the horizons differ.

# %%
from scipy.stats import spearmanr

rho, _ = spearmanr(clv, holdout_rev)
print(f"Spearman(24m discounted CLV, holdout revenue) = {rho:.3f}")
quartile_table(clv, holdout_rev).round(2)

# %% [markdown]
# ## 4. Maximum CAC at the base assumptions

# %%
ret_pv_base = retention_pv(BASE_RETENTION_PER_YEAR, v_base)
base_cac = cac_by_quartile(clv, BASE_MARGIN, ret_pv_base).round(2)
base_cac

# %% [markdown]
# ## 5. Sensitivity grid
#
# Margin 10–50%, discount 0–20%, retention cost 0–500 per customer per year, and a calibration scenario that scales purchases by the LT02 holdout ratio (0.67). Calibration is derived from the same holdout, so this is a scenario, not an out-of-sample estimate. The retention range goes up to 500 so the point where the policy turns negative is visible.

# %%
rows = []
for calibration in [1.0, CALIBRATION_FROM_LT02]:
    for discount in [0.0, 0.10, 0.20]:
        v = discount_factors(discount, HORIZON_MONTHS)
        clv_s = discounted_revenue(purchases, spend, v, calibration=calibration)
        for retention in [0.0, 5.0, 10.0, 100.0, 500.0]:
            ret_pv = retention_pv(retention, v)
            for margin in [0.10, 0.20, 0.30, 0.40, 0.50]:
                tab = cac_by_quartile(clv_s, margin, ret_pv)
                for _, r in tab.iterrows():
                    rows.append(
                        {
                            "calibration": calibration,
                            "discount": discount,
                            "retention_per_year": retention,
                            "margin": margin,
                            "quartile": r["quartile"],
                            "max_cac": r["max_cac"],
                        }
                    )
sensitivity = pd.DataFrame(rows)
sensitivity.to_csv(REPORTS / "lt06_sensitivity.csv", index=False)
print(len(sensitivity), "rows")

# %%
base_only = sensitivity[
    (sensitivity["calibration"] == 1.0)
    & (sensitivity["discount"] == BASE_DISCOUNT)
    & (sensitivity["retention_per_year"] == BASE_RETENTION_PER_YEAR)
    & (sensitivity["margin"] == BASE_MARGIN)
]
assert len(base_only) == 4
grid_table = sensitivity.pivot_table(
    index=["calibration", "discount", "retention_per_year"], columns=["margin", "quartile"], values="max_cac"
).round(0)
grid_table.loc[(1.0, BASE_DISCOUNT, BASE_RETENTION_PER_YEAR)]

# %% [markdown]
# ## 6. Where the policy turns negative
#
# A quartile has a negative maximum CAC when margin times CLV is below the retention cost PV. This is the threshold where the business should not acquire at any price.

# %%
negative_share = (
    sensitivity.assign(negative=sensitivity["max_cac"] < 0)
    .groupby(["calibration", "quartile"])["negative"]
    .mean()
    .round(3)
    .unstack("quartile")
)
negative_share

# %% [markdown]
# ## 7. Save

# %%
base_cac.to_csv(REPORTS / "lt06_max_cac_base.csv", index=False)
summary = {
    "data": "Online Retail II (UCI), local copy",
    "obs_window": [str(windows.obs_start.date()), str(windows.obs_end.date())],
    "holdout_window": [str(windows.obs_end.date()), str(windows.hold_end.date())],
    "customers": int(len(rfm)),
    "horizon_months": HORIZON_MONTHS,
    "assumptions": {
        "margin": BASE_MARGIN,
        "discount_rate_annual": BASE_DISCOUNT,
        "retention_cost_per_customer_per_year": BASE_RETENTION_PER_YEAR,
        "calibration_scenario": CALIBRATION_FROM_LT02,
    },
    "spearman_clv_vs_holdout_revenue": round(float(rho), 4),
    "mean_purchase_days_observed_holdout": round(float(holdout_days.mean()), 4),
    "mean_purchase_days_expected_365d": round(float(expected_12m.mean()), 4),
}
(REPORTS / "lt06_summary.json").write_text(json.dumps(summary, indent=2))
summary

# %% [markdown]
# ## 8. Charts

# %%
import matplotlib.pyplot as plt

FIGURES = REPORTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
quartiles = base_cac["quartile"].tolist()
x = np.arange(len(quartiles))
bar_w = 0.38

# %%
calibrated_cac = (
    sensitivity.query(
        "calibration == @CALIBRATION_FROM_LT02 and discount == @BASE_DISCOUNT"
        " and retention_per_year == @BASE_RETENTION_PER_YEAR and margin == @BASE_MARGIN"
    )
    .set_index("quartile")["max_cac"]
    .reindex(quartiles)
    .to_numpy()
)
fig, ax = plt.subplots(figsize=(8, 4.5))
b1 = ax.bar(x - bar_w / 2, base_cac["max_cac"], bar_w, label="Base (purchases as modelled)")
b2 = ax.bar(x + bar_w / 2, calibrated_cac, bar_w, label=f"Calibrated purchases (x{CALIBRATION_FROM_LT02})")
ax.bar_label(b1, fmt="{:,.0f}")
ax.bar_label(b2, fmt="{:,.0f}")
ax.set_xticks(x, quartiles)
ax.set_ylabel("Maximum CAC")
ax.set_title(f"Maximum CAC by quartile (margin {BASE_MARGIN:.0%}, discount {BASE_DISCOUNT:.0%}, no retention cost)")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "lt06_fig1_max_cac_by_quartile.png", dpi=120)
plt.show()

# %%
qt = quartile_table(clv, holdout_rev)
fig, ax = plt.subplots(figsize=(8, 4.5))
b1 = ax.bar(x - bar_w / 2, qt["mean_pred_clv"], bar_w, label="Predicted 24-month discounted CLV")
b2 = ax.bar(x + bar_w / 2, qt["mean_realised_holdout_revenue"], bar_w, label="Realised 12-month holdout revenue")
ax.bar_label(b1, fmt="{:,.0f}")
ax.bar_label(b2, fmt="{:,.0f}")
ax.set_xticks(x, quartiles)
ax.set_ylabel("Mean revenue per customer")
ax.set_title("Predicted vs realised revenue by quartile (horizons differ)")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "lt06_fig2_predicted_vs_realised.png", dpi=120)
plt.show()

# %%
threshold = sensitivity.query("calibration == 1.0 and discount == @BASE_DISCOUNT and margin == @BASE_MARGIN")
fig, ax = plt.subplots(figsize=(8, 4.5))
for q in quartiles:
    s = threshold[threshold["quartile"] == q].sort_values("retention_per_year")
    ax.plot(s["retention_per_year"], s["max_cac"], marker="o", label=q)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel("Retention cost per customer per year")
ax.set_ylabel("Maximum CAC")
ax.set_title(f"Maximum CAC vs retention cost (margin {BASE_MARGIN:.0%}, discount {BASE_DISCOUNT:.0%})")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES / "lt06_fig3_retention_threshold.png", dpi=120)
plt.show()
