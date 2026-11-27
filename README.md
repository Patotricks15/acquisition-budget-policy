# LT06 — Acquisition budget policy

Maximum customer acquisition cost (CAC) per value quartile, derived from discounted customer lifetime value (CLV) on real data.

**Data:** Online Retail II (UCI), a real UK online retailer's transactions, 2009-12 to 2011-12. Cancellations and returns are removed. Observation window: 2009-12-01 to 2010-12-01. Holdout: 2010-12-01 to 2011-12-01. The model is the LT02 BG/NBD + Gamma-Gamma fit on 4,266 customers.

## Assumptions the data does not supply (read first)

These numbers are not in the data. Every result below depends on them.

| Assumption | Base | Swept over | Source |
|---|---|---|---|
| Gross margin on revenue | 30% | 10–50% | **Assumption, not verified.** No cost data in the dataset. |
| Annual discount rate | 10% | 0–20% | Assumption. |
| Retention cost per customer per year | 0 | 0–500 | Assumption. The base is 0 because no retention spend data exists. |
| Purchase calibration | 1.0 (model as is) | 0.67 scenario | LT02 holdout ratio, observed 2.90 / expected 4.33 purchase days. The scenario is fit on the same holdout, so it is not out-of-sample. |

If you have the real gross margin and retention spend, replace the base values in the notebook. The grid shows how the answer moves.

## Method

1. Fit BG/NBD (purchase frequency) and Gamma-Gamma (spend per purchase) on the observation window.
2. Get monthly expected purchases over 24 months from differences of the BG/NBD cumulative curve.
3. Discounted CLV per customer: `CLV = Σ_k E[purchases_k] · spend · (1 + d)^(−k/12)`, with k = 1..24. This is revenue, not margin.
4. Maximum CAC per quartile: `max CAC = margin · mean(CLV in quartile) − retention PV`. Retention PV is the monthly cost discounted over the horizon.
5. Validation: Spearman correlation between predicted 24-month CLV and realised holdout revenue, and predicted vs realised per quartile.

The policy covers existing customers at the observation cutoff. It is a ceiling for acquiring customers like them, not a forecast for new customers, who are typically less valuable.

## Results

Base case: margin 30%, discount 10%, retention 0, no calibration.

| Quartile (by predicted CLV) | Customers | Mean predicted CLV | Mean realised holdout revenue (12 mo) | Max CAC |
|---|---|---|---|---|
| Q1 lowest | 1,067 | 854 | 305 | 256 |
| Q2 | 1,066 | 1,675 | 425 | 502 |
| Q3 | 1,067 | 2,686 | 770 | 806 |
| Q4 highest | 1,066 | 10,304 | 5,244 | 3,091 |

- **Validation:** Spearman(24-month CLV, holdout revenue) = 0.58. Ranking works.
- **Calibration is off in the lower quartiles.** Predicted 24-month CLV is about 1.4–2.0× the realised 12-month revenue per year for Q1–Q3 (854 / 2 = 427 vs 305; 1,675 / 2 = 838 vs 425; 2,686 / 2 = 1,343 vs 770). The horizon differs and the discount is applied, so this is a rough comparison. Q4 is close: about 5,150 per year vs 5,244 realised. This is consistent with the LT02 overprediction, and Q1–Q3 max CAC is likely too high.
- **Concentration:** Q4 customers account for 78% of holdout revenue. The policy is mostly a decision about the top quartile.
- **Calibration scenario (0.67):** Max CAC scales linearly, to about 172 / 337 / 540 / 2,071 for Q1–Q4.
- **Retention cost is the threshold that matters.** At discount 10%, retention cost 100/year makes Q1 negative in 40% of margin-by-discount grid cells, and Q2 in 20%. At 500/year, Q1 and Q2 are negative in every cell, and Q3 in 60%. Q4 is never negative in that grid. Retention cost of 0–10 never binds.

Full grid: [reports/lt06_sensitivity.csv](reports/lt06_sensitivity.csv). Summary: [reports/lt06_summary.json](reports/lt06_summary.json). Base table: [reports/lt06_max_cac_base.csv](reports/lt06_max_cac_base.csv).

## Key charts

![Maximum CAC by quartile, base vs calibrated purchases](reports/figures/lt06_fig1_max_cac_by_quartile.png)

**Figure 1. Maximum CAC by quartile, base vs 0.67 calibrated purchases.** The policy is mostly a decision about Q4 (3,091 base). Calibration cuts every quartile by a third, so the ceiling moves with the purchase assumption.

![Predicted vs realised revenue by quartile](reports/figures/lt06_fig2_predicted_vs_realised.png)

**Figure 2. Predicted 24-month discounted CLV vs realised 12-month holdout revenue, by quartile.** Q4 is close to its realised value, while Q1–Q3 are well above it, so their max CAC is likely too high. The horizons differ, so read this as a rough check.

![Maximum CAC vs retention cost](reports/figures/lt06_fig3_retention_threshold.png)

**Figure 3. Maximum CAC vs retention cost per customer per year (margin 30%, discount 10%).** Retention cost of 10 or less does not bind, but at 100 Q1 falls to about 75, and by 500 Q1 and Q2 are negative. Q4 stays positive across the range.

## Limits

- Margin and retention costs are assumptions. The 30% base margin is a placeholder.
- The calibration factor is fit on the holdout it is then applied to. It is a sensitivity scenario only.
- The 24-month horizon and 12/12 windows are my choices, not from the plan. The first 12-month window is also the one where LT02 showed overprediction and a failed stability check.
- Customers are existing buyers. The result does not transfer directly to acquisition of new customers.

## Reproduce

```bash
make install
make reproduce   # tests + notebook on the local Online Retail II copy
```

Set `CLV_DATA_PATH` to the CSV location if it is not at `~/.local/share/clv-data/online-retail-ii/online_retail_II.csv`. Data is not in the repo.

## Layout

```
src/cac_policy/   data.py, rfm.py, probabilistic.py (from LT02), policy.py (discounting, max CAC, quartiles)
tests/            unit tests for the policy formulas
notebooks/        lt06_acquisition_budget.py (jupytext) and .ipynb
reports/          sensitivity grid, summary, base table, figures/ (PNG charts from the notebook)
```

## Licence

Online Retail II is provided by the UCI Machine Learning Repository. Check the dataset's licence terms before reuse.
