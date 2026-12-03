"""Retail demand forecasting — is the "best" model a real choice, or one promo month?

Scenario: 24 months of forecast error (MASE; lower is better) for four demand-forecasting models.
`gbm` wins on the average, but almost all of its edge comes from a single promotional-spike month
where the seasonal-naive baseline blew up and gbm happened to shine. Delete that one month and the
ranking flips — exactly the kind of fragile "winner" this package is built to expose.

Run:  python examples/forecasting_demand.py      (after `pip install selection-fragility`)
"""
import numpy as np

from selection_fragility import LossPanel, report

rng = np.random.default_rng(7)
months = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]  # 24 monthly periods
T = len(months)

# three genuinely close models + a seasonal-naive baseline that is usually (but not always) worst
common = 0.90 + 0.05 * rng.standard_normal(T)
ets = np.abs(common + 0.02 * rng.standard_normal(T))
arima = np.abs(common + 0.02 * rng.standard_normal(T))
gbm = np.abs(common + 0.02 * rng.standard_normal(T))
seasonal_naive = np.abs(1.05 + 0.06 * rng.standard_normal(T))

# one promotional month (2023-11, index 10): seasonal-naive explodes, gbm happens to do great.
seasonal_naive[10] = 3.2
gbm[10] = 0.55

L = {"seasonal_naive": seasonal_naive, "ets": ets, "arima": arima, "gbm": gbm}

panel = LossPanel.from_losses(L, labels=months)
print(report(panel))

print(
    """
HOW TO READ THIS
  `gbm` has the best average MASE — but PIVOT shows a tiny decision breakdown point: k*=1, meaning
  deleting the single month it names (2023-11) is enough to flip the pooled winner. The VERDICT is
  "not identified" — the Model Confidence Set holds three of the four models — so the lead is NOT
  resolved at this sample size. Decision: don't crown `gbm` on this evidence — treat the top models as
  tied and watch another quarter before switching your production model.
"""
)
