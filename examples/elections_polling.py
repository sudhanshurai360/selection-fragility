"""Election forecasting — is one pollster really the most accurate, or one wave year?

Scenario: 14 statewide races, absolute error on the final margin (percentage points; lower is better)
for four election forecasters. One forecaster has the best average, but a single wave election — where
most models missed and one got lucky — carries the lead. This example also shows the "selection as
election" angle: the model that wins on the *average* (score winner) can differ from the one that
wins the *most races* (plurality winner).

Run:  python examples/elections_polling.py       (after `pip install selection-fragility`)
"""
import numpy as np

from selection_fragility import LossPanel, report

rng = np.random.default_rng(11)
races = [f"{y}-{st}" for y in (2018, 2020, 2022) for st in ("AZ", "GA", "NV", "PA", "WI")][:14]
T = len(races)

# four forecasters that are close on typical races
base = 3.0 + 0.8 * rng.standard_normal(T)
poll_avg = np.abs(base + 0.5 * rng.standard_normal(T))
model_a = np.abs(base + 0.5 * rng.standard_normal(T))
model_b = np.abs(base + 0.5 * rng.standard_normal(T))
fundamentals = np.abs(base + 0.5 * rng.standard_normal(T))

# a wave year (index 6): everyone misses badly except `fundamentals`, which carries its average down
wave = 6
poll_avg[wave] = 11.0
model_a[wave] = 9.5
model_b[wave] = 10.2
fundamentals[wave] = 2.0

L = {"poll_avg": poll_avg, "model_a": model_a, "model_b": model_b, "fundamentals": fundamentals}

panel = LossPanel.from_losses(L, labels=races)
print(report(panel))

print(
    """
HOW TO READ THIS
  `fundamentals` posts the best average error, but PIVOT shows a small k*: drop the single wave race
  and the pooled winner changes. Watch the LEADERBOARD's "periods won" column too — the model that
  wins the *most* individual races need not be the one with the best *average*, and when those two
  disagree the "best forecaster" claim is fragile. The Model Confidence Set, not the ranking, is the
  defensible summary over 14 races.
"""
)
