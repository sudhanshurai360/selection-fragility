"""Infectious-disease forecasting — did one team really win the season, or one epidemic week?

Scenario: a FluSight-style challenge, 30 weeks of weighted interval score (WIS; lower is better) for
four forecasting teams over a single influenza season. One team edges out the rest on the seasonal
average, but forecast-hub seasons are short (small T) and a season's ranking often turns on the few
hard weeks around the epidemic peak. This is the regime where a single week can decide the "winner."

(Illustrative synthetic data. For a real independent validation on CDC FluSight data, see the
project's research write-ups — this script just shows the shape of the question.)

Run:  python examples/epidemiology_flusight.py    (after `pip install selection-fragility`)
"""
import numpy as np

from selection_fragility import LossPanel, report

rng = np.random.default_rng(3)
weeks = [f"2022-W{w:02d}" for w in range(40, 53)] + [f"2023-W{w:02d}" for w in range(1, 18)]  # 30 wks
T = len(weeks)

# four teams that are statistically close across the baseline weeks
baseline = 120.0 + 12.0 * rng.standard_normal(T)
ensemble = np.abs(baseline + 6.0 * rng.standard_normal(T))
mech_model = np.abs(baseline + 6.0 * rng.standard_normal(T))
ml_model = np.abs(baseline + 6.0 * rng.standard_normal(T))
stat_model = np.abs(baseline + 6.0 * rng.standard_normal(T))

# the epidemic-peak week (index 12): ml_model nails it, the others miss badly -> ml_model wins the mean
peak = 12
ensemble[peak] = 410.0
mech_model[peak] = 380.0
stat_model[peak] = 395.0
ml_model[peak] = 150.0

L = {"ensemble": ensemble, "mech_model": mech_model, "ml_model": ml_model, "stat_model": stat_model}

panel = LossPanel.from_losses(L, labels=weeks)
print(report(panel))

print(
    """
HOW TO READ THIS
  `ml_model` has the lowest average WIS, but PIVOT shows its whole lead rests on the epidemic-peak
  week — a small k* with the peak week as the responsible period. Over a 30-week season the Model
  Confidence Set does not single out one team. The honest season summary is "a set of teams tied,"
  not "ml_model won" — which is exactly how forecast hubs should read a one-season leaderboard.
"""
)
