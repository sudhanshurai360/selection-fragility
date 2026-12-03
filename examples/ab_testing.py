"""A/B testing — did a variant really win, or did one bad day decide it?

Scenario: three website variants measured over 21 days, scored by a daily cost metric (e.g. average
cost per conversion; lower is better). One variant has the best average, but online experiments are
exposed to day-level shocks — an outage, a traffic spike, a bad deploy — and a single anomalous day
can decide which variant "wins." k* tells you how many days the result can survive losing.

Run:  python examples/ab_testing.py               (after `pip install selection-fragility`)
"""
import numpy as np

from selection_fragility import LossPanel, report

rng = np.random.default_rng(23)
days = [f"day_{d:02d}" for d in range(1, 22)]  # 21 days
T = len(days)

# on normal days `control` is quietly the cheapest; variant_c is close behind
base = 4.15 + 0.18 * rng.standard_normal(T)
control = np.abs(base - 0.09 + 0.10 * rng.standard_normal(T))
variant_b = np.abs(base + 0.06 + 0.10 * rng.standard_normal(T))
variant_c = np.abs(base + 0.02 + 0.10 * rng.standard_normal(T))

# one outage day (index 13) that hammered control and variant_b but spared variant_c -- and that
# single day is the only reason variant_c ends up with the best average
outage = 13
control[outage] = 11.0
variant_b[outage] = 10.2
variant_c[outage] = 3.5

L = {"control": control, "variant_b": variant_b, "variant_c": variant_c}

panel = LossPanel.from_losses(L, labels=days)
print(report(panel))

print(
    """
HOW TO READ THIS
  `variant_c` posts the best average cost, but PIVOT shows k*=1 with the outage day as the responsible
  period: that single day decided the test. Note the LEADERBOARD's "periods won" — `control` actually
  wins the most individual days, so the day-by-day (plurality) winner and the average (score) winner
  disagree. Shipping `variant_c` here would be shipping an outage artifact. The right call is to run the
  experiment longer (or exclude the outage with a pre-registered rule), not to crown a winner from 21
  noisy days.
"""
)
