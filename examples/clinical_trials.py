"""Clinical risk models — would the "best" model survive dropping one trial site?

Scenario: a multi-site study evaluating three clinical risk-prediction models across 18 sites, scored
by Brier score (lower is better). One model has the best pooled score, but if its advantage comes
from a single site, the choice is fragile — the medical analog of the clinical "Fragility Index"
(how few events need to change to flip a trial's conclusion), here applied to *model selection*
rather than to a significance test.

Run:  python examples/clinical_trials.py          (after `pip install selection-fragility`)
"""
import numpy as np

from selection_fragility import LossPanel, report

rng = np.random.default_rng(5)
sites = [f"site_{i:02d}" for i in range(1, 19)]  # 18 sites
T = len(sites)

# across most sites `logistic` is quietly the best by a hair; gradient_boost is a close second
base = 0.18 + 0.012 * rng.standard_normal(T)
logistic = np.abs(base - 0.006 + 0.004 * rng.standard_normal(T))
gradient_boost = np.abs(base + 0.004 + 0.004 * rng.standard_normal(T))
neural_net = np.abs(base + 0.012 + 0.004 * rng.standard_normal(T))

# one site (index 9) with an unusual case mix: gradient_boost calibrates far better there, and that
# single site is what pulls its pooled Brier score below logistic's
pivot_site = 9
logistic[pivot_site] = 0.36
neural_net[pivot_site] = 0.37
gradient_boost[pivot_site] = 0.09

L = {"logistic": logistic, "gradient_boost": gradient_boost, "neural_net": neural_net}

panel = LossPanel.from_losses(L, labels=sites)
print(report(panel))

print(
    """
HOW TO READ THIS
  `gradient_boost` wins on the pooled Brier score, but PIVOT reports a small k* with one site as the
  responsible period: drop that single site and the "best model" changes. For a model that may guide
  care, that is a red flag — the pooled win is an artifact of one site's case mix, not evidence of a
  model that generalizes. The Model Confidence Set, which keeps the tied models, is the safe basis for
  the deployment decision; prefer external validation before choosing on this evidence.
"""
)
