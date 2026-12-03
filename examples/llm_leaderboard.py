"""LLM leaderboards — is the #1 model really best, or best on a handful of tasks?

Scenario: five language models evaluated on 12 benchmark tasks, scored by per-task loss (1 - accuracy;
lower is better). One model tops the average leaderboard, but if a couple of tasks are carrying the
ranking, the "#1" is a fragile artifact — the same concern raised for public LLM leaderboards, where
the reported winner is often statistically indistinguishable from several others. This package gives
two formal answers: the Model Confidence Set (the set of plausibly-best models) and k* (how few tasks
you would delete to flip the top model).

Run:  python examples/llm_leaderboard.py          (after `pip install selection-fragility`)
"""
import numpy as np

from selection_fragility import LossPanel, report

rng = np.random.default_rng(17)
tasks = [
    "arc", "hellaswag", "mmlu", "truthfulqa", "winogrande", "gsm8k",
    "humaneval", "mbpp", "bbh", "math", "ifeval", "musr",
]  # 12 benchmark tasks
T = len(tasks)

# four models clustered very close on most tasks + one clearly weaker
base = 0.38 + 0.04 * rng.standard_normal(T)
model_w = np.abs(base + 0.02 * rng.standard_normal(T))
model_x = np.abs(base + 0.02 * rng.standard_normal(T))
model_y = np.abs(base + 0.02 * rng.standard_normal(T))
model_z = np.abs(0.46 + 0.04 * rng.standard_normal(T))

# two coding tasks (indices 6, 7) where model_w is far ahead -> it wins the average leaderboard
model_w[6] = 0.08
model_w[7] = 0.10
model_x[6], model_y[6], model_z[6] = 0.41, 0.39, 0.50
model_x[7], model_y[7], model_z[7] = 0.40, 0.42, 0.49

L = {"model_w": model_w, "model_x": model_x, "model_y": model_y, "model_z": model_z}

panel = LossPanel.from_losses(L, labels=tasks)
print(report(panel))

print(
    """
HOW TO READ THIS
  `model_w` tops the average leaderboard, but PIVOT shows a small k*: deleting the one or two coding
  tasks it dominates is enough to flip the ranking (watch which tasks land in "responsible"). The Model
  Confidence Set is the honest headline — a *set* of models that are statistically indistinguishable at
  the top, not a single champion. Report the confidence set and k*, not just the rank-1 row, when a
  leaderboard has only a dozen tasks.
"""
)
