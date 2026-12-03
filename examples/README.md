# Examples

A gallery of short, self-contained scripts that each ask the same question in a different field:
**is the "best" model a real choice, or a fragile artifact of a few periods?**

Every script builds a small, realistic (synthetic) loss panel, runs the one-screen `report()`, and
ends with a plain-English "how to read this." Run any of them after installing the package:

```bash
pip install selection-fragility
python examples/forecasting_demand.py
```

| script | field | the story it tells |
|---|---|---|
| [`llm_leaderboard.py`](llm_leaderboard.py) | LLM evaluation | the #1 model rests on a couple of benchmark tasks; the honest headline is a *set* |
| [`forecasting_demand.py`](forecasting_demand.py) | retail / demand forecasting | the best-average model wins only because of one promo month (k\*=1) |
| [`epidemiology_flusight.py`](epidemiology_flusight.py) | infectious-disease forecasting | a one-season leaderboard turns on the single epidemic-peak week |
| [`elections_polling.py`](elections_polling.py) | election forecasting | the best *average* forecaster isn't the one that wins the most races |
| [`clinical_trials.py`](clinical_trials.py) | clinical risk models | the "best" model flips if you drop a single trial site (a fragility-index analog) |
| [`ab_testing.py`](ab_testing.py) | online A/B testing | one outage day decides the winner, and plurality disagrees with the average |
| [`quickstart.py`](quickstart.py) | — | the minimal `model_confidence_set` + `fragility` demo |

## What you'll see

Each report has four parts — **VERDICT** (is the winner identified — the Model Confidence Set),
**LEADERBOARD** (mean loss, MCS membership, periods won), **RESOLUTION** (observed edge vs. the
minimum detectable edge at this sample size), and **PIVOT** (k\*, the responsible period(s)).

These examples deliberately use **short panels** (a season, a trial, a dozen tasks, a few weeks of
an experiment), so each prints a **small-sample warning** before the report. That is not a problem to
suppress — it is the whole point: short panels are exactly where a leaderboard ranking is most likely
to be a fragile artifact, and the tool says so out loud.

The data here is synthetic and chosen to make the lesson vivid. For an independent validation on a
real public benchmark (CDC FluSight), see the project's research write-ups linked from the main
[README](../README.md).
