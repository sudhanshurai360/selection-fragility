"""Core-API LossPanel acceptance, FIXED 2026-09-07 (round-4 8-lens PyPI-preflight audit).

RENAMED 2026-09-07 (final pre-publish pass): README.md's section documenting these functions was
called "Legacy API" -- a misnomer for a package's first-ever public release, since there is no
prior version for it to be legacy relative to. Renamed to "Core API" throughout (this file included,
its own name and docstring) to say what these functions actually are: the original, lower-level
diagnostics report() and the paper's own results are built on, not a deprecated layer being phased
out.

THE GAP (unchanged from the original 2026-09-07 finding): README.md's "Core API" section lists seven
functions in one sentence -- fragility, decision_breakdown, breakdown_number, winner_stability,
exchangeable_benchmark, pooled_winner, per_period_winner, condorcet_winner/condorcet_status,
mcs/model_confidence_set -- as one family of "original, lower-level diagnostics". An independent
review (fixing identify.py's identified()/mcs_size(), which sit in the separate "Staged v1.0 API"
table) found that within THIS Core API sentence itself, support for LossPanel input was
inconsistent: pooled_winner/decision_breakdown/winner_stability already accepted a LossPanel
directly (via the shared `_unwrap_panel` helper), but
per_period_winner, condorcet_winner, condorcet_status (fragility.py), and model_confidence_set
(mcs.py) did not -- each raised a raw, confusing internal TypeError instead. `mcs()` itself (the raw
T x K matrix engine model_confidence_set wraps) is a genuinely different input contract and is
intentionally excluded from this fix -- it was never documented as accepting a LossPanel.

These tests lock in that all four now accept a LossPanel and agree with the equivalent dict input.
"""
import numpy as np
import pytest

from selection_fragility import (
    LossPanel,
    per_period_winner,
    condorcet_winner,
    condorcet_status,
    model_confidence_set,
    surprise_concentration,
)


@pytest.fixture
def panel_and_dict():
    rng = np.random.default_rng(11)
    data = {
        "a": rng.normal(1.0, 0.2, 18).tolist(),
        "b": rng.normal(1.1, 0.2, 18).tolist(),
        "c": rng.normal(2.0, 0.2, 18).tolist(),
    }
    return LossPanel.from_losses(data), data


def test_per_period_winner_accepts_losspanel(panel_and_dict):
    panel, data = panel_and_dict
    assert per_period_winner(panel) == per_period_winner(data)


def test_per_period_winner_return_ties_matches_too(panel_and_dict):
    panel, data = panel_and_dict
    assert per_period_winner(panel, return_ties=True) == per_period_winner(data, return_ties=True)


def test_per_period_winner_return_ties_type_guard_matches_r():
    """R/fragility.R:166-169: return_ties must be a single logical. A non-boolean (string/int/float)
    previously ran via Python truthiness; now refuses "...must be a single TRUE/FALSE; got <x>." with
    _r_echo mirroring R's format(). bool/np.bool_ run; a length-1 container [True] refuses (R coerces
    c(TRUE) -- documented idiom). The guard is placed after _validate_losses, matching R's order."""
    L = {"a": np.array([1.0, 2, 3, 4]), "b": np.array([2.0, 1, 1, 1])}
    for bad, echo in [("yes", "yes"), (1, "1"), (1.5, "1.5")]:
        with pytest.raises(ValueError,
                           match=rf"return_ties must be a single TRUE/FALSE; got {echo}\.$"):
            per_period_winner(L, return_ties=bad)
    with pytest.raises(ValueError, match=r"single TRUE/FALSE"):
        per_period_winner(L, return_ties=[True])   # length-1 container refused
    # genuine booleans still run (bool + numpy bool)
    assert per_period_winner(L, return_ties=False) == "b"
    assert per_period_winner(L, return_ties=True) == ("b", ["b"])
    assert per_period_winner(L, return_ties=np.bool_(True)) == ("b", ["b"])


def test_condorcet_winner_accepts_losspanel(panel_and_dict):
    panel, data = panel_and_dict
    assert condorcet_winner(panel) == condorcet_winner(data)


def test_condorcet_status_accepts_losspanel(panel_and_dict):
    panel, data = panel_and_dict
    assert condorcet_status(panel) == condorcet_status(data)


def test_model_confidence_set_accepts_losspanel(panel_and_dict):
    panel, data = panel_and_dict
    surv_panel, p_panel = model_confidence_set(panel)
    surv_dict, p_dict = model_confidence_set(data)
    assert surv_panel == surv_dict
    assert p_panel == p_dict


def test_readme_core_api_sentence_functions_all_accept_losspanel_now(panel_and_dict):
    """The specific inconsistency the audit found: pooled_winner/decision_breakdown/winner_stability
    already worked; the other four in the SAME README sentence didn't. This is the completeness
    check -- every function in that sentence must now behave the same way on LossPanel input."""
    from selection_fragility import pooled_winner, decision_breakdown, winner_stability

    panel, data = panel_and_dict
    w = np.ones(len(data["a"]))
    assert pooled_winner(panel) == pooled_winner(data)
    assert decision_breakdown(data, w, pooled_winner(data))[0] == \
           decision_breakdown(panel, w, pooled_winner(panel))[0]
    # winner_stability is stochastic (bootstrap) but seeded -- must match exactly with the same seed
    assert winner_stability(panel, w, n_boot=200, seed=0) == winner_stability(data, w, n_boot=200, seed=0)
    assert per_period_winner(panel) == per_period_winner(data)
    assert condorcet_winner(panel) == condorcet_winner(data)
    assert condorcet_status(panel) == condorcet_status(data)
    assert model_confidence_set(panel)[0] == model_confidence_set(data)[0]


def test_surprise_concentration_accepts_losspanel(panel_and_dict):
    """FOUND AS A FOLLOW-UP (round-4 audit's own reviewer): surprise_concentration() sits in the
    same file, takes the identical {model: array} shape, and was missed by the first pass of this
    fix -- same bug class, same file, immediately after the three now-fixed sibling functions."""
    panel, data = panel_and_dict
    assert surprise_concentration(panel) == surprise_concentration(data)


def test_mcs_raw_matrix_engine_unaffected_by_this_fix():
    """mcs() (the raw T x K matrix engine model_confidence_set wraps) was never meant to accept a
    LossPanel -- confirm it still requires a matrix and this fix didn't change that contract."""
    from selection_fragility import mcs

    rng = np.random.default_rng(12)
    M = rng.normal(1.0, 0.2, (18, 3))
    surv, p = mcs(M)   # must still work on a raw matrix, unchanged
    assert len(surv) >= 1


def test_mcs_f7_refuses_named_containers_but_not_a_dataframe():
    """F-7 (parity, 2026-12-01): mcs() refuses a named container -- a dict or a LossPanel -- with a
    worded pointer to model_confidence_set() (R/mcs.R:109-115), instead of letting np.asarray(dict)
    raw-crash. REGRESSION GUARD (6-agent review, planted-bug lens): the guard must detect by exact TYPE,
    NOT by duck-typing .losses/.labels -- pandas resolves df.losses/df.labels as column attribute-access,
    so a numeric DataFrame whose columns happen to be named "losses"/"labels" must still RUN (R's
    !is.data.frame exclusion runs it), not be false-refused."""
    import pandas as pd
    from selection_fragility import mcs
    from selection_fragility.panel import LossPanel

    rng = np.random.default_rng(0)
    L = {"a": rng.normal(1.0, 0.2, 20), "b": rng.normal(1.1, 0.2, 20), "c": rng.normal(1.2, 0.2, 20)}
    for obj in (L, LossPanel.from_losses(L)):
        with pytest.raises(ValueError, match=r"model_confidence_set\(\)"):
            mcs(obj, B=50)
    # The false-positive this guards against: a DataFrame with columns literally named losses/labels.
    df = pd.DataFrame({"losses": rng.normal(1.0, 0.2, 20), "labels": rng.normal(1.1, 0.2, 20)})
    surv, p = mcs(df, B=50)   # must RUN (coerces like R's as.matrix), not raise
    assert len(surv) >= 1


def test_mcs_refuses_dataframe_with_nonnumeric_column():
    """R/mcs.R:105-111: a DataFrame with any non-numeric column (string/logical/factor -- R's is.numeric
    is FALSE for all three) refuses with the worded 'data.frame column(s) <names> are not numeric;
    mcs() needs a numeric matrix.' BEFORE the matrix coercion, instead of a raw 'could not convert string
    to float'. Multiple bad columns join with ', '; a fully-numeric (incl. int) DataFrame still runs."""
    import pandas as pd
    from selection_fragility import mcs

    rng = np.random.default_rng(0)
    good = rng.normal(1.0, 0.2, 12)
    msg = r"are not numeric; mcs\(\) needs a numeric matrix\."
    with pytest.raises(ValueError, match=r"column\(s\) b " + msg):
        mcs(pd.DataFrame({"a": good, "b": list("xyzwvutsrqpo")}))
    with pytest.raises(ValueError, match=r"column\(s\) b " + msg):  # logical is non-numeric in R
        mcs(pd.DataFrame({"a": good, "b": [True, False] * 6}))
    with pytest.raises(ValueError, match=r"column\(s\) b, d " + msg):  # two bad, joined ", "
        mcs(pd.DataFrame({"a": good, "b": list("xyzwvutsrqpo"),
                          "d": pd.Categorical(list("pq") * 6)}))
    # fully numeric (int + double) still runs
    surv, p = mcs(pd.DataFrame({"a": np.arange(12), "b": np.linspace(1, 2, 12)}), B=50)
    assert len(surv) >= 1
    # a complex column is non-numeric in R (is.numeric(complex)=FALSE); must REFUSE, not silently drop
    # the imaginary part and run.
    cdf = pd.DataFrame({"a": rng.normal(1.0, 0.2, 12)})
    cdf["b"] = rng.normal(1.1, 0.2, 12) + 1j * rng.normal(0, 0.2, 12)
    with pytest.raises(ValueError, match=r"column\(s\) b " + msg):
        mcs(cdf)
    # DUPLICATE column names: a fully-numeric frame must RUN (R's vapply is positional/dup-safe); the
    # check must iterate positionally, not via L[c] label-lookup (which returns a sub-DataFrame on dups).
    dup = pd.DataFrame(rng.normal(1.0, 0.2, (20, 3)), columns=["a", "a", "c"])
    surv, p = mcs(dup, B=50)
    assert len(surv) >= 1
