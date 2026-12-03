"""E21 (parity/PARITY.md section 8.4): uniform loss and weight magnitude caps, one weight helper,
one loss-magnitude helper, and a scale-free uniformity test. (The tiny-weight refusal E21 added where n_eff
is computed is gone since 3b: weights are scaled to [1, 2) first, H2.) The R twin is tests/testthat/test-e21-magnitude-caps.R: same cases and messages,
except where a language has no equivalent input. Python only: from_forecasts (R has none; G1),
integers beyond float range, and the 1-D shape rule (R reads a matrix as a vector; E6). R only:
logical and factor weights (Python accepts booleans until E6), list-weight coercion, and the
uniformity helper's NA guard."""
import numpy as np
import pandas as pd
import pytest

import selection_fragility as s
from selection_fragility import LossPanel
from selection_fragility.prop22 import _weights_are_uniform

LOSS_MSG = r"loss values must not exceed 1e\+100 in magnitude \({}\); a value this large is almost certainly"
WEIGHT_CAP = r"weights must not exceed 1e\+100 in magnitude; only relative weights matter, so rescale them\."

T = 12
A = np.array([1.0, 1.3, 1.1, 1.6, 1.2, 1.4, 1.05, 1.5, 1.25, 1.35, 1.15, 1.45])
CLEAR = {"a": A, "b": A + np.array([0.5, 0.7, 0.4, 0.9, 0.6, 0.8, 0.45, 0.75, 0.55, 0.65, 0.5, 0.7])}
BIG = {"a": np.r_[1.0, 2.0, 1e101, np.ones(T - 3)], "b": np.full(T, 2.0)}


@pytest.mark.parametrize("call", [
    lambda: s.pooled_winner(BIG),
    lambda: s.decision_breakdown(BIG),
    lambda: s.fragility(BIG, n_boot=5),
    lambda: s.surprise_concentration(BIG),
    lambda: s.mcb_bound(BIG),
    lambda: s.resolution_report(BIG),
    lambda: LossPanel.from_losses(BIG),
])
def test_loss_cap_every_entry_point(call):
    with pytest.raises(ValueError, match=LOSS_MSG.format("model 'a'")):
        call()


def test_loss_cap_breakdown_number_and_mcs():
    big, ok, w = BIG["a"], np.full(T, 2.0), np.ones(T)
    with pytest.raises(ValueError, match=LOSS_MSG.format("la")):
        s.breakdown_number(big, ok, w)
    with pytest.raises(ValueError, match=LOSS_MSG.format("lb")):
        s.breakdown_number(ok, big, w)
    with pytest.raises(ValueError, match=LOSS_MSG.format("the loss matrix")):
        s.mcs(np.column_stack([big, ok]))


def test_loss_cap_boundary_is_inclusive():
    L = {"a": np.r_[1e100, np.ones(T - 1)], "b": np.full(T, 2.0)}
    assert s.pooled_winner(L) == "b"                       # exactly 1e100 is allowed


def test_weight_cap_on_raw_paths_and_panels():
    w = np.ones(T)
    w[3] = 2e100
    for call in (lambda: s.pooled_winner(CLEAR, w), lambda: s.decision_breakdown(CLEAR, w),
                 lambda: s.breakdown_number(CLEAR["a"], CLEAR["b"], w), lambda: LossPanel.from_losses(CLEAR, weights=w)):
        with pytest.raises(ValueError, match=WEIGHT_CAP):
            call()


def test_tiny_weights_give_the_unit_weight_answer():
    """Since 3b (H2, parity/PARITY.md 8.7.2) the 1e-100 refusal is gone: weights are scaled to [1, 2)
    first, so a uniform tiny vector is the unit weighting exactly, everywhere."""
    w = np.full(T, 1e-200)
    assert s.pooled_winner(CLEAR, w) == "a"
    LossPanel.from_losses(CLEAR, weights=w)
    # Exactly the same call with w * 2^k (8.7.7(g)); the unit-weight call within 1e-12 (1e-200 is not a
    # power of two, so the scaled weights are uniform but not exactly 1).
    out = s.resolution_report(CLEAR, w)
    exact = s.resolution_report(CLEAR, w * 2.0 ** 600)
    unit = s.resolution_report(CLEAR, np.ones(T))
    assert out["mde"] == exact["mde"] and out["observed_edge"] == exact["observed_edge"]
    assert out["mde"] == pytest.approx(unit["mde"], rel=1e-12)
    assert out["observed_edge"] == pytest.approx(unit["observed_edge"], rel=1e-12)


def test_discounted_weights_with_tiny_tail_are_accepted():
    """0.9**(T - t) over a long panel: the earliest weights fall below 1e-100, the largest does not."""
    n = 2200
    rng = np.random.default_rng(0)
    L = {"a": rng.normal(1.0, 0.1, n), "b": rng.normal(1.2, 0.1, n)}
    w = 0.9 ** (n - 1 - np.arange(n))
    assert w.min() < 1e-100 <= w.max()
    out = s.resolution_report(L, w)
    assert np.isfinite(out["mde"])


def test_uniformity_is_scale_free():
    assert not _weights_are_uniform(np.array([1e-9, 5e-9]))
    assert _weights_are_uniform(np.array([1e-9, 1e-9, 1e-9]))
    assert _weights_are_uniform(np.array([7.0, 7.0]))
    assert _weights_are_uniform(np.array([0.0, 0.0]))


def test_mcs_weights_go_through_the_weight_helper():
    neg = np.full(T, -1.0)                                  # uniform, but negative: refused now
    with pytest.raises(ValueError, match="must not contain negative values"):
        s.identified(CLEAR, w=neg)
    with pytest.raises(ValueError, match="non-uniform period weights"):
        s.identified(CLEAR, w=np.r_[np.ones(T - 1), 3.0])


def test_breakdown_number_check_order():
    la, lb = np.ones(T), np.full(T, 2.0)
    with pytest.raises(ValueError, match="must all have the same length"):
        s.breakdown_number(la, lb, "abc")                  # a string has size 1: the length check comes first
    nan_la = la.copy()
    nan_la[0] = np.nan
    big_lb = lb.copy()
    big_lb[1] = 1e101
    with pytest.raises(ValueError, match="requires finite"):
        s.breakdown_number(nan_la, big_lb, np.ones(T))     # finiteness before magnitude


def test_from_forecasts_computed_losses_capped():
    df = pd.DataFrame({"t": np.arange(T), "y": np.zeros(T), "m1": np.full(T, 1e101), "m2": np.ones(T)})
    with pytest.raises(ValueError, match=LOSS_MSG.format("model 'm1'")):
        LossPanel.from_forecasts(df, y_true="y", period="t", models=["m1", "m2"], metric="mae")


def test_thresholds_are_the_exact_doubles_both_languages_use():
    """1e100 and 1e-100 as correctly rounded doubles (R writes them as hex literals because its
    decimal parser reads `1e100` one ulp high and `1e-100` two ulps low; E21 review)."""
    up = np.nextafter(1e100, np.inf)
    w_ok, w_up = np.ones(T), np.ones(T)
    w_ok[0], w_up[0] = 1e100, up
    assert s.pooled_winner(CLEAR, w_ok) in CLEAR
    with pytest.raises(ValueError, match=WEIGHT_CAP):
        s.pooled_winner(CLEAR, w_up)
    L_up = {"a": np.r_[up, np.ones(T - 1)], "b": np.full(T, 2.0)}
    with pytest.raises(ValueError, match=LOSS_MSG.format("model 'a'")):
        s.pooled_winner(L_up)
    lo = np.nextafter(1e-100, 0.0)                         # no lower bound since 3b (H2)
    tiny = s.mcb_bound(CLEAR, np.full(T, 1e-100))
    assert tiny == s.mcb_bound(CLEAR, np.full(T, 1e-100) * 2.0 ** 300)
    assert s.mcb_bound(CLEAR, np.full(T, lo)) == pytest.approx(tiny, rel=1e-12)


# --- E21 review (lenses 3 and 8): rules no earlier test pinned down; each kills a mutant that survived.

def test_negative_loss_beyond_cap_refused():
    with pytest.raises(ValueError, match=LOSS_MSG.format("model 'a'")):
        s.pooled_winner({"a": np.r_[-1e101, A[1:]], "b": CLEAR["b"]})


def test_mcs_paths_cap_losses_and_weights():
    big = {"a": np.r_[1e101, A[1:]], "b": CLEAR["b"]}
    with pytest.raises(ValueError, match=LOSS_MSG.format("model 'a'")):
        s.identified(big)
    with pytest.raises(ValueError, match=WEIGHT_CAP):
        s.mcs_size(CLEAR, w=np.full(T, 2e100))


def test_mcs_weights_use_the_panel_length():
    with pytest.raises(ValueError, match=r"weights must have length 12 \(one per period\); got length 2\."):
        s.identified(CLEAR, w=[1, 1])


def test_mcs_weight_check_comes_after_the_reps_check():
    with pytest.raises(ValueError, match="reps must be"):
        s.mcs_size(CLEAR, w=[np.nan] * T, reps=-1)


def test_weight_length_checked_on_raw_paths():
    with pytest.raises(ValueError, match=r"weights must have length 12 \(one per period\); got length 11\."):
        s.pooled_winner(CLEAR, np.ones(T - 1))


def test_negative_checked_before_cap():
    with pytest.raises(ValueError, match="must not contain negative values"):
        s.pooled_winner(CLEAR, np.r_[-1.0, 2e100, np.ones(T - 2)])


def test_breakdown_number_checks_weights_before_finiteness():
    with pytest.raises(ValueError, match=WEIGHT_CAP):
        s.breakdown_number(np.r_[np.nan, A[1:]], CLEAR["b"], np.r_[2e100, np.ones(T - 1)])


def test_breakdown_number_validates_weights_before_coercing():
    with pytest.raises(TypeError, match=r"weights must be an array-like of 12 numeric values"):
        s.breakdown_number(CLEAR["a"], CLEAR["b"], [{}] * T)


def test_weights_of_1e_60_give_the_unit_weight_mde():
    out = s.resolution_report(CLEAR, np.full(T, 1e-60))
    assert out["mde"] == pytest.approx(0.09133935048897007, rel=1e-12)


def test_weights_must_be_one_dimensional():
    for w in ([np.ones(T)], np.ones((T, 1)), 1.0):
        with pytest.raises(ValueError, match=r"weights must be a 1-D array of 12 values"):
            s.pooled_winner(CLEAR, w)


def test_integers_beyond_float_range_are_worded():
    with pytest.raises(TypeError, match="weights must be an array-like"):
        s.pooled_winner(CLEAR, [10 ** 400] * T)
    with pytest.raises(TypeError, match="model 'a's loss must be an array-like"):
        s.pooled_winner({"a": [10 ** 400] * T, "b": CLEAR["b"]})


def test_compare_accepts_weights_at_the_cap():
    """compare()'s churn base rate adds a period weighted by mean(w); np.mean of ten 1e100s is one ulp above
    the cap, which made E21's cap refuse a legal panel (E21 confirmation review). Weights at the cap must
    give exactly what unit weights give: only relative weights matter."""
    a = [0.05, 0.75, 0.45, 0.15, 0.85, 0.55, 0.25, 0.95, 0.65, 0.35]
    b = [-0.24, 1.05, 0.16, 0.45, 0.56, 0.85, -0.04, 1.25, 0.36, 0.65]
    assert np.mean([1e100] * 10) > 1e100                    # the rounding the clamp exists for
    P = LossPanel.from_losses({"a": a, "b": b}, weights=[1e100] * 10)
    Q = LossPanel.from_losses({"a": a, "b": b})
    assert s.compare(P, P).churn_base_rate == s.compare(Q, Q).churn_base_rate > 0


def test_from_forecasts_accepts_period_means_at_the_cap():
    """pandas' mean of 463 copies of 1e100 rounds one ulp above 1e100, which E21's cap refused although
    every row was legal (E21 review round 2). Period means are clamped to the rows' own range."""
    n = 463
    assert pd.Series([1e100] * n).mean() > 1e100            # the rounding the clamp exists for
    df = pd.DataFrame({"period": np.repeat(np.arange(4), n), "y": 0.0, "a": 1e100,
                       "b": np.tile(np.linspace(1, 2, n), 4), "wt": 1e100})
    P = LossPanel.from_forecasts(df, y_true="y", period="period", models=["a", "b"], metric="mae")
    assert np.all(P.losses["a"] == 1e100)
    P = LossPanel.from_forecasts(df.assign(a=1.0), y_true="y", period="period", models=["a", "b"],
                                 metric="mae", weights="wt")
    assert np.all(P.weights == 1e100)


def test_effective_n_keeps_its_own_cap():
    """Not reachable through the public functions; pinned so its message cannot drift from the helper's."""
    from selection_fragility.resolution import _effective_n
    with pytest.raises(ValueError, match=WEIGHT_CAP):
        _effective_n(np.r_[2e100, np.ones(T - 1)])


def test_uniformity_of_no_weights_is_true():
    assert _weights_are_uniform(np.array([]))


def test_from_forecasts_object_weight_column_raises_no_warning():
    import warnings
    df = pd.DataFrame({"t": [0, 0, 1, 1, 2, 2], "y": [1.0, 2, 3, 4, 7, 8], "a": [1.1, 2, 3, 4, 7, 8.5],
                       "b": [0.0, 2, 3, 5, 7, 9], "w": pd.Series([1, 2, 3, 4, 7, 8], dtype=object)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P = LossPanel.from_forecasts(df, y_true="y", period="t", models=["a", "b"], weights="w")
    assert list(P.weights) == [1.5, 3.5, 7.5]


def test_breakdown_number_uses_the_validated_weights():
    """Decimal weights convert in the helper but not in raw numpy arithmetic (Decimal * float raises), so this
    fails if breakdown_number() ever goes back to using the raw `w` (E21 review round 4)."""
    from decimal import Decimal
    assert s.breakdown_number(CLEAR["a"], CLEAR["b"], [Decimal(1)] * T) == s.breakdown_number(CLEAR["a"], CLEAR["b"], np.ones(T))


# --- 10-agent audit (2026-11-20): rules a fresh mutation pass could break without any test noticing.

@pytest.mark.parametrize("x", [np.inf, -np.inf])
def test_infinite_loss_gets_the_non_finite_message_not_the_magnitude_one(x):
    """Section 8.4: the magnitude check runs AFTER the finiteness check."""
    bad = np.r_[x, A[1:]]
    for call, phrase in ((lambda: s.pooled_winner({"a": bad, "b": CLEAR["b"]}), "non-finite loss values"),
                         (lambda: s.decision_breakdown({"a": bad, "b": CLEAR["b"]}), "non-finite loss values"),
                         (lambda: s.mcs(np.column_stack([bad, CLEAR["b"]])), "non-finite values"),
                         (lambda: s.breakdown_number(bad, CLEAR["b"], np.ones(T)), "requires finite")):
        with pytest.raises(ValueError) as e:
            call()
        assert phrase in str(e.value) and "must not exceed" not in str(e.value)


def test_breakdown_number_checks_la_before_lb():
    with pytest.raises(ValueError, match=LOSS_MSG.format("la")):
        s.breakdown_number(np.r_[1e101, A[1:]], np.r_[2e101, CLEAR["b"][1:]], np.ones(T))


@pytest.mark.parametrize("w, uniform", [
    # each vector separates the rule (np.allclose(u, u[0]) on u = w / max|w|, atol 1e-8, rtol 1e-5) from a
    # plausible wrong variant: rtol 1e-4 / atol 1e-6; scaling by w[0]; comparing with u[-1]; rtol * |u|
    ([1.0, 1.000005, 1.000010974], False),
    ([1.0, 1.000005, 1.00001001], True),
    ([0.999987, 1.00000236, 0.99999928, 0.99999354], False),
    ([1.00000174, 1.00000306, 0.99999173], True),
    ([1.0, 1.00005], False),
    ([1.0, 1.000009], True),
])
def test_uniformity_tolerance_is_pinned(w, uniform):
    assert _weights_are_uniform(np.array(w)) is uniform


def test_weights_mostly_far_below_1e_100_still_give_a_finite_mde():
    w = np.r_[np.full(4, 2e-100), np.full(T - 4, 1e-300)]
    assert w.mean() < 1e-100 <= w.max()
    mde = s.resolution_report(CLEAR, w)["mde"]
    assert np.isfinite(mde) and mde > 0


def test_from_losses_copies_the_weights():
    w = np.ones(T)
    P = LossPanel.from_losses(CLEAR, weights=w)
    w[0] = 99.0
    assert P.weights[0] == 1.0


def test_model_names_are_quoted_plainly_in_the_loss_message():
    """'model '<name>'' exactly, as R's sprintf("model '%s'") writes it -- not Python's repr()."""
    with pytest.raises(ValueError, match=LOSS_MSG.format("model '0'")):
        LossPanel.from_losses({0: np.r_[1e101, A[1:]], 1: CLEAR["b"]})
    with pytest.raises(ValueError, match=LOSS_MSG.format("model 'o'k'")):
        LossPanel.from_losses({"o'k": np.r_[1e101, A[1:]], "b": CLEAR["b"]})
