"""Lens-8 (test-adequacy) coverage gaps found in the SHIP-bar review of the overflow/coercion
hardening, 2026-11-25. Two kinds of test live here:

1. A randomized DIFFERENTIAL for the new estimate-then-verify k* search (_kstar_search, fragility.py):
   it replaced a straight linear scan, so a gallop/bisect off-by-one would silently change a PUBLISHED
   number (k*). We pin it to an independent brute-force reference across weight scales and the historically
   dangerous decimal-quantised shape.

2. The guard branches the existing test_overflow_and_coercion_guards.py left uncovered: the n_boot/n_perm
   32-bit CEILING at winner_stability/pivot_agreement/compare was only asserted to "raise ValueError"
   (no message, no whole-float, no numpy); exchangeable_benchmark's validation ORDER and its documented
   R-divergent residuals (bool echo, scientific-notation echo) and the now-bilingual fractional refusal
   (E19 closed 2026-11-25) had no lock at all.

Every message pinned here was captured from the current source and (for the residuals) cross-checked
against the current R source (Rscript devtools::load_all) at review time; divergences from R that are
accepted-by-design are called out in-line so a future reader does not "fix" them into a real break.
"""
import numpy as np
import pytest

from selection_fragility import (
    LossPanel,
    compare,
    exchangeable_benchmark,
    pivot_agreement,
    winner_stability,
)
from selection_fragility._exact import _scale_weights, _xmean, _xsum
from selection_fragility.fragility import _MARGIN_REL_FLOOR, _r_whole, breakdown_number

I32_MAX = 2_147_483_647


# ==================================================================================================
# 1. k* search correctness -- the new _kstar_search vs a brute-force linear reference
# ==================================================================================================
def _brute_k(la, lb, w):
    """k* by the straight linear definition the gallop/bisect search replaced: the smallest j in 0..P
    with S(cs[j:]) <= tau, cs the a-favoring contributions sorted decreasing. Mirrors _kstar_from's own
    scale/floor/tau so any divergence is a search bug, not a definition difference."""
    u = _scale_weights(np.asarray(w, float))
    la = np.asarray(la, float)
    lb = np.asarray(lb, float)
    T = la.size
    c = u * (lb - la)
    M = _xsum(c)
    scale = (_xmean(np.abs(la)) + _xmean(np.abs(lb))) / 2
    wscale = _xmean(u)
    if M <= 0 or M / T <= (_MARGIN_REL_FLOOR * scale) * wscale:
        return 0
    tau = ((_MARGIN_REL_FLOOR * scale) * T) * wscale
    cs = c[np.argsort(-c, kind="stable")]
    P = int(np.count_nonzero(cs > 0))
    for j in range(P + 1):
        if _xsum(cs[j:]) <= tau:
            return j
    return P


@pytest.mark.parametrize("quantise", [False, True])
def test_kstar_search_matches_brute_force_across_scales(quantise):
    rng = np.random.default_rng(20261125)
    mism = []
    for _ in range(6000):
        T = int(rng.integers(1, 12))
        if quantise:
            la = np.round(rng.normal(0, 1, T), 1)   # decimal-quantised: the shape that broke the old loop
            lb = np.round(rng.normal(0, 1, T), 1)
            w = np.ones(T)
        else:
            la = rng.normal(0, rng.choice([1e-3, 1.0, 1e3]), T)
            lb = rng.normal(0, rng.choice([1e-3, 1.0, 1e3]), T)
            w = np.full(T, rng.choice([1e-6, 1.0, 1e3]))
        k, removed = breakdown_number(la, lb, w)
        bk = _brute_k(la, lb, w)
        assert len(removed) == k                      # removed list length is the count by construction
        if k != bk:
            mism.append((T, k, bk))
    assert not mism, f"k* search disagrees with brute force on {len(mism)} case(s), e.g. {mism[:5]}"


# ==================================================================================================
# 2a. n_boot/n_perm 32-bit ceiling: message text + whole-float + numpy, at all three sites
#     (the existing suite only asserted `raises(ValueError)` with no message / coercion coverage)
# ==================================================================================================
def _deg():
    return {"a": [1.0, 1.0, 1.0, 1.0], "b": [1.0, 1.0, 1.0, 1.0]}


def _tm():
    return {"a": [1.0, 1.1, 0.9, 1.0, 1.2, 0.8], "b": [2.0, 2.1, 1.9, 2.0, 2.2, 1.8]}


def _tmb():
    return {"a": [1.1, 1.0, 1.0, 0.9, 1.1, 0.9], "b": [1.9, 2.2, 2.0, 1.8, 2.1, 2.0]}


# R parity: R's messages read "...must be a SINGLE positive integer..." (fragility.R / pivot.R / compare.R).
# 2026-11-25 these three sites were upgraded to R's full as.integer semantics (_r_whole), so Python now
# emits the "single" wording BYTE-IDENTICAL to R (closing the pre-existing known_failing deviation that
# the <=0 cases c00005/c04052/c00956/c04092/c04093 recorded). These asserts pin the now-R-identical text.
@pytest.mark.parametrize("fn, msg", [
    (lambda n: winner_stability(_deg(), n_boot=n, seed=0),
     "n_boot must be a single positive integer; got 2147483648."),
    (lambda n: pivot_agreement(_tm(), n_boot=n, seed=0),
     "pivot_agreement(): n_boot must be a single positive integer; got 2147483648."),
    (lambda n: compare(LossPanel.from_losses(_tm()), LossPanel.from_losses(_tmb()), n_perm=n),
     "n_perm must be a single positive integer; got 2147483648."),
])
def test_count_ceiling_message_python_int_and_numpy(fn, msg):
    for n in (2**31, np.int64(2**31)):   # Python int AND numpy int must hit the same ceiling + message
        with pytest.raises(ValueError) as e:
            fn(n)
        assert str(e.value) == msg


@pytest.mark.parametrize("fn", [
    lambda n: winner_stability(_deg(), n_boot=n, seed=0),
    lambda n: pivot_agreement(_tm(), n_boot=n, seed=0),
    lambda n: compare(LossPanel.from_losses(_tm()), LossPanel.from_losses(_tmb()), n_perm=n),
])
def test_count_ceiling_whole_float_above_int32_rejected(fn):
    # a whole FLOAT above the ceiling (e.g. 2.0**31) must still be refused, not silently truncated-and-run
    with pytest.raises(ValueError):
        fn(2.0**31)


@pytest.mark.parametrize("fn", [
    lambda n: pivot_agreement(_tm(), n_boot=n, seed=0),
    lambda n: compare(LossPanel.from_losses(_tm()), LossPanel.from_losses(_tmb()), n_perm=n),
])
def test_count_small_numpy_int_runs(fn):
    # a small numpy-int count must RUN (coerced like a Python int), not be mistaken for an invalid type
    fn(np.int64(10))


def test_winner_stability_small_numpy_int_runs():
    winner_stability(_deg(), n_boot=np.int64(10), seed=0)   # degenerate panel returns before the loop


def test_winner_stability_whole_float_and_numpy_reach_the_bootstrap_loop():
    # GAP (added in this re-review): every other winner_stability float/numpy n_boot assert uses a
    # DEGENERATE panel, which returns at the k*=0 guard BEFORE the `for _ in range(n_boot)` loop -- so
    # none of them exercises the `n_boot = nb` rebind on a path that actually indexes range(n_boot).
    # A non-degenerate panel reaches the loop; without the rebind, range(2.0) raises TypeError. This
    # pins the rebind for the one site whose coverage stopped short of the loop (pivot/compare already
    # reach their loops with _tm()/_tmb()).
    stab_f, freq_f = winner_stability(_tm(), n_boot=2.0, seed=0)
    stab_n, freq_n = winner_stability(_tm(), n_boot=np.int64(4), seed=0)
    assert 0.0 <= stab_f <= 1.0 and abs(sum(freq_f.values()) - 1.0) < 1e-12
    assert 0.0 <= stab_n <= 1.0 and abs(sum(freq_n.values()) - 1.0) < 1e-12


# ==================================================================================================
# 2d. Non-whole refuse branch (fractional / string): E19 (closed bilingually 2026-11-25) refuses a
#     non-whole n_boot/n_perm with the uniform "must be a whole number" message, echoing the RAW value
#     via _r_echo (R's format()). This pins that exact message -- byte-identical -- at ALL THREE sites
#     (winner_stability, pivot_agreement, compare) for a fractional (0.5) and a non-numeric string
#     ("abc") input. Verified live: both languages refuse with these exact strings. (The "defer to a
#     downstream crash" concept is gone -- a non-whole now always refuses.)
# ==================================================================================================
@pytest.mark.parametrize("fn, prefix", [
    (lambda v: winner_stability(_deg(), n_boot=v, seed=0),
     "n_boot must be a whole number; got "),
    (lambda v: pivot_agreement(_tm(), n_boot=v, seed=0),
     "pivot_agreement(): n_boot must be a whole number; got "),
    (lambda v: compare(LossPanel.from_losses(_tm()), LossPanel.from_losses(_tmb()), n_perm=v),
     "n_perm must be a whole number; got "),
])
@pytest.mark.parametrize("raw, shown", [(0.5, "0.5"), ("abc", "abc")])
def test_count_none_branch_message_byte_identical_to_r(fn, prefix, raw, shown):
    with pytest.raises(ValueError) as e:
        fn(raw)
    assert str(e.value) == prefix + shown + "."


@pytest.mark.parametrize("fn", [
    lambda v: winner_stability(_deg(), n_boot=v, seed=0),
    lambda v: pivot_agreement(_tm(), n_boot=v, seed=0),
    lambda v: compare(LossPanel.from_losses(_tm()), LossPanel.from_losses(_tmb()), n_perm=v),
])
def test_count_fractional_refused_whole_number(fn):
    # E19 closed bilingually (2026-11-25): a FRACTIONAL count (here 1.5) in [1, 2^31) is refused with
    # the uniform "must be a whole number" message in BOTH languages -- formerly R truncated-and-ran
    # (as.integer(1.5)=1) while Python refused. That divergence is gone; the echo is the raw value via
    # _r_echo, so all three sites end "...got 1.5.".
    with pytest.raises(ValueError, match=r"must be a whole number; got 1\.5\."):
        fn(1.5)


# ==================================================================================================
# 2b. exchangeable_benchmark validation ORDER (which arg is blamed when several are invalid at once)
# ==================================================================================================
@pytest.mark.parametrize("kw, first_param", [
    (dict(K=0, T=5, n_rep=-1, seed=-1), "K"),      # K is checked first
    (dict(K=3, T=0, n_rep=-1, seed=-1), "T"),      # then T
    (dict(K=3, T=5, n_rep=-1, seed=-1), "n_rep"),  # then n_rep
    (dict(K=3, T=5, n_rep=2, seed=-1), "seed"),    # then seed
])
def test_exchangeable_validation_order_matches_r(kw, first_param):
    # R checks K -> T -> n_rep -> seed (R/fragility.R:632-652); Python must blame the same first arg.
    with pytest.raises(ValueError) as e:
        exchangeable_benchmark(n_boot=1, **kw)
    assert f"{first_param} must be a single" in str(e.value)


# ==================================================================================================
# 2c. Documented R-divergent residuals -- pinned so they stay visible and cannot silently change class
# ==================================================================================================
def test_exchangeable_bool_echo_residual_c():
    # E19 (bool, closed bilingually 2026-11-25): a logical K is refused in BOTH languages with the SAME
    # message and echo. R's is.numeric(TRUE) is FALSE so R refuses "got TRUE."; Python's _require_whole
    # now rejects bool too (formerly it coerced TRUE->1 and echoed "1" where R echoed "TRUE" -- that
    # cosmetic echo divergence is gone, and bool no longer silently runs as 1).
    with pytest.raises(ValueError) as e:
        exchangeable_benchmark(K=True, T=5, n_rep=1, n_boot=1, seed=0)
    assert str(e.value) == "exchangeable_benchmark(): K must be a whole number; got TRUE."


def test_exchangeable_scientific_notation_echo_residual_b():
    # residual (b): a float n_rep=3e9 -> R renders "got 3e+09.", Python "got 3000000000.". Both REFUSE;
    # format-only divergence on an absurd input; accepted-by-design (same class as mcs reps=3e9, c00849).
    with pytest.raises(ValueError) as e:
        exchangeable_benchmark(K=2, T=5, n_rep=3e9, n_boot=1, seed=0)
    assert str(e.value) == "exchangeable_benchmark(): n_rep must be a single positive integer; got 3000000000."


def test_exchangeable_fractional_n_rep_refused_whole_number():
    # E19 closed bilingually (2026-11-25): a FRACTIONAL n_rep is refused with the uniform "must be a
    # whole number" message in BOTH languages. Formerly R truncated-and-ran (as.integer(2.9)==2) while
    # Python refused -- that run-vs-error divergence is gone. The echo is the raw value via _r_echo.
    with pytest.raises(ValueError, match=r"n_rep must be a whole number; got 2\.9\."):
        exchangeable_benchmark(K=2, T=5, n_rep=2.9, n_boot=1, seed=0)


def test_exchangeable_max_valid_int32_is_accepted_by_guard_residual_e():
    # residual (e): K/T == 2**31-1 is a VALID R integer (as.integer keeps it), so R accepts it and then
    # chokes building 2.1e9 models -- and Python matches by ALSO accepting it (the range guard rejects only
    # > I32_MAX). Parity is preserved (both hang on the absurd input); we assert only that the guard lets it
    # through, never actually run it (it would OOM). The guard rejecting 2**31-1 would be the real bug.
    assert _r_whole(I32_MAX) == I32_MAX
    assert not (_r_whole(I32_MAX) < 2 or _r_whole(I32_MAX) > I32_MAX)   # K/T range guard would NOT fire
