"""Integer-range and type-coercion refusals that make Python match R's as.integer()-based guards
(parity/PARITY.md; added 2026-11-25 after the 10-agent review of the overflow/coercion hardening).

These guard the exact behaviours the parity fixture cannot: inputs that would HANG Python (K/T/n_rep
above R's 32-bit integer range, which R refuses instantly via as.integer -> NA) and inputs the harness
never passes (numpy scalars, whole floats). Every refusal message asserted here was verified
byte-identical to the current R source (Rscript devtools::load_all) at review time.

R reference: exchangeable_benchmark + identified()/mcs_size() in selectionfragility-dev/R/{fragility,identify}.R;
winner_stability/pivot_agreement/compare 32-bit ceilings mirror R's `as.integer()` overflow to NA.
"""
import signal
import warnings

import numpy as np
import pytest

# The two "refused_not_hung" tests below use a SIGALRM alarm as a watchdog (fail if the call
# hangs instead of refusing). SIGALRM is POSIX-only, so those tests skip on Windows; the refusal
# they verify is platform-independent and is exercised on Linux and macOS in CI.
_HAS_SIGALRM = hasattr(signal, "SIGALRM")

from selection_fragility import (
    LossPanel,
    compare,
    exchangeable_benchmark,
    fragility,
    identified,
    mcs,
    mcs_size,
    pivot_agreement,
    report,
    resolution_report,
    surprise_concentration,
    winner_stability,
)
from selection_fragility.prop22 import prop22_certifies

I32_MAX = 2_147_483_647


# --------------------------------------------------------------------------------------------------
# E16 cost ceilings: an absurd T*B (mcs) / K*T (exchangeable_benchmark) is refused UP FRONT with a
# worded message in BOTH languages (verified byte-identical to R), not run into a multi-GB allocation.
# --------------------------------------------------------------------------------------------------
def test_mcs_tb_cost_ceiling_refused_with_r_message():
    L = np.zeros((21500, 2)); L[:, 1] = 1.0   # T*B = 21500*100000 = 2.15e9 > 1e9 (c00895 shape)
    with pytest.raises(ValueError) as e:
        mcs(L, B=100000)
    assert str(e.value) == (
        "mcs(): T=21500 periods x B=100000 bootstrap resamples = 2,150,000,000 exceeds the T*B cost "
        "ceiling of 1,000,000,000 (the bootstrap index needs ~8 bytes per cell, so this would allocate "
        "many GB). Reduce B= or T so their product is at most 1,000,000,000.")


def test_mcs_valid_tb_still_runs():
    mcs(np.random.default_rng(0).normal(0.0, 1.0, (30, 3)), B=2000)  # T*B=6e4, well under the ceiling


@pytest.mark.parametrize("kw, prod", [
    (dict(K=2, T=60_000_000), "120,000,000"),
    (dict(K=2, T=2**31 - 1), "4,294,967,294"),   # the former K/T>=int32 hang: now refused, not hung
])
@pytest.mark.skipif(not _HAS_SIGALRM, reason="SIGALRM watchdog is POSIX-only; refusal is covered on Linux/macOS")
def test_exchangeable_kt_cost_ceiling_refused_not_hung(kw, prod):
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeoutError()))
    signal.alarm(6)
    try:
        with pytest.raises(ValueError) as e:
            exchangeable_benchmark(n_rep=1, n_boot=1, **kw)
        assert ("K*T cost ceiling of 100,000,000" in str(e.value)) and (prod in str(e.value))
    finally:
        signal.alarm(0)


def test_exchangeable_valid_kt_still_runs():
    med, p05, p95 = exchangeable_benchmark(K=6, T=30, n_rep=5, n_boot=10, seed=0)  # K*T=180
    assert 0.0 <= p05 <= med <= p95 <= 1.0


@pytest.mark.parametrize("kw,param", [(dict(K="abc", T=5), "K"), (dict(K=3, T="xyz"), "T")])
def test_exchangeable_string_kt_refused_r_worded(kw, param):
    # PARITY (2026-11-25, type-robustness lens; E19 closed bilingually): a non-whole K/T -- here a
    # numeric-less STRING -- is refused with the uniform "must be a whole number" message BEFORE any
    # allocation, in BOTH languages. It does NOT fall through to a raw error, does NOT reach the K*T
    # ceiling, and does NOT surface numpy's "'str' object cannot be interpreted as an integer".
    with pytest.raises(ValueError) as e:
        exchangeable_benchmark(n_rep=1, n_boot=1, **kw)
    msg = str(e.value)
    assert msg == f"exchangeable_benchmark(): {param} must be a whole number; got {kw[param]}."
    assert "K*T cost ceiling" not in msg                 # refused before the ceiling is reached
    assert "cannot be interpreted as an integer" not in msg  # not a raw numpy fall-through


@pytest.mark.parametrize("kw, param", [(dict(K=2.5, T=5), "K"), (dict(K=3, T=4.5), "T")])
def test_exchangeable_fractional_kt_refused_whole_number(kw, param):
    # E19 closed bilingually (2026-11-25): a FRACTIONAL K/T no longer truncates-and-defers -- it is
    # refused up front with the uniform "must be a whole number" message in BOTH languages (the "defer"
    # concept is gone). The refusal must precede the K*T ceiling (whose gate it bypasses as a non-int)
    # and must NOT be a raw str/int-compare crash at the ceiling line.
    with pytest.raises(ValueError) as e:
        exchangeable_benchmark(n_rep=1, n_boot=1, **kw)
    msg = str(e.value)
    assert msg == f"exchangeable_benchmark(): {param} must be a whole number; got {kw[param]}."
    assert "K*T cost ceiling" not in msg
    assert "not supported between instances" not in msg  # not the gate-bypass str/int-compare symptom


def test_mcs_warn_band_still_warns():
    # L8 coverage gap: 20M < T*B <= 1e9 must still emit the slow-cost UserWarning (not be swallowed or
    # upgraded to the hard refusal). T=11000 x B=2000 = 2.2e7 is in the warn band.
    L = np.random.default_rng(0).normal(0.0, 1.0, (11000, 2))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        mcs(L, B=2000)
    msgs = [str(w.message) for w in rec if issubclass(w.category, UserWarning)]
    assert any("bootstrap resamples = 22,000,000" in m and "cost scales with T*B" in m for m in msgs), msgs


def test_mcs_refused_ceiling_path_emits_no_warning():
    # E16: the T*B>1e9 refusal is placed BEFORE the T*B>20M warn, so the refused path must raise with
    # ZERO warnings leaked (a worded refusal, not a warning-then-crash).
    L = np.zeros((21500, 2)); L[:, 1] = 1.0   # T*B = 2.15e9 > 1e9
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match=r"T\*B cost ceiling"):
            mcs(L, B=100000)
    assert rec == [], [str(w.message) for w in rec]


# --------------------------------------------------------------------------------------------------
# exchangeable_benchmark: whole-number validation, byte-identical to R's messages
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw, msg", [
    (dict(K=0, T=10), "exchangeable_benchmark(): K must be a single integer >= 2 (need at least 2 models); got 0."),
    (dict(K=1, T=10), "exchangeable_benchmark(): K must be a single integer >= 2 (need at least 2 models); got 1."),
    (dict(K=3, T=0), "exchangeable_benchmark(): T must be a single positive integer; got 0."),
    (dict(K=3, T=-5), "exchangeable_benchmark(): T must be a single positive integer; got -5."),
    (dict(K=3, T=10, n_rep=0), "exchangeable_benchmark(): n_rep must be a single positive integer; got 0."),
    (dict(K=3, T=10, n_rep=-2), "exchangeable_benchmark(): n_rep must be a single positive integer; got -2."),
    (dict(K=2, T=8, n_rep=2, seed=-1), "exchangeable_benchmark(): seed must be a single non-negative integer; got -1."),
])
def test_exchangeable_whole_number_refusals_match_r(kw, msg):
    with pytest.raises(ValueError) as e:
        exchangeable_benchmark(n_boot=5, **kw)
    assert str(e.value) == msg


@pytest.mark.parametrize("param, kw", [
    ("K", dict(K=2**31, T=5, n_rep=1, n_boot=1, seed=0)),
    ("T", dict(K=2, T=2**31, n_rep=1, n_boot=1, seed=0)),
    ("n_rep", dict(K=2, T=5, n_rep=2**31, n_boot=1, seed=0)),
    ("seed", dict(K=2, T=5, n_rep=1, n_boot=1, seed=2**31)),
])
def test_exchangeable_above_int32_refused_not_hung(param, kw):
    # R's as.integer turns these into NA and refuses instantly with the validation message (showing the
    # original value). Before the fix, K/T >= 2**31 built a 2.1e9-entry dict / a 16GB array -- a hang.
    with pytest.raises(ValueError) as e:
        exchangeable_benchmark(**kw)
    assert "got 2147483648." in str(e.value)
    # the ceiling/overflow wording must NOT be used here -- R uses the plain validation message
    assert "is too large" not in str(e.value)


def test_exchangeable_n_rep_ceiling_message():
    with pytest.raises(ValueError) as e:
        exchangeable_benchmark(K=2, T=5, n_rep=1_000_004, n_boot=1, seed=0)
    assert str(e.value) == (
        "exchangeable_benchmark(): n_rep=1000004 is too large -- this function's internal seed "
        "arithmetic (seed + r for the outer draw, seed + 1000003 + r for the inner bootstrap) "
        "is only collision-free while n_rep stays at or below 1000003; at or above 1000004, two "
        "supposedly-independent replicates would silently share an effective seed. Use n_rep <= 1000003.")


def test_exchangeable_ceiling_rejects_1000004_with_ceiling_wording():
    # n_rep=1000004 is a VALID int32 (coerces, not NA) but trips the collision ceiling -> it must raise
    # the CEILING message, not the plain out-of-range validation message. (We cannot RUN n_rep=1000003
    # -- ~1e6 panels -- so the pass side of the 1000003/1000004 boundary is left to R, which shares the
    # exact bound; `_r_whole(1000003)` coercing to a valid int shows it would reach the ceiling check.)
    from selection_fragility.fragility import _r_whole
    assert _r_whole(1_000_003) == 1_000_003          # a valid int32, so not rejected by the range guard
    with pytest.raises(ValueError, match=r"is too large -- this function's internal seed arithmetic"):
        exchangeable_benchmark(K=2, T=5, n_rep=1_000_004, n_boot=1, seed=0)


@pytest.mark.parametrize("builder, hangs_without_guard", [
    (lambda: np.array(2**31), True),    # 0-d array: scalar-like; must refuse, not hang
])
@pytest.mark.skipif(not _HAS_SIGALRM, reason="SIGALRM watchdog is POSIX-only; refusal is covered on Linux/macOS")
def test_exchangeable_zero_d_numpy_array_refused_not_hung(builder, hangs_without_guard):
    signal.signal(signal.SIGALRM, lambda s, f: (_ for _ in ()).throw(TimeoutError()))
    signal.alarm(5)
    try:
        with pytest.raises(ValueError):
            exchangeable_benchmark(K=builder(), T=5, n_rep=1, n_boot=1, seed=0)
    finally:
        signal.alarm(0)


def test_exchangeable_one_element_numpy_array_runs_like_r_length1_vector():
    # R treats a length-1 vector as a scalar (as.integer(c(5))==5) and RUNS; Python matches via .item().
    med, p05, p95 = exchangeable_benchmark(K=np.array([5]), T=8, n_rep=2, n_boot=5, seed=1)
    assert 0.0 <= p05 <= med <= p95 <= 1.0


@pytest.mark.parametrize("seed, raises", [(2_146_483_643, False), (2_146_483_644, True), (2_147_483_647, True)])
def test_exchangeable_seed_overflow_boundary(seed, raises):
    kw = dict(K=2, T=5, n_rep=1, n_boot=1, seed=seed)
    if raises:
        with pytest.raises(ValueError) as e:
            exchangeable_benchmark(**kw)
        assert "would overflow R's 32-bit integer range" in str(e.value)
    else:
        exchangeable_benchmark(**kw)  # runs


@pytest.mark.parametrize("kw", [
    dict(K=2.0, T=8, n_rep=2, n_boot=5, seed=1),            # whole float K
    dict(K=3, T=10.0, n_rep=2, n_boot=5, seed=1),           # whole float T
    dict(K=np.int64(3), T=10, n_rep=2, n_boot=5, seed=1),   # numpy int
    dict(K=2, T=8, n_rep=2, n_boot=5, seed=np.float32(1.0)),  # numpy float seed
])
def test_exchangeable_valid_whole_float_and_numpy_inputs_run(kw):
    # R coerces these via as.integer and RUNS; Python must not raw-crash on range(2.0)/np.ones(..).
    med, p05, p95 = exchangeable_benchmark(**kw)
    assert 0.0 <= p05 <= med <= p95 <= 1.0


@pytest.mark.parametrize("kw, param", [
    (dict(K=np.int64(1), T=10, n_rep=2, n_boot=5), "K"),
    (dict(K=3, T=10, n_rep=np.int64(-1), n_boot=5), "n_rep"),
    (dict(K=3, T=10, n_rep=np.int64(2**31), n_boot=1), "n_rep"),
    (dict(K=2, T=8, n_rep=2, n_boot=5, seed=np.int64(-1)), "seed"),
])
def test_exchangeable_numpy_int_invalids_refused_like_python_int(kw, param):
    # Regression for the 10-agent review finding: numpy integer scalars must hit the SAME guards as
    # Python ints (they previously bypassed _r_whole and either ran with a bad value or hung).
    with pytest.raises(ValueError) as e:
        exchangeable_benchmark(**kw)
    assert param in str(e.value)


# --------------------------------------------------------------------------------------------------
# 32-bit ceilings on the bootstrap counts (winner_stability / pivot_agreement / mcs_size / compare)
# --------------------------------------------------------------------------------------------------
def _degenerate_panel():
    # byte-identical models -> the degenerate early-return fires, so an ACCEPTED count returns fast
    return {"a": [1.0, 1.0, 1.0, 1.0], "b": [1.0, 1.0, 1.0, 1.0]}


def _two_models():
    return {"a": [1.0, 1.1, 0.9, 1.0, 1.2, 0.8], "b": [2.0, 2.1, 1.9, 2.0, 2.2, 1.8]}


def _two_models_b():
    return {"a": [1.1, 1.0, 1.0, 0.9, 1.1, 0.9], "b": [1.9, 2.2, 2.0, 1.8, 2.1, 2.0]}


@pytest.mark.parametrize("fn, msg", [
    (lambda n: winner_stability(_degenerate_panel(), n_boot=n, seed=0),
     "n_boot must be a single positive integer; got 2147483648."),
    (lambda n: pivot_agreement(_two_models(), n_boot=n, seed=0),
     "pivot_agreement(): n_boot must be a single positive integer; got 2147483648."),
    (lambda n: mcs_size(_two_models(), reps=n),
     "identified()/mcs_size(): reps must be a single integer >= 2 "
     "(MCS::MCSprocedure()'s own bootstrap-replication floor); got 2147483648."),
    (lambda n: compare(LossPanel.from_losses(_two_models()), LossPanel.from_losses(_two_models_b()), n_perm=n),
     "n_perm must be a single positive integer; got 2147483648."),
])
def test_count_ceilings_reject_above_int32_with_r_message(fn, msg):
    # 2**31 overflows R's as.integer to NA -> refusal; Python must refuse with the BYTE-IDENTICAL R message.
    with pytest.raises(ValueError) as e:
        fn(2**31)
    assert str(e.value) == msg


@pytest.mark.parametrize("fn", [
    lambda: winner_stability(_degenerate_panel(), n_boot=2.0, seed=0),
    lambda: pivot_agreement(_two_models(), n_boot=2.0, seed=0),
    lambda: compare(LossPanel.from_losses(_two_models()), LossPanel.from_losses(_two_models_b()), n_perm=2.0),
    lambda: winner_stability(_degenerate_panel(), n_boot=np.int64(2), seed=0),
])
def test_count_whole_float_and_numpy_runs(fn):
    # A whole-FLOAT / numpy-int count must RUN (coerced like R's as.integer), not raw-crash range(2.0).
    fn()


def test_winner_stability_accepts_int32_max_boundary():
    # I32_MAX itself is a valid R integer -> accepted (degenerate panel returns before the loop runs).
    winner_stability(_degenerate_panel(), n_boot=I32_MAX, seed=0)


# --------------------------------------------------------------------------------------------------
# identified()/mcs_size() reps floor: R refuses reps < 2 (MCS replication floor); Python matched to it
# --------------------------------------------------------------------------------------------------
_REPS_MSG = ("identified()/mcs_size(): reps must be a single integer >= 2 "
             "(MCS::MCSprocedure()'s own bootstrap-replication floor); got ")
# E19 (closed bilingually 2026-11-25): a NON-WHOLE reps is refused with the uniform "whole number"
# message; a WHOLE but out-of-range reps still gets the >= 2 floor / overflow wording above.
_REPS_WHOLE_MSG = "identified()/mcs_size(): reps must be a whole number; got "


def _reps_nonwhole(reps):
    return isinstance(reps, str) or (isinstance(reps, float) and not float(reps).is_integer())


@pytest.mark.parametrize("fn", [mcs_size, identified])
@pytest.mark.parametrize("reps", [1, 0, -1, np.int64(1), 2**31, "abc", 1.5])
def test_reps_below_floor_or_out_of_range_refused(fn, reps):
    # Non-whole reps ("abc", 1.5) -> E19 uniform "whole number" refusal; a genuinely out-of-range
    # WHOLE reps (1/0/-1/np.int64(1)/2**31) keeps the OLD ">= 2" floor / overflow wording.
    with pytest.raises(ValueError) as e:
        fn(_two_models(), reps=reps)
    assert (_REPS_WHOLE_MSG if _reps_nonwhole(reps) else _REPS_MSG) in str(e.value)


@pytest.mark.parametrize("fn", [mcs_size, identified])
@pytest.mark.parametrize("reps", [2, 2.0])   # the floor is exactly 2; an int OR a whole float runs (R coerces)
def test_reps_two_is_accepted(fn, reps):
    fn(_two_models(), reps=reps)


@pytest.mark.parametrize("reps, shown", [
    (1, "1"), (1.0, "1"), (0, "0"), (-1, "-1"),      # whole out-of-range: OLD floor msg, coerced-int echo
    ("abc", "abc"), (1.5, "1.5"),                      # NON-WHOLE: NEW "whole number" msg, raw echo (matches R)
    (2**31, "2147483648"),                            # whole 32-bit overflow: OLD floor msg, coerced-int echo
])
def test_reps_refusal_message_is_byte_identical_to_r(reps, shown):
    # Full-string equality (not substring). E19 (closed bilingually): a NON-WHOLE reps ("abc"/1.5) now
    # gets the uniform "must be a whole number" message; a WHOLE out-of-range reps keeps the ">= 2"
    # floor / overflow wording. The echo still follows R's format(): a whole float like 1.0 renders "1"
    # (R drops the decimal), not "1.0". Every string here was verified character-identical to R.
    expected = (_REPS_WHOLE_MSG if _reps_nonwhole(reps) else _REPS_MSG) + shown + "."
    with pytest.raises(ValueError) as e:
        mcs_size(_two_models(), reps=reps)
    assert str(e.value) == expected


def test_reps_whole_float_above_floor_runs_not_crashes():
    # Regression (10-agent review): a whole-float reps >= 2 must RUN (rebound to int), not crash arch's
    # np.zeros((reps, ...)) with a raw float. R coerces via as.integer and runs.
    assert mcs_size(_two_models(), reps=5.0) in (1, 2)
    assert isinstance(identified(_two_models(), reps=5.0), bool)


# ----------------------------------------------------------------------------------------------------
# Round-2 (2026-11-25) additions: guards the review found still missing, each verified byte-identical
# to the current R source. None is exercised by the parity fixture (no recorded case passes these
# inputs), so they live here.

def _labels_panel():
    # T = 5
    return {"a": [1.0, 2, 3, 1, 2], "b": [2.0, 1, 2, 3, 1], "c": [3.0, 3, 1, 2, 3]}


@pytest.mark.parametrize("n_labels", [2, 7])   # too short (raw IndexError before) and too long (silent-wrong before)
def test_fragility_labels_length_mismatch_refused(n_labels):
    # L12: R refuses a labels= whose length != T (R/fragility.R:884). Python used to IndexError (short)
    # or SILENTLY return a responsible label mapping to no real period (long).
    with pytest.raises(ValueError) as e:
        fragility(_labels_panel(), n_boot=20, labels=[f"y{i}" for i in range(n_labels)])
    assert str(e.value) == f"labels has length {n_labels}, expected 5 (one per period)."


@pytest.mark.parametrize("n_labels", [2, 7])
def test_surprise_labels_length_mismatch_refused(n_labels):
    # L12: same gap in surprise_concentration (R/fragility.R:743).
    with pytest.raises(ValueError) as e:
        surprise_concentration(_labels_panel(), labels=[f"y{i}" for i in range(n_labels)])
    assert str(e.value) == f"labels has length {n_labels}, expected 5 (one per period)."


def test_fragility_labels_correct_length_runs():
    out = fragility(_labels_panel(), n_boot=20, labels=[2001, 2002, 2003, 2004, 2005])
    assert isinstance(out, dict) and "responsible" in out


@pytest.mark.parametrize("bad,shown", [(float("nan"), "NaN"), (float("inf"), "Inf"), ([1, 2], "1, 2")])
def test_reps_echo_matches_r_format_not_python_repr(bad, shown):
    # L2: these are all NON-WHOLE (NaN/Inf/length-2 vector), so E19 refuses with the uniform "whole
    # number" message, and the echo goes via _r_echo (R's format()) -- "NaN"/"Inf"/"1, 2" (R), not
    # "nan"/"inf"/"[1, 2]" (Python repr). Refused in BOTH languages.
    with pytest.raises(ValueError) as e:
        mcs_size(_two_models(), reps=bad)
    assert str(e.value) == _REPS_WHOLE_MSG + shown + "."


def test_winner_stability_block_overflow_refused_as_integer():
    # L2: block >= 2**31 overflows R's as.integer to NA and is refused "block must be a single integer",
    # NOT allowed through to the block>=T wrapper message (which only fires for an in-range huge block).
    with pytest.raises(ValueError) as e:
        winner_stability(_two_models(), block=I32_MAX + 1, n_boot=10)
    assert str(e.value) == f"winner_stability(): block must be a single integer; got {I32_MAX + 1}."


def test_winner_stability_block_at_int32_max_is_block_ge_T_not_integer_refusal():
    # Boundary: block == 2**31-1 is a VALID int32, so it reaches the block>=T degeneracy guard (matches R).
    with pytest.raises(ValueError) as e:
        winner_stability(_two_models(), block=I32_MAX, n_boot=10)
    assert "must be a single integer" not in str(e.value)
    assert ">= T=" in str(e.value)


# ----------------------------------------------------------------------------------------------------
# Round-2 L8 (2026-11-25): lock the guards the roving bug-hunt found UNTESTED. Every message below was
# verified byte-identical to the current R source (Rscript devtools::load_all). A mutation dropping a
# guard / flipping a bound / rewording a message would otherwise slip through the full suite.

def _mcs_matrix():
    return np.array([[1.0, 2.0], [1.1, 2.1], [0.9, 1.9], [1.0, 2.0], [1.2, 2.2], [0.8, 1.8]])


@pytest.mark.parametrize("B,shown", [("abc", "abc"), ([1, 2], "1, 2"), (I32_MAX + 1, str(I32_MAX + 1))])
def test_mcs_B_guard_refuses_r_worded(B, shown):
    # Non-whole B ("abc", vector) -> E19 "whole number"; whole 32-bit-overflow B -> OLD range wording.
    tail = "must be a single positive integer" if isinstance(B, int) else "must be a whole number"
    with pytest.raises(ValueError) as e:
        mcs(_mcs_matrix(), B=B)
    assert str(e.value) == f"mcs(): B {tail}; got {shown}."


@pytest.mark.parametrize("seed,shown", [("abc", "abc"), ([1, 2], "1, 2"), (-1, "-1"), (I32_MAX + 1, str(I32_MAX + 1))])
def test_mcs_seed_guard_refuses_r_worded(seed, shown):
    # Non-whole seed ("abc", vector) -> E19 "whole number"; whole out-of-range seed (-1, overflow) ->
    # OLD non-negative/overflow wording.
    tail = "must be a single non-negative integer" if isinstance(seed, int) else "must be a whole number"
    with pytest.raises(ValueError) as e:
        mcs(_mcs_matrix(), seed=seed)
    assert str(e.value) == f"mcs(): seed {tail}; got {shown}."


def test_mcs_block_vector_refused_and_whole_float_runs():
    # E19: a length-2 vector block is non-whole -> uniform "whole number" refusal (via _r_echo: "1, 2").
    with pytest.raises(ValueError) as e:
        mcs(_mcs_matrix(), block=[1, 2])
    assert str(e.value) == "mcs(): block must be a whole number; got 1, 2."
    mcs(_mcs_matrix(), block=3.0)   # whole float coerces and runs (R does too)
    # NOTE (B2, 2026-11-25): R's mcs block="abc"/overflow echo was fixed to print the ORIGINAL value
    # (not the "NA" its as.integer coercion used to show), so R is now byte-identical to Python here --
    # the former divergence is closed, not a live maintainer-decision gap.


@pytest.mark.parametrize("fn", [winner_stability, pivot_agreement, mcs_size])
@pytest.mark.parametrize("seed,shown", [("abc", "abc"), ([1, 2], "1, 2"), (-1, "-1")])
def test_dictL_seed_entry_guards_refuse_r_worded(fn, seed, shown):
    # Non-whole seed ("abc", vector) -> E19 "whole number"; whole negative seed (-1) -> OLD wording.
    prefix = {"winner_stability": "winner_stability()", "pivot_agreement": "pivot_agreement()",
              "mcs_size": "identified()/mcs_size()"}[fn.__name__]
    tail = "must be a single non-negative integer" if isinstance(seed, int) else "must be a whole number"
    with pytest.raises(ValueError) as e:
        fn(_two_models(), seed=seed)
    assert str(e.value) == f"{prefix}: seed {tail}; got {shown}."


@pytest.mark.parametrize("seed,shown", [("abc", "abc"), ([1, 2], "1, 2"), (-1, "-1")])
def test_compare_seed_entry_guard_refuses_churn_worded(seed, shown):
    # Non-whole seed ("abc", vector) -> E19 "whole number"; whole negative seed (-1) -> OLD wording.
    prev = LossPanel.from_losses({"a": [1, 0.98, 1.02, 1.01, 0.99, 1.03], "b": [1.1, 1.08, 1.12, 1.11, 1.09, 1.13]})
    curr = LossPanel.from_losses({"a": [1, 0.98, 1.02, 1.01, 0.99, 1.03, 0.97], "b": [1.1, 1.08, 1.12, 1.11, 1.09, 1.13, 1.07]})
    tail = "must be a single non-negative integer" if isinstance(seed, int) else "must be a whole number"
    with pytest.raises(ValueError) as e:
        compare(prev, curr, seed=seed)
    assert str(e.value) == f".churn_base_rate(): seed {tail}; got {shown}."


@pytest.mark.parametrize("seed,shown", [("abc", "abc"), ([1, 2], "1, 2"), (-1, "-1")])
def test_report_seed_entry_guard_refuses_r_worded(seed, shown):
    # Non-whole seed ("abc", vector) -> E19 "whole number"; whole negative seed (-1) -> OLD wording.
    tail = "must be a single non-negative integer" if isinstance(seed, int) else "must be a whole number"
    with pytest.raises(ValueError) as e:
        report(LossPanel.from_losses(_two_models()), seed=seed)
    assert str(e.value) == f"report(): seed {tail}; got {shown}."


@pytest.mark.parametrize("mcs_seed,shown", [("a", "a"), ([1, 2], "1, 2"), (-1, "-1")])
def test_resolution_report_mcs_seed_entry_guard_refuses_r_worded(mcs_seed, shown):
    # Non-whole mcs_seed ("a", vector) -> E19 "whole number"; whole negative mcs_seed (-1) -> OLD wording.
    tail = "must be a single non-negative integer" if isinstance(mcs_seed, int) else "must be a whole number"
    with pytest.raises(ValueError) as e:
        resolution_report(_two_models(), mcs_seed=mcs_seed)
    assert str(e.value) == f"resolution_report(): mcs_seed {tail}; got {shown}."


def test_winner_stability_block_negative_overflow_refused_but_min_int32_runs():
    # Lower-bound half of the int32 window: block < -(2**31-1) overflows R's as.integer to NA -> refuse;
    # exactly -(2**31-1) is a valid int32 -> runs (negative block falls into the iid branch).
    with pytest.raises(ValueError) as e:
        winner_stability(_two_models(), block=-(I32_MAX + 1), n_boot=10)
    assert str(e.value) == f"winner_stability(): block must be a single integer; got {-(I32_MAX + 1)}."
    winner_stability(_two_models(), block=-I32_MAX, n_boot=10)   # valid int32, runs


# ----------------------------------------------------------------------------------------------------
# Round-3b (2026-11-25, branch parity-3b-integer-guards): lock E19/B2/C-i/C-j. The parity fixture
# covers C-i/C-j only at the behaviour.json level; E19's validation ORDER, the whole-but-out-of-range
# vs non-whole split, the NULL/TRUE/FALSE echoes, and the whole-float/len-1-array accept paths have no
# recorded case, so they live here. Each was verified LIVE against the current source.

def test_prop22_validation_order():
    # E19 order in prop22_certifies is finite -> whole -> range (verified live): NaN hits the finite
    # guard FIRST (not "whole number"); a fractional-but-out-of-range k=10.5 hits the whole-number
    # guard BEFORE the k>=T range path; k is checked before T; a WHOLE out-of-range k (k>=T) falls
    # through to the range path (returns None, no refusal); and a whole in-range pair returns a bool.
    with pytest.raises(ValueError, match=r"requires finite k, T, z"):
        prop22_certifies(float("nan"), 10)
    with pytest.raises(ValueError, match=r"k must be a whole number; got 10\.5\."):
        prop22_certifies(10.5, 10)
    with pytest.raises(ValueError, match=r"T must be a whole number; got 10\.7\."):
        prop22_certifies(2, 10.7)          # k (=2) is whole and checked first, so T's non-wholeness trips
    assert prop22_certifies(12, 10) is None    # whole, out-of-range (k>=T) -> range path, NOT a refusal
    # whole + in-range -> a real bool verdict (NOT None, NOT a raise). NOTE: the brief said (2,10)->False,
    # but it is True live (the Prop-2.2 threshold at T=10 is 2, and 2<=2); (3,10) is a genuine False.
    assert prop22_certifies(2, 10) is True
    assert prop22_certifies(3, 10) is False


def test_ci_cj_out_of_range_alpha_raises_not_undetermined():
    # C-i/C-j: an out-of-range alpha/mcs_alpha is now REFUSED up front (contract E10/E11), not swallowed
    # by the MCS try/except into a bogus "undetermined" verdict / a returned dict. Guards the swallow-fix
    # regression that the parity fixture only exercises at the behaviour.json level.
    panel = LossPanel.from_losses(_two_models())
    with pytest.raises(ValueError, match=r"alpha must be strictly between 0 and 1"):
        report(panel, alpha=2)
    with pytest.raises(ValueError, match=r"mcs_alpha must be strictly between 0 and 1"):
        resolution_report(_two_models(), mcs_alpha=2)


def test_alpha_shape_finite_branch_matches_r(random_panel):
    """Parity (2026-12-02): a non-scalar / non-finite alpha|power|mcs_alpha hits R's shape/finite
    branch ("<name> must be a single finite number strictly between 0 and 1; got a <type> of length
    <n>.", R/identify.R:14-19 & R/mcs.R:118-124) -- a worded error, not a raw numpy/float() crash.
    A container is refused (not coerced); a genuine scalar still runs. Class is the Python type name
    (F-11 idiom)."""
    import numpy as np
    from selection_fragility import mcs_size, minimum_detectable_edge
    from selection_fragility.mcs import mcs
    L = random_panel(seed=0, T=20, K=3)
    M = np.column_stack([np.asarray(L[m], float) for m in L])
    for bad in (float("nan"), float("inf"), np.array([0.1, 0.2]), [0.05]):
        with pytest.raises(ValueError, match=r"must be a single finite number strictly between 0 and 1"):
            mcs_size(L, alpha=bad)
        with pytest.raises(ValueError, match=r"must be a single finite number strictly between 0 and 1"):
            mcs(M, alpha=bad)
    with pytest.raises(ValueError, match=r"power must be a single finite number"):
        minimum_detectable_edge(L, power=np.array([0.8, 0.9]))
    # a genuine scalar (python float AND numpy float) still validates/runs
    assert mcs_size(L, alpha=0.10) in (1, 2, 3)
    assert mcs_size(L, alpha=np.float64(0.10)) in (1, 2, 3)
    # OBS-1 (self-review regression guard): an out-of-range INTEGER alpha echoes "got 2" (R's sprintf),
    # NOT "got 2.0" -- i.e. no float() reassignment leaks into the range-message echo.
    with pytest.raises(ValueError, match=r"got 2\.$"):
        mcs_size(L, alpha=2)
    with pytest.raises(ValueError, match=r"got 2\.$"):
        mcs(M, alpha=2)
    # OBS-2: non-standard numerics (Decimal/Fraction) and complex refuse with the clean worded shape
    # error at EVERY entry point -- consistent across identify._validate_alpha and mcs.py. (They are not
    # accepted: Decimal/Fraction run in the MCS engine but crash late in the resolution family's scipy
    # t-ppf, so a uniform clean refusal is the R-faithful, consistent choice.)
    from decimal import Decimal
    from fractions import Fraction
    for bad in (Decimal("0.10"), Fraction(1, 10), complex(0.1, 0.0)):
        with pytest.raises(ValueError, match=r"must be a single finite number"):
            mcs_size(L, alpha=bad)
        with pytest.raises(ValueError, match=r"must be a single finite number"):
            mcs(M, alpha=bad)
    # A degenerate high-precision value that rounds to 0.0/1.0 as a double must NOT slip through the raw
    # comparison -- it refuses via the range message in both validators (closes the adversarial L8 hole).
    for degenerate in (Decimal("1E-400"), Fraction(2**55 - 1, 2**55)):
        with pytest.raises(ValueError):
            mcs_size(L, alpha=degenerate)


def test_count_whole_out_of_range_keeps_range_message():
    # E19 split: a WHOLE but out-of-range count keeps the OLD range/sign wording -- it must NOT be
    # rewritten to the E19 "whole number" message (that message is reserved for genuinely non-whole
    # inputs). Each is a whole int that is simply out of range.
    with pytest.raises(ValueError, match=r"n_boot must be a single positive integer; got 0\."):
        winner_stability(_two_models(), n_boot=0, seed=0)
    with pytest.raises(ValueError, match=r"n_perm must be a single positive integer; got 0\."):
        compare(LossPanel.from_losses(_two_models()), LossPanel.from_losses(_two_models_b()), n_perm=0)
    with pytest.raises(ValueError, match=r"K must be a single integer >= 2"):
        exchangeable_benchmark(K=1, T=10, n_rep=2, n_boot=5)
    with pytest.raises(ValueError, match=r"T must be a single positive integer"):
        exchangeable_benchmark(K=3, T=0, n_rep=2, n_boot=5)
    with pytest.raises(ValueError, match=r"seed must be a single non-negative integer"):
        exchangeable_benchmark(K=2, T=8, n_rep=2, n_boot=5, seed=-1)
    with pytest.raises(ValueError, match=r"B must be a positive integer"):
        mcs(_mcs_matrix(), B=0)


def test_none_arg_refused_echoes_NULL():
    # E19: a None count/seed is non-whole -> refused with R's "whole number" message, and the echo is
    # "NULL" (R's word for a missing value via _r_echo), NOT Python's "None".
    with pytest.raises(ValueError, match=r"seed must be a whole number; got NULL\."):
        winner_stability(_two_models(), seed=None)
    with pytest.raises(ValueError, match=r"K must be a whole number; got NULL\."):
        exchangeable_benchmark(K=None, T=10, n_rep=2, n_boot=5)


def test_bool_arg_refused_whole_number():
    # E19: a Python/numpy bool is NOT numeric in R (is.numeric(TRUE) is FALSE), so an integer-valued arg
    # given a bool is REFUSED (not silently coerced to 0/1), echoing R's "TRUE"/"FALSE" via _r_echo.
    with pytest.raises(ValueError, match=r"n_boot must be a whole number; got TRUE\."):
        winner_stability(_two_models(), n_boot=True)
    with pytest.raises(ValueError, match=r"seed must be a whole number; got TRUE\."):
        winner_stability(_two_models(), n_boot=5, seed=True)
    with pytest.raises(ValueError, match=r"B must be a whole number; got TRUE\."):
        mcs(_mcs_matrix(), B=True)
    with pytest.raises(ValueError, match=r"k must be a whole number; got TRUE\."):
        prop22_certifies(True, 10)
    with pytest.raises(ValueError, match=r"K must be a whole number; got TRUE\."):
        exchangeable_benchmark(K=True, T=10, n_rep=2, n_boot=5)
    # circular= is a SEPARATE boolean flag (not an integer-like arg), so a bool stays valid there.
    winner_stability(_two_models(), n_boot=5, circular=True)


def test_whole_float_and_len1_array_accepted():
    # E19 accept paths: a whole FLOAT or a length-1 array for an integer-like arg must RUN (coerced like
    # R's as.integer), not refuse. Covers block_size explicitly (the brief flagged it) plus n_boot/seed/K.
    mcs_size(_two_models(), block_size=2.0)
    mcs_size(_two_models(), block_size=np.array([2]))
    winner_stability(_two_models(), n_boot=5.0)
    winner_stability(_two_models(), seed=np.array([0]), n_boot=5)
    exchangeable_benchmark(K=3.0, T=10, n_rep=2, n_boot=5)
