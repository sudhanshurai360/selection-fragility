"""
selection_fragility.pivot — concentration_share and pivot_agreement, the two statistics that answer
"is the named pivotal period real?"

Both replace statistics that were measured and REJECTED tonight: the old `concentration` field
(c1/net-margin) had power at or below nominal size everywhere and its denominator explodes exactly
when fragility matters; `pivot_sharpness` (c1/c2, the two largest contributions) collapses BELOW
nominal size at near-ties, a structural degeneracy in any ratio of the two largest order statistics.
Both replacements were kept only after matched-false-positive-rate testing, not an AUC comparison --
AUC misled this project twice already on exactly this kind of candidate-statistic screening.
"""
import math

import numpy as np

from ._exact import _scale_weights, _xmean, _xsum
from .fragility import (_as_loss_dict, _validate_losses, pooled_winner, decision_breakdown, _unwrap_panel,
                        _pooled_winner_core, _decision_breakdown_core, _r_echo,
                        _require_whole, _I32_MAX)

_DEGENERATE_FLOOR = 1e-12


def _champ_opp_contributions_core(L, w):
    """(champion, binding opponent, c) with c_t = u_t * (loss_opp_t - loss_champ_t) in the scaled weights u
    (parity/PARITY.md 8.7.4); (None, None, None) when k* = 0. Calls only cores. Among opponents tied on k*,
    the one with the largest exact total S(c) binds (a data property, so renaming cannot change it; B2)."""
    champ = _pooled_winner_core(L, w)
    k, _opp, _removed, ties = _decision_breakdown_core(L, w, champ)
    if k == 0:
        return None, None, None
    u = _scale_weights(w)
    la = L[champ]
    best_opp, best_M, best_c = None, -math.inf, None
    for t in ties:
        c = u * (L[t] - la)
        M = _xsum(c)
        if M > best_M:
            best_M, best_opp, best_c = M, t, c
    return champ, best_opp, best_c


def concentration_share(L, w=None) -> float | None:
    """c1 / sum(|c|) -- the largest single-period margin contribution as a share of the TOTAL absolute
    contribution across all periods (signed: c1 can be negative in principle, though for the binding
    opponent it is the largest POSITIVE contribution by construction of decision_breakdown's greedy
    order). Replaces the old c1/net-margin `concentration`, whose denominator (the net margin) shrinks
    toward zero exactly when a decision is fragile -- the new denominator (total absolute contribution)
    does not collapse the same way. Matched-size power across the 7 shock configurations this statistic
    is calibrated against is gated, not stated here -- see
    tests/test_stage4_pivot.py::TestConcentrationShare for the current verified figures, so a stale
    number in this docstring can never silently outlive a change to the formula or the fixture.
    Returns None when there is no strict winner (k*=0) or the margin is degenerate
    (near-zero total contribution) -- a share computed against ~0 is fake precision, not signal."""
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    T = _validate_losses(L, w)
    w = np.ones(T) if w is None else np.asarray(w, float)
    Lf = {m: np.asarray(L[m], float) for m in L}
    champ, opp, c = _champ_opp_contributions_core(Lf, w)
    if opp is None:
        return None
    # S13 (parity/PARITY.md 8.2): c is in the scaled weights u; denom = S(|c|), scale = mean(|la| + |lb|) / 2,
    # and the floor gains the weight-scale factor every other floor has (B7), evaluated in this order.
    denom = _xsum(np.abs(c))
    scale = _xmean(np.abs(Lf[champ]) + np.abs(Lf[opp])) / 2.0
    if denom <= ((_DEGENERATE_FLOOR * scale) * T) * _xmean(_scale_weights(w)):
        return None
    return float(np.max(c) / denom)


def pivot_agreement(L, w=None, seed=0, n_boot=200, frac=0.8) -> float | None:
    """Fraction of `frac`*T-sized subsamples of periods (without replacement) that name the SAME
    pivotal period as the full sample -- i.e. for how much of the data could you throw away 20% of the
    periods and still point at the same period as "the one that decided this".

    The champion/binding-opponent decision is RECOMPUTED FRESH on each subsample (mirroring
    `winner_stability`'s own methodology in this codebase, the structural analogue for models rather
    than periods) rather than held fixed from the full sample -- an earlier version fixed the
    opponent from the full sample and came out far too stable against the recentred-null benchmark
    below (see tests/test_stage4_pivot.py for the exact figures that showed this); a subsample can
    legitimately point at a different champion/opponent pair entirely, and that possibility is part
    of what "how stable is this pivot" should measure. A subsample with no strict winner (k*=0) does
    not count toward the denominator -- it is neither agreement nor disagreement, it is undetermined
    for that draw.

    READ AGAINST THE RECENTRED-PANEL BENCHMARK, NEVER against 1/T -- even an arbitrary pivot is
    stable well above 1/T on a real panel with no true winner, because recentring a real panel only
    removes each model's mean LEVEL, not the shared shock-year correlation structure across models: a
    real crisis year that hit every model's forecast stays the largest contributor for almost any
    model pairing even after recentring. Reading a real value against 1/T repeats the exact mistake
    `exchangeable_benchmark` was built to fix for `winner_stability`. THE ACTUAL BENCHMARK VALUE IS
    NOT STATED HERE ON PURPOSE -- this exact number drifted stale in this docstring once already
    (an earlier version said ~0.42 for weeks after the true figure had already been corrected to
    ~0.67 elsewhere in the codebase, caught only by an independent review). See
    tests/test_stage4_pivot.py::test_recentred_null_benchmark_near_067 for the current, gated value,
    and TestFlaggedCellsBenchmark for how many of the real cells fall below it.

    Returns None when there is no strict winner in the full sample (k*=0, nothing is pivotal to name),
    T is too small for a meaningful subsample (fewer than 3 periods in the subsample), or every
    subsample drawn happened to have no strict winner."""
    # PARAMETER VALIDATION. FIXED 2026-09-02 (round-2 10-agent review, CONFIRMED). `n_boot <= 0` and
    # an out-of-range `frac` both silently returned None -- indistinguishable from this function's TWO
    # documented None meanings (no strict winner; subsample too small), so a caller reading None had
    # no way to tell "your parameter is nonsense" from "the data cannot answer this". The identical
    # defect class was hardened in `winner_stability` (n_boot) and `_churn_base_rate` (n_perm) on
    # 2026-09-02; this sibling was missed in that sweep.
    # PARITY (2026-11-23, upgraded 2026-11-25 to R's full as.integer semantics via _r_whole): mirror R's
    # `n_boot <- as.integer(n_boot); if (length!=1 || is.na || n_boot <= 0) stop("pivot_agreement(): ...
    # single positive integer...")`. _r_whole coerces a whole float / numpy int like as.integer (n_boot=2.0
    # RUNS as R does, not a raw range(2.0) crash), and > 2^31-1 mirrors as.integer->NA (an absurd n_boot
    # that would otherwise run for ~hours). A non-whole n_boot (fractional scalar / numeric string) now
    # refuses: E19 whole-number contract, now closed bilingually (the surviving <=0 / >2^31-1 range
    # check keeps R's "single positive integer" wording).
    nb = _require_whole(n_boot, "n_boot", "pivot_agreement(): ")
    if nb <= 0 or nb > _I32_MAX:
        raise ValueError(f"pivot_agreement(): n_boot must be a single positive integer; got {_r_echo(n_boot)}.")
    n_boot = nb
    # TWO-TIER frac guard, mirroring R/pivot.R:99-110 (checked BEFORE seed, matching R's
    # n_boot -> frac -> seed order). Tier 1 (shape/finite): a non-scalar / non-numeric / non-finite frac
    # refuses with "frac must be a single finite number strictly between 0 and 1; got a <type> of length
    # <n>." instead of a raw float()/comparison crash (nan gave the range message; [0.5]/"x" raw-crashed).
    # Same contract as _validate_alpha: a genuine int/float/numpy scalar only (bool excluded per R's
    # is.numeric(TRUE)=FALSE; a length-1 container is refused cleanly where R coerces c(0.5) -- the
    # documented R-vs-Python length-1 idiom). Tier 2 (range) echoes the ORIGINAL frac so an out-of-range
    # INTEGER echoes "got 2" (R sprintf %s), while the comparison coerces via float().
    _nf = np.size(frac)
    try:
        _frac_ok = (isinstance(frac, (int, float, np.integer, np.floating))
                    and not isinstance(frac, (bool, np.bool_))
                    and bool(np.isfinite(frac)))
    except (TypeError, ValueError, OverflowError):
        _frac_ok = False
    if not _frac_ok:
        raise ValueError(f"pivot_agreement(): frac must be a single finite number strictly between 0 and "
                         f"1; got a {type(frac).__name__} of length {_nf}.")
    if not (0.0 < float(frac) < 1.0):
        raise ValueError(f"pivot_agreement(): frac must be strictly between 0 and 1 (it is the "
                          f"fraction of periods kept in each subsample); got {frac}.")
    # PARITY (2026-11-25): R refuses a string/length!=1-vector/overflow seed with
    # "pivot_agreement(): seed must be a single non-negative integer; got <x>." (via as.integer +
    # is.na/length); mirror it so seed="abc"/c(1,2) give R's worded message, not numpy's raw
    # "SeedSequence expects int ...". Validated here (with n_boot) rather than at the default_rng
    # call so it fires before the small-subsample early return, matching R's up-front argument check.
    # A whole float/numpy-int coerces and runs; a non-whole seed refuses: E19 whole-number contract,
    # now closed bilingually.
    si = _require_whole(seed, "seed", "pivot_agreement(): ")
    if si < 0 or si > _I32_MAX:
        raise ValueError(f"pivot_agreement(): seed must be a single non-negative integer; got {_r_echo(seed)}.")
    seed = si
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    T = _validate_losses(L, w)
    w = np.ones(T) if w is None else np.asarray(w, float)
    Lf = {m: np.asarray(L[m], float) for m in L}
    _champ, opp, c = _champ_opp_contributions_core(Lf, w)
    if opp is None:
        return None
    full_pivot = int(np.argmax(c))
    n_sub = int(round(frac * T))
    if n_sub < 3 or n_sub >= T:
        return None
    rng = np.random.default_rng(seed)
    agree = 0
    valid = 0
    for _ in range(n_boot):
        idx = np.sort(rng.choice(T, size=n_sub, replace=False))
        Lsub = {m: v[idx] for m, v in Lf.items()}
        wsub = w[idx]
        _champ_s, opp_s, c_s = _champ_opp_contributions_core(Lsub, wsub)   # loops call cores (8.7.4)
        if opp_s is None:
            continue
        valid += 1
        sub_pivot = idx[int(np.argmax(c_s))]
        if sub_pivot == full_pivot:
            agree += 1
    if valid == 0:
        return None
    return agree / valid
