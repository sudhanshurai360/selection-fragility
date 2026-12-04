"""
selection_fragility.resolution — the resolution report: minimum detectable edge (MDE), selection_regret,
the MCB simultaneous bound, and the R1/R2 refusal rules.

No null distribution is needed anywhere in this module -- every statistic here is either a closed-form
power calculation (MDE, MCB) or a deterministic leave-one-out empirical quantity (selection_regret).
That absence of a null is itself the point: most of this design needs no simulated null at all, unlike
the retired `fragile`/`screen` verdict it replaces.
"""
import warnings

import numpy as np
from scipy.stats import t as tdist

from .fragility import (_as_loss_dict, _validate_losses, pooled_winner, _MAX_ABS_LOSS, _unwrap_panel,
                         _MARGIN_REL_FLOOR, _pooled_winner_core, _r_echo,
                         _require_whole, _I32_MAX)
from ._exact import _scale_weights, _xsum, _xvar, _xwmean, _xmean
from .identify import _validate_alpha
from .prop22 import _weights_are_uniform   # same uniformity gate the warning uses


def _validate_one_sided(alpha, power=None):
    # `_validate_alpha` only checks 0<x<1, which is the right (and only) contract for identify.py's
    # MCS alpha, but MDE/MCB use `z = norm.ppf(1-alpha) + norm.ppf(power)` -- a genuinely one-sided
    # construction that only makes sense for alpha<0.5 (a "more than half the time" significance
    # level is not a significance level) and power>0.5 (a "less likely than a coin flip" power target
    # is not a power target). alpha=0.7 makes mcb_bound() produce a bound TIGHTER than the observed
    # point estimate it is supposed to bound (violating the function's own documented "never tighter
    # than the observed edge" invariant), and power=0.01 makes minimum_detectable_edge() go NEGATIVE,
    # which then defeats resolution_report()'s own R1 refusal gate (a nonsensical negative MDE
    # trivially clears any observed edge, reporting "resolved" when it should refuse). Neither is
    # caught by the generic 0<alpha<1 check used elsewhere in the package.
    _validate_alpha(alpha)
    if alpha >= 0.5:
        raise ValueError(f"alpha must be < 0.5 for a one-sided bound to be meaningful (alpha={alpha} "
                          f"would make the critical value non-positive, so the reported bound could "
                          f"come out TIGHTER than the observed edge it is supposed to bound); got {alpha}.")
    if power is not None:
        # Pass name="power" so an out-of-(0,1) power (e.g. 1.5) refuses with "power must be strictly
        # between 0 and 1 ...", not "alpha must be ...". The power>0.5 check follows.
        _validate_alpha(power, name="power")
        if power <= 0.5:
            raise ValueError(f"power must be > 0.5 (a power target at or below a coin flip is not a "
                              f"real power target, and makes the minimum detectable edge go "
                              f"negative); got {power}.")


def _effective_n(w):
    # Kish's (1965) effective sample size for a weighted mean: n_eff = (sum w)^2 / sum(w^2).
    # Reduces to exactly T when `w` is uniform (n_eff = (T*c)^2/(T*c^2) = T for any constant c);
    # falls toward 1 as weight concentrates onto a single period. See `_weighted_se`'s comment for
    # why this alone is not sufficient -- the variance ESTIMATE also has to stay unweighted.
    #
    # Squaring a weight here overflows float64 (~1.8e308) once weights reach ~1e155, silently
    # returning NaN with zero exception and zero visible warning at the call site: e.g. uniform
    # w=full(30, 1e160) passes every weight-validity check, including the MCS uniformity gate, yet
    # would make resolution_report() return a fully-formed dict with mde=nan,
    # significance_boundary=nan, resolved=False and no error. The shared weight helper caps every
    # weight at 1e100, so such weights cannot reach the public functions.
    w = np.asarray(w, float)
    # Not reachable through the public functions (the shared weight helper refuses such weights first);
    # kept so a future path that skips validation cannot return NaN silently.
    if np.any(np.abs(w) > _MAX_ABS_LOSS):
        raise ValueError(f"weights must not exceed {_MAX_ABS_LOSS:.0e} in magnitude; only relative weights "
                         f"matter, so rescale them.")
    # Only "every weight tiny" is a hazard here (S(w*w) = 0, so n_eff = 0/0); a bound on EACH weight
    # would refuse legitimate weights such as 0.9**(T - t) over long T. Computing
    # (S(u) * S(u)) / S(u * u) on the scaled weights u means tiny weights no longer need refusing;
    # all-zero weights keep the existing message.
    u = _scale_weights(w)
    su = _xsum(u)
    return (su * su) / _xsum(u * u)


def _weighted_se(diff, w):
    # SE of the weighted mean uses Kish's design-effect formulation (standard survey-statistics
    # practice), `Var(weighted mean) = sigma^2 / n_eff` under a homoscedastic assumption: estimate
    # sigma^2 -- the noise level of an INDIVIDUAL period's differential -- from the plain, UNWEIGHTED
    # sample variance (a property of the data, not of how it happens to be weighted), and divide by
    # n_eff, not the raw period count T. Computing SE as `sqrt(weighted_variance(diff, w)) / sqrt(T)`
    # instead is wrong: as weight concentrates onto one period (realistic for observation-count
    # weights -- e.g. a state-population-weighted panel where one state dwarfs the rest), the WEIGHTED
    # VARIANCE collapses toward the single dominant point's own (zero) deviation from the weighted
    # mean while T stays fixed, so SE (and therefore MDE) shrinks toward zero instead of growing to
    # reflect that only about ONE period of real information remains. (At realistic magnitudes: with
    # weight[0] going from 1 to 1e8 on an otherwise-uniform T=30 weight vector, the weighted variance
    # falls from 0.0262 to ~0.0 while the unweighted variance of the same `diff` array stays exactly
    # 0.0262 -- the collapse is an artifact of the weighted variance estimator under skew, not a real
    # change in the noise level.) Correcting only the denominator (T -> n_eff) is not enough on its
    # own: the collapsing weighted-variance numerator must also be replaced, or MDE still shrinks
    # toward zero at extreme weight[0], just less steeply and with a spurious non-monotonic hump at
    # moderate skew. Under uniform weights the corrected formula is numerically identical to the
    # simple one (weighted variance with uniform weights IS the unweighted variance, and n_eff==T),
    # so every uniform-weight result is unchanged.
    # The sample variance must use ddof=1, not np.var's default ddof=0 (population variance, dividing
    # by T): the standard SE-of-the-mean formula requires the ddof=1 sample variance. ddof=0
    # understates SE by exactly sqrt((T-1)/T) -- worst at small T, which is this package's own worst
    # case. At T=2 (the minimum panel size): champ=[10,10], rival=[10.4,12.4] gives ddof=0 SE=0.707
    # (resolved=True) but ddof=1 SE=1.0 (resolved=False) -- ddof=0 overstates precision, the unsafe
    # direction.
    # The T>=2 guard below is required because the ddof=1 sample variance is undefined for T=1
    # (divides by T-1=0). Without it, L={'champ':[1.0],'rival':[2.0]} returns mde=nan,
    # significance_boundary=nan, mcb_bound=nan (RuntimeWarning only, no exception); downstream in
    # resolution_report, NaN comparisons are always False in Python, so `resolved` silently comes out
    # False -- a plausible-looking verdict built on undefined arithmetic. These public functions are
    # callable directly on a raw dict without going through LossPanel's own T>=2 check, so the guard
    # must be enforced here too, matching identify.py's independent validation for the same reason.
    # I.I.D. ASSUMPTION, NOT HAC-CORRECTED: this
    # estimates Var(weighted mean) = sigma^2/n_eff under an implicit assumption that successive
    # per-period (rival - champion) differentials are uncorrelated. Forecast loss differentials are
    # canonically autocorrelated in practice (the reason Diebold-Mariano's own test uses a HAC/
    # long-run-variance estimator, and the reason this package's OWN mcs()/model_confidence_set()
    # runs a block bootstrap rather than an i.i.d. variance formula). Under positive autocorrelation
    # (the common real-world case), this SE understates the true uncertainty, so
    # minimum_detectable_edge()/significance_boundary()/mcb_bound()/resolution_report() can report
    # more confidence (a smaller MDE, a "resolved" read) than the data actually supports. No HAC/
    # Newey-West correction is implemented here; if autocorrelation is a live concern for your
    # panel, prefer mcs()/model_confidence_set()'s block-bootstrap-based identification over this
    # module's closed-form significance reads, or inspect the ACF of `diff` yourself before trusting
    # a "resolved" verdict.
    T = len(diff)
    if T < 2:
        raise ValueError(f"need at least 2 periods to estimate a standard error; got T={T}.")
    n_eff = _effective_n(w)
    var = _xvar(diff)   # corrected two-pass variance
    return float(np.sqrt(var) / np.sqrt(n_eff))


def _binding_rival(L, w, champ):
    """The rival CLOSEST to the champion on pooled weighted mean -- the one whose comparison actually
    defines how resolved this decision is. MDE must be computed against this rival, never averaged
    across all rivals: a distant rival cannot make a close call look more resolved than it is.

    NOT THE SAME MODEL AS fragility.py's "binding_opponent": fragility.py's `decision_breakdown`/
    `fragility()` pick `binding_opponent` by the FEWEST-DELETIONS criterion (k*); this function picks
    by CLOSEST POOLED MEAN. Different criteria, can name different models on the same panel (18.25%
    disagreement measured across 20,000 random panels) -- see fragility.py's `decision_breakdown`
    docstring for the full account.

    The tie-break uses `sorted(rivals)`, independent of dict/column insertion order, matching every
    OTHER tie-break in this package (`pooled_winner`, `decision_breakdown`, `per_period_winner`, and
    `identify.py`'s own column-sort). `min(rivals, key=...)` on an exact tie for "closest mean to
    champion" silently resolves to whichever tied rival happens to sort first by dict order, not by
    name: through the full public API, identical data built with dict keys in a different order
    flips MDE from 12.7% to 14.7% and could flip the RESOLUTION verdict outright ("resolved" vs
    "cannot determine") -- the flagship report field, driven purely by Python's dict iteration order.
    `sorted(rivals)` makes the tie-break depend only on model IDENTITY.

    The sorted-name tie-break above only guards an EXACT float tie of `abs(means[m]-means[champ])`;
    this comparison is also floored to a relative tolerance for NEAR-ties, the same degenerate-tie-
    floor used in pooled_winner() and in this module's own selection_regret(). Without it, with two
    rivals tied at the champion's pooled mean to within float64 noise, a uniform weight rescaling
    (w -> w*1e-6, mathematically a no-op for np.average's ratio) flips which rival compares closer,
    changing binding_rival, significance_boundary by 73%, and the headline `resolved` verdict itself
    -- on data whose only change was the unit the weights happen to be expressed in. The floor works
    the same way pooled_winner() floors its own tie: `means` here are already weight-scale-invariant
    RATIOS (np.average divides by sum(w)), so the tolerance must be too -- NO `wscale`/`_pair_scale`
    term, exactly per pooled_winner's own comment on this point ("the ratio np.average returns is
    already loss-scale magnitude regardless of w's scale"). Reusing `_pair_scale` (which DOES carry a
    `mean(w)` factor, appropriate for RAW un-normalized margins like `_edge_components`'s own
    `M = sum(w*diff)`, not for a ratio) leaves the w*1e-6 case still flipping `binding_rival`."""
    u = _scale_weights(w)   # exact weighted means on the scaled weights, with the tie floor
    su = _xsum(u)
    means = {m: _xwmean(np.asarray(L[m], float), u, su) for m in L}
    rivals = [m for m in L if m != champ]
    dists = {m: abs(means[m] - means[champ]) for m in rivals}
    best_dist = min(dists.values())
    tied = [m for m in rivals
            if dists[m] - best_dist <= _MARGIN_REL_FLOOR * (abs(means[m]) + abs(means[champ])) / 2.0]
    return min(tied)


def _edge_components(L, w):
    """Shared setup for `minimum_detectable_edge`/`significance_boundary`/`mcb_bound`/
    `resolution_report`: the champion, its binding rival, the per-period (rival - champion)
    differential, its SE (Kish-corrected under weights), and both models' mean loss levels.

    `significance_boundary`, `minimum_detectable_edge`, and `mcb_bound` would otherwise duplicate
    this setup near-verbatim -- exactly the "same computation needed in several places, only some of
    which get a fix when one of them changes" shape that caused `_binding_rival`'s own order-
    dependence bug (fixed in `identify.py`, missed in this module's copy of the same tie-break
    logic). One shared computation means a future fix to the tie-break, the SE formula, or the scale
    only has to happen once, here."""
    champ = pooled_winner(L, w)
    rival = _binding_rival(L, w, champ)
    la = np.asarray(L[champ], float)
    lb = np.asarray(L[rival], float)
    diff = lb - la
    se = _weighted_se(diff, w)
    u = _scale_weights(w)   # exact weighted means on the scaled weights
    su = _xsum(u)
    mean_champ = _xwmean(la, u, su)
    mean_rival = _xwmean(lb, u, su)
    return champ, rival, diff, se, mean_champ, mean_rival


def _scale(mean_champ):
    # abs(): a "loss level" used as a denominator must be a magnitude, not a signed value -- on a
    # synthetic panel noisy enough to put the champion's mean below zero, a signed scale flips the
    # sign of every downstream fraction (a strictly non-negative MDE numerator over a negative scale
    # comes out negative).
    return abs(mean_champ) if abs(mean_champ) > 1e-12 else 1.0


def minimum_detectable_edge(L, w=None, power=0.80, alpha=0.05):
    """The smallest true edge (as a fraction of the champion's loss level) this panel could detect at
    the given power and one-sided significance level, against the BINDING (closest) rival -- not an
    average across rivals, since a distant rival cannot make a close call look resolved. One-sided
    MDE: `(t_alpha + t_power) * SE`, `SE = std(diff, ddof=1)/sqrt(n_eff)`, `diff` the per-period
    (rival - champion) loss differential. Zero-variance (deterministic) panels give SE=0 and
    therefore MDE=0 -- any nonzero edge is detectable with certainty. No clipping: an MDE exceeding
    100% of the loss scale is a real, correctly-reported "you cannot resolve any practical edge
    here" result, not an error.

    `alpha` HERE IS INDEPENDENT OF `mcs()`/`identified()`/`mcs_size()`'s OWN `alpha`: this module's
    default (0.05) is a conventional one-sided significance level for a power calculation; the MCS
    family's default
    (0.10) is Hansen-Lunde-Nason's own convention for their equal-predictive-ability test. Both are
    individually standard for what they each control -- they are not meant to be the same number,
    and passing one where the other is expected is a real mistake this docstring exists to head off.

    `se` is ESTIMATED from the same small sample (ddof=1 sample variance over T periods), which is
    exactly the textbook case for a Student-t critical value with df=T-1, not a normal (z) one.
    t-critical > z-critical always, growing sharply as T shrinks (df=1: t=6.31 vs z=1.645, a 283%
    gap), so a z-approximation would systematically UNDERSTATE the boundary needed -- overstating
    precision, the same unsafe direction as the ddof=0-vs-1 distinction in `_weighted_se`, just
    manifesting in the choice of DISTRIBUTION rather than the choice of variance divisor. At T=2
    (this package's own documented floor), two models whose losses move together (a routine real
    pattern -- shared macro shocks) give `mde ~ 1.5e-16` under z -- the tool claiming it could detect
    an arbitrarily tiny true edge with 80% power from two data points. `(t_alpha+t_power)*SE` with
    df=T-1 is the standard t-approximation to the exact MDE (the
    fully exact planning quantity requires the noncentral t-distribution's inverse; this t-quantile
    sum is the widely-used applied approximation to it, exact only in the normal/known-variance
    limit as T grows -- consistent with how this module already documents MDE as an approximation,
    not a promise of exactness).

    ASSUMES NO AUTOCORRELATION in the per-period (rival - champion) differential -- see
    `_weighted_se`'s docstring for why this can matter and what to do instead when it does."""
    _validate_one_sided(alpha, power)
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    T = _validate_losses(L, w)
    w = np.ones(T) if w is None else np.asarray(w, float)
    _champ, _rival, _diff, se, mean_champ, _mean_rival = _edge_components(L, w)
    crit = tdist.ppf(1 - alpha, df=T - 1) + tdist.ppf(power, df=T - 1)
    return float(crit * se) / _scale(mean_champ)


def significance_boundary(L, w=None, alpha=0.05):
    """The one-sided significance threshold against the BINDING (closest) rival: `t_alpha * SE`, as a
    fraction of the champion's loss level. An observed edge clearing this bound is statistically
    significant at level `alpha` (one-sided) -- this is the correct decision threshold for whether an
    OBSERVED edge is real, distinct from `minimum_detectable_edge` (which additionally bakes in a
    power target and answers a different, PLANNING question: "what is the smallest true effect this
    sample size could reliably detect", not "is the effect I actually observed real").

    `resolution_report`'s R1 rule compares the observed edge against this boundary, NOT against
    `minimum_detectable_edge` ((z_alpha+z_power)*SE). By simulation: at true_edge == the reported
    MDE, "observed_edge >= MDE" fires only ~52% of the time -- not the claimed 80% power -- because
    MDE bakes in a SECOND critical value (z_power) on top of the significance threshold, so requiring
    the OBSERVED value to also clear that inflated bar collapses the test back to roughly a coin flip
    at its own advertised detection point. This function's boundary, compared against the same
    construction, hits ~79.4% -- essentially exactly the claimed power, because it IS the standard
    one-sided significance test MDE's own derivation assumes. `minimum_detectable_edge` is still
    reported in `resolution_report` as honest planning context; it must never be used as the
    significance decision threshold itself.

    This is the EXACT decision threshold R1 gates `resolved` on, and `se` is estimated from the same
    small sample -- textbook grounds for a Student-t critical value (df=T-1), not a normal one,
    exactly the same reasoning applied to `minimum_detectable_edge` above (see its docstring for the
    T=2 repro). This one is exact, not an approximation: a boundary built from an ESTIMATED variance is
    precisely the one-sample/paired t-test's own critical value, no noncentral-distribution
    approximation involved.

    ASSUMES NO AUTOCORRELATION in the per-period (rival - champion) differential -- see
    `_weighted_se`'s docstring for why this can matter and what to do instead when it does."""
    _validate_one_sided(alpha)
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    T = _validate_losses(L, w)
    w = np.ones(T) if w is None else np.asarray(w, float)
    _champ, _rival, _diff, se, mean_champ, _mean_rival = _edge_components(L, w)
    crit = tdist.ppf(1 - alpha, df=T - 1)
    return float(crit * se) / _scale(mean_champ)


def mcb_bound(L, w=None, alpha=0.05):
    """MCB-style simultaneous bound: "the champion's true edge over the best rival could be as large
    as X%, at 1-alpha confidence" -- no test, so no power ceiling. A one-sided (1-alpha) UPPER
    confidence bound on the edge against the BINDING (closest) rival specifically -- "the best rival"
    is singular here: the strongest real competitor, not a worst case
    across every rival.

    This is an upper bound on how much BETTER the champion's true advantage could be, never a bound
    on how much worse it could be: `bound = point + t_crit*SE` with `point` already the champion's
    positive observed edge means `bound` is by construction ALWAYS >= the observed edge (see the "by
    construction never tighter" note below). A "may be up to X% WORSE than the best rival" reading
    would be incorrect -- that would require `point - t_crit*SE`, a DIFFERENT quantity this function
    does not compute, and would need its own from-scratch coverage validation (a possible future
    addition, e.g. a separately-named function, not conflated with this one). In the README's own
    shipped example: edge=6.8%, bound=44.8%, a value only possible as an upper bound on "better,"
    not "worse." The math is coverage-tested (see test_matched_coverage_across_tied_rival_counts
    below).

    SELECTION-EFFECT CORRECTION: `_binding_rival` picks whichever rival's SAMPLE mean looks closest
    to the champion, so building the bound from that rival's own SE with a plain z_alpha critical
    value, with no correction for having picked it post-hoc out of several candidates, undercovers:
    a coverage simulation (K-1 genuinely tied rivals) shows actual coverage of the claimed 95% bound
    degrading well below nominal as the number of tied rivals grows, worsening monotonically -- the
    classic winner's-curse/selective-inference problem. Taking the max over ALL rivals' own point
    differences with an alpha/(K-1)-corrected z is drastically too conservative on real panels (most
    series carry several distant, obviously-uncompetitive rivals whose own point difference alone
    dominates that max, which is the wrong question -- "how bad is my worst rival" instead of "how
    much worse might my real competitor be"). The correction that restores calibrated coverage
    applies the Bonferroni correction to the CRITICAL VALUE only, still evaluated against the single
    BINDING rival's own point and SE -- correcting for the act of selecting among K-1 candidates
    without changing which comparison is being bounded. `point + t_{alpha/(K-1), df=T-1} * SE`, reported as a
    fraction of the champion's loss level -- by construction never tighter than the observed
    point-estimate edge, since the critical value and SE are both non-negative and the champion's mean
    is the global minimum by definition. The current coverage numbers are gated, not stated here --
    see tests/test_stage2_resolution.py::test_matched_coverage_across_tied_rival_counts for the
    verified figures; a number in this docstring would drift the next time this formula changes and
    nothing would catch it.

    ASSUMES NO AUTOCORRELATION in the per-period (rival - champion) differential -- see
    `_weighted_se`'s docstring for why this can matter and what to do instead when it does."""
    _validate_one_sided(alpha)
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    # No dedicated "need at least 2 models for an MCB bound" check here: _validate_losses() below
    # already raises a ">=2 models" ValueError on the same condition, on the same data, and runs
    # first, so a separate check would be unreachable dead code. Matches how every sibling function
    # in this module relies solely on _validate_losses for this case.
    T = _validate_losses(L, w)
    w = np.ones(T) if w is None else np.asarray(w, float)
    models = list(L)
    _champ, _rival, diff, se, mean_champ, _mean_rival = _edge_components(L, w)
    n_rivals = len(models) - 1
    # the point is the exact weighted mean of the per-period differences, S(u * diff) / S(u) on the
    # scaled weights -- the correctly rounded value -- not mean_rival - mean_champ, which rounds twice.
    u = _scale_weights(w)
    point = _xwmean(diff, u, _xsum(u))
    #
    # Same z-vs-t issue as `significance_boundary`: `se` is estimated from the same small sample, so
    # the Bonferroni-corrected critical value must come from a Student-t distribution (df=T-1), not a
    # normal one, for the same reason and with the same exact (non-approximate) justification.
    crit = tdist.ppf(1 - alpha / n_rivals, df=T - 1)
    bound = point + crit * se
    return bound / _scale(mean_champ)


def selection_regret(L, weights=None, *, w=None):
    """Leave-one-period-out (LOO) cost of the picking RULE, not of any single model: for each held-out
    period t, recompute the pooled champion from the remaining T-1 periods (under the SAME weights as
    the pooled estimate -- a skewed weight vector must actually change which fold-champion gets
    picked, not be silently dropped in the refit loop), then measure that fold-champion's realised
    regret at period t against whichever model was actually best AT that period. The weighted average
    over all T folds (weighted by each held-out period's own weight) is `selection_regret` -- an
    empirical, backward-looking answer to "what has this picking rule actually cost, historically",
    complementing MDE's forward-looking "what precision does my sample size buy me". No RNG anywhere
    in this statistic -- fully deterministic given the data.

    `w=` is accepted as an alias for `weights=`: every sibling function in this module
    (minimum_detectable_edge, significance_boundary, mcb_bound, resolution_report) names this
    parameter `w`, so a caller who learned that convention from any one of them would otherwise get a
    raw TypeError the first time they called this function the same way. `weights` is kept as the
    positional/primary name -- it shipped in
    the published v1.0.0 and a semver patch release must not break it -- `w` is keyword-only and
    purely additive."""
    if w is not None:
        if weights is not None:
            raise TypeError("selection_regret() got both 'weights' and 'w' -- pass only one; they "
                             "are the same parameter (w is an alias for backward-compatible weights).")
        weights = w
    L, weights = _unwrap_panel(L, weights)
    L = _as_loss_dict(L)
    T = _validate_losses(L, weights)
    w = np.ones(T) if weights is None else np.asarray(weights, float)
    if T < 3:
        raise ValueError(f"need at least 3 periods for leave-one-period-out selection_regret; got T={T}.")
    # If all positive weight sits on a single period, leaving that period out yields a fold with no
    # weight to pick a champion from. `position` below is the 1-based index of the single positive
    # weight.
    _pos = np.flatnonzero(w > 0)
    if _pos.size == 1:
        raise ValueError(
            f"selection_regret(): all of the positive weight is on a single period (position {int(_pos[0]) + 1}), so "
            f"leaving that period out leaves a fold with no weight to pick a champion from. Spread the "
            f"weight across at least two periods, or drop the zero-weight periods before calling."
        )
    models = list(L)
    M = {m: np.asarray(L[m], float) for m in models}
    regrets = np.empty(T)
    for t in range(T):
        keep = np.arange(T) != t
        # The fold champion is picked via pooled_winner()'s core, not a raw un-floored
        # `min(sorted(models), key=...)` on the fold means: on a near-tied fold the raw min can
        # silently disagree with pooled_winner()'s documented _MARGIN_REL_FLOOR degenerate-tie logic,
        # which every OTHER champion pick in this package (including the whole-panel champion
        # selection_regret is itself benchmarked against implicitly) goes through. Routing through
        # pooled_winner() keeps a fold's champion in agreement with what the rest of the package
        # would call the champion on that same fold.
        fold_champ = _pooled_winner_core({m: M[m][keep] for m in models}, w[keep])   # loops call cores
        best_at_t = min(M[m][t] for m in models)
        regrets[t] = M[fold_champ][t] - best_at_t
    u = _scale_weights(w)   # the exact weighted mean on the scaled weights
    return _xwmean(regrets, u, _xsum(u))


def resolution_report(L, w=None, alpha=0.05, power=0.80, mcs_alpha=0.10, mcs_seed=0):
    """R1/R2 refusal rules: a resolution-dependent read must refuse rather than print a
    confidently-looking number when the data cannot support it.

    R1 -- resolved: the observed edge against the binding rival is statistically significant at
    level `alpha` (one-sided) -- clears `significance_boundary`, NOT the (larger) `minimum_
    detectable_edge`. Below this, `resolved=False` and downstream resolution-dependent fields must
    be read as "cannot determine at this T", not as a small-but-precise-looking number. `mde` is
    still reported alongside `observed_edge` as honest planning context ("the smallest effect this
    sample size could reliably detect at `power`"), but is no longer the decision threshold itself
    -- see `significance_boundary`'s docstring for why comparing the observed edge against the full
    MDE only delivers ~50% power instead of the claimed `power`.

    R2 -- fragility_read: any fragility-adjacent read requires the champion to be point-identified
    (|MCS|==1) first; otherwise it is refused (`"undetermined"`) rather than answered on top of a
    decision that was never identified in the first place.

    Accepts a `LossPanel` directly, matching `report()`/`compare()`, as well as a raw
    `{model: array}` dict or DataFrame -- so the same `LossPanel` already built for `report()` can
    be passed straight through.

    `resolved`/`mde`/`significance_boundary` ASSUME NO AUTOCORRELATION in the per-period loss
    differential -- see `_weighted_se`'s docstring. `fragility_read`'s `identified` check does not
    share this assumption (it goes through the block-bootstrap MCS), but the R1 `resolved` gate
    does; a "resolved" read can overstate confidence under autocorrelated losses.

    `mcs_seed` controls the seed of `fragility_read`'s `identified` check, a bootstrap-based MCS
    call: on a genuinely borderline panel the identified/not-identified verdict can be seed-sensitive
    (see `mcs.py`'s "Adversarial use" README section for a quantified example: a ~37-42 percentage-
    point swing across seed=1..300 on one borderline panel). It lets a caller check multiple seeds
    explicitly rather than trusting one fixed-seed call.
    """
    from .identify import identified as _identified

    # ENTRY-GUARD ORDER: validate the scalar args mcs_alpha then mcs_seed BEFORE unwrapping/validating
    # the losses (mcs_alpha -> mcs_seed -> losses). A bad mcs_alpha/mcs_seed must be refused even when
    # the losses are ALSO bad (e.g. <2 models); validating losses first would surface the losses error
    # where the mcs_alpha one belongs. The individual messages are unchanged; only their ORDER
    # relative to the losses checks matters here.
    # mcs_alpha must also be validated BEFORE the _identified() try/except below, whose "undetermined"
    # fallback exists only for the non-uniform-weight MCS refusal, not a bad mcs_alpha.
    _validate_alpha(mcs_alpha, name="mcs_alpha")
    # A string/length!=1-vector/negative/overflow/non-whole mcs_seed refuses with "resolution_report():
    # mcs_seed must be a single non-negative integer; got <x>." (whole-number contract). This must
    # also precede the _identified() try/except so a bad seed is not swallowed into "undetermined".
    _msi = _require_whole(mcs_seed, "mcs_seed", "resolution_report(): ")
    if _msi < 0 or _msi > _I32_MAX:
        raise ValueError(f"resolution_report(): mcs_seed must be a single non-negative integer; got {_r_echo(mcs_seed)}.")
    mcs_seed = _msi
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    T = _validate_losses(L, w)
    ww = np.ones(T) if w is None else np.asarray(w, float)
    champ, rival, _diff, _se, mean_champ, mean_rival = _edge_components(L, ww)
    observed_edge = (mean_rival - mean_champ) / _scale(mean_champ)
    # mde/sig_boundary still go through the PUBLIC functions (not `_edge_components` inline) so this
    # dict's fields are always identical to what a caller gets calling minimum_detectable_edge()/
    # significance_boundary() directly on the same data -- a guaranteed consistency, at the cost of
    # recomputing champ/rival/SE a second time internally. T is small enough that this is free.
    mde = minimum_detectable_edge(L, ww, power=power, alpha=alpha)
    sig_boundary = significance_boundary(L, ww, alpha=alpha)
    resolved = bool(observed_edge >= sig_boundary)

    # `ww` is threaded through to `_identified`: calling `_identified(L, alpha=mcs_alpha)` with no
    # weights would compute identification on the UNWEIGHTED panel while `champ`/`observed_edge` above
    # are computed WITH `ww` -- a mismatch that could let `report()` mark a model both "(champion)"
    # and "excluded" from a supposedly-identified MCS in the same breath when custom weights are
    # used. `identified()` refuses outright on a genuinely non-uniform `ww` (see
    # `identify._validate_mcs_weights`) rather than silently dropping it; uniform weights (the common
    # case) are unaffected.
    # A genuinely non-uniform `ww` makes `_identified()` refuse outright (see the comment above).
    # report() catches this ValueError and falls back to an "undetermined" read (report.py, R2's
    # fallback dict); the try/except here lets resolution_report() degrade the same way when called
    # directly on a realistic weighted panel (e.g. patient-count-weighted multi-site registry data)
    # rather than crashing raw and uncaught. Unlike report.py's external fallback (which has to NaN
    # out resolved/observed_edge/mde too, since it doesn't have them in scope), this preserves the
    # REAL already-computed values above -- only is_identified/fragility_read actually depend on the
    # failing MCS call.
    try:
        is_identified = bool(_identified(L, alpha=mcs_alpha, w=ww, seed=mcs_seed))
    except ValueError:
        is_identified = None
        fragility_read = "undetermined"
    else:
        if not is_identified:
            fragility_read = "undetermined"
        elif not resolved:
            fragility_read = "undetermined"
        else:
            fragility_read = "resolved"

    # Weight-volatility screening warning. Non-uniform weights that correlate POSITIVELY with the
    # per-period differential's squared residuals can make _weighted_se() (RAW unweighted variance)
    # understate the true SE. Gated on `resolved` (not fragility_read), only the closest-mean rival's
    # differential, CV>0.3 then r>0.2.
    if resolved and len(ww) >= 4 and not _weights_are_uniform(ww):
        uw = _scale_weights(ww)
        cv_w = float(np.sqrt(_xvar(uw)) / _xmean(uw))
        if np.isfinite(cv_w) and cv_w > 0.3:
            _c, _rv, _diff, _se, _mc, _mr = _edge_components(L, ww)
            dd = _diff - _xmean(_diff)
            resid2 = dd * dd
            with np.errstate(invalid="ignore"):
                wv_cor = float(np.corrcoef(ww, resid2)[0, 1])
            if np.isfinite(wv_cor) and wv_cor > 0.2:
                warnings.warn(
                    f"resolution_report(): weights are non-uniform (CV={cv_w:.2f}) and POSITIVELY correlate with "
                    f"the per-period differential's volatility (r={wv_cor:.2f}) -- .weighted_se() uses the RAW, "
                    f"UNWEIGHTED variance (only the effective-sample-size denominator uses the weights), "
                    f"which can understate the true SE when high-weight periods are also the volatile ones. "
                    f"This is a CHEAP SCREENING HEURISTIC on one realization of the data, not a confirmed "
                    f"diagnosis -- it can and does fire on panels where the understatement isn't actually "
                    f"severe, especially at small T. Treat it as a prompt to sanity-check this 'resolved' "
                    f"read yourself, not as proof the read is wrong; see resolution_report()'s @section "
                    f"Assumption for the confirmed scope of this issue.",
                    UserWarning, stacklevel=2,
                )

    return {
        # `champ` is computed locally above (via _edge_components); placing it in this dict saves a
        # caller from separately calling pooled_winner() to learn WHICH model the resolution/rival/
        # edge fields are about. Purely additive (a new key).
        "champion": champ,
        "resolved": resolved,
        "observed_edge": observed_edge,
        "mde": mde,
        # the ACTUAL decision boundary `resolved` is computed against -- exposed so the R1 decision
        # is auditable rather than implicit. `mde` remains separate, unchanged planning context; the
        # two are equal only when power=0.5 (z_power=0).
        "significance_boundary": sig_boundary,
        "binding_rival": rival,
        "identified": is_identified,
        "fragility_read": fragility_read,
    }
