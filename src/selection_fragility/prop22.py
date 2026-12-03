"""selection_fragility.prop22 — Proposition 2.2, inverted into a k* certificate, plus the
certified-tied subset.

k* itself is untouched from `fragility.py` -- exact, brute-force-verified, the real hook. What's
added here is a reframing: `|t| <= sqrt(Tk/(T-k))` inverts to `k >= T*z^2/(T+z^2)`, a k*<=threshold
certificate of non-significance at the given z, with ZERO simulation. For any T>=14 this threshold is
flat at 3. This is a DESCRIPTIVE INFLUENCE MEASURE (like Cook's distance), never a test in the
hypothesis-testing sense -- it only ever certifies non-significance, never certifies significance.

WHY `z` HERE, NOT `alpha` LIKE THE REST OF THE PACKAGE (NOTED 2026-09-10, round-6 stress-review,
api_consistency lens): every other significance-level parameter in this package is `alpha` (a
bootstrap-based p-value threshold, e.g. `mcs()`/`resolution_report()`). This module's certificate is
a CLOSED-FORM Gaussian critical value with no bootstrap involved, so `z` (e.g. 1.96 for two-sided 5%)
is the natural parameter, not a p-value to compare against one. `z = scipy.stats.norm.ppf(1 -
alpha/2)` converts a two-sided alpha to the equivalent z if you want to think in the rest of the
package's vocabulary; this module does not do that conversion for you since it would add a scipy
dependency this module deliberately avoids (numpy-only, matching mcs.py's own design note)."""
import math
import numpy as np
from .fragility import (_as_loss_dict, _validate_losses, pooled_winner, breakdown_number, _unwrap_panel,
                        _pooled_winner_core, _breakdown_number_core, _require_whole)
def _prop22_threshold(T, z=1.96):
    """Largest k' such that sqrt(T*k'/(T-k')) < z -- any k <= this threshold certifies non-significance
    of the champion-vs-rival gap at the level implied by z (default z=1.96 <-> two-sided 5%)."""
    k = 0
    while k + 1 < T and math.sqrt(T * (k + 1) / (T - (k + 1))) < z:
        k += 1
    return k
def prop22_certifies(k, T, z=1.96) -> bool | None:
    """True iff k* <= the Proposition 2.2 threshold at this T -- i.e. deleting only k periods (out of
    T) is enough to flip the champion's pooled win over its binding rival, which certifies the gap is
    NOT significant at the level implied by z, with no bootstrap and no simulation.
    Returns None (not True/False) when the certificate does not apply:
    - k <= 0: no strict pooled winner exists (an exact tie) -- there is nothing to certify.
    - k >= T: the ranking survives deleting every period -- maximally robust; this bound gives no
      constraint either way and must never be misread as "significant" (this bound only ever
      certifies NON-significance).
    False means k exceeds the threshold -- the bound does not certify non-significance here, which is
    NOT the same as certifying significance (a real t-test or the MCS answers that question).

    SCOPE, NOT ENFORCED HERE (ADDED 2026-11-17, 6-reviewer convergence pass): this function takes a
    bare `k`/`T`, with no visibility into how `k` was computed, so it CANNOT itself check the two
    preconditions below -- the caller must. (1) `k` must come from an UNWEIGHTED `breakdown_number()`
    call (see `certified_tied_subset()`'s own docstring/guard for the CONFIRMED CRITICAL bug this
    produces when violated: a genuinely significant gap silently certified "non-significant"). Feeding
    this function a `k` computed from a weighted `decision_breakdown()`/`breakdown_number()` call
    reproduces that exact defect outside the call sites (`certified_tied_subset()` and `report()`'s
    certificate line) that already guard against it. (2) This certifies the SINGLE binding rival
    named by k*'s definition (min over rivals), not an adaptively re-searched one -- if your workflow
    re-runs `decision_breakdown()` with
    different weight vectors (or any other knob) until a favorable rival turns up, that is a multiple-
    comparisons problem this certificate does not correct for (contrast `mcb_bound()` in resolution.py,
    which DOES Bonferroni-correct for an analogous post-hoc rival-selection problem). A pre-specified
    binding rival from a single, honest call needs no such correction; an adaptively-searched one does.

    Known limitation (H15): k* treats a margin below about 1e-12 of the loss level as a tie, so when
    per-period loss differences are that small relative to the losses themselves, a consistent lead
    can get a small k* (or k* = 0, when the whole margin is below that tolerance, including when the
    pooled winner's own tie rule names the other model) and a false certificate; check the raw
    differences in that regime. A fix is planned.

    Raises ValueError for NaN/non-finite k, T, or z. FIXED 2026-09-02 (10-agent code-review pass):
    this function previously performed zero input validation, unlike every other public function
    in this package (alpha, power, weights, K vs T, ... are all explicitly validated elsewhere).
    NaN/negative inputs silently returned a plausible, confident False (every comparison against
    NaN is False in Python) instead of raising."""
    # E19 whole-number contract (2026-11-25, now closed bilingually): k and T must each be a bare whole
    # number -- a FRACTIONAL scalar (e.g. 10.7) refuses with R's byte-identical "<param> must be a
    # whole number; got <echo>.". (A non-numeric string / length!=1 vector / NaN instead trips prop22's
    # pre-existing finite/length guards FIRST -- "requires finite" / "single value" -- so the worded
    # whole-number message is NOT emitted for those; full string/vector parity is the deferred C-m
    # shape-guard, 1.1.0.) ORDER MATCHES R (verified live 2026-11-25): the length (absent here until
    # C-m) / finite / z>0 checks run FIRST, THEN the whole-number check, THEN the k<=0||k>=T range-
    # return. So k=NaN gives "requires finite" (finite before whole), a fractional-AND-out-of-range
    # k=10.5,T=10 gives "whole number" (whole before range), and a whole out-of-range k=12,T=10 gives
    # NA. Replaces R's old joint "requires k and T to be whole numbers" message with a per-param one;
    # the R side does the same. Check k first, then T.
    # F-5 (parity, 2026-12-02): length check FIRST, mirroring R/prop22.R:40-44 -- a non-scalar k/T/z
    # (e.g. k=[1,2]) refuses with "...requires k, T, z to each be a single value -- got length(...)=..."
    # BEFORE the finite check (which would otherwise raw-crash on math.isfinite([1,2])). np.size gives
    # R's length() for a scalar (1) or a vector/array (its element count).
    _lk, _lT, _lz = np.size(k), np.size(T), np.size(z)
    if not (_lk == 1 and _lT == 1 and _lz == 1):
        raise ValueError(f"prop22_certifies() requires k, T, z to each be a single value -- got "
                         f"length(k)={_lk}, length(T)={_lT}, length(z)={_lz}.")
    if not all(math.isfinite(x) for x in (k, T, z)):
        raise ValueError(f"prop22_certifies() requires finite k, T, z -- got k={k}, T={T}, z={z}")
    if z <= 0:
        raise ValueError(f"prop22_certifies() requires z > 0 (a critical value) -- got z={z}")
    k = _require_whole(k, "k", "prop22_certifies(): ")
    T = _require_whole(T, "T", "prop22_certifies(): ")
    if k <= 0 or k >= T:
        return None
    return bool(k <= _prop22_threshold(T, z=z))
def _weights_are_uniform(w):
    """Shared by certified_tied_subset() (below), report()'s PIVOT section (report.py) -- both call
    prop22_certifies() on a k* that is only valid when it came from UNWEIGHTED breakdown_number() --
    and the MCS weight check (identify._validate_mcs_weights), since the MCS ignores weights."""
    # E21 (parity/PARITY.md section 8.4): scale-free -- the test runs on w / max(w), so uniformity
    # does not depend on the weights' overall scale (an absolute tolerance of 1e-8 called
    # [1e-9, 5e-9] uniform). Same rule as R's .weights_are_uniform(); an all-zero vector counts as
    # uniform.
    u = np.asarray(w, float).ravel()
    if u.size == 0:                  # same answer as R (no weights: nothing non-uniform)
        return True
    m = float(np.max(np.abs(u)))
    if m == 0:
        return True
    u = u / m
    return bool(np.allclose(u, u[0]))
def certified_tied_subset(L, w=None, z=1.96):
    """A no-bootstrap LOWER BOUND on the tied set's size: the champion plus every rival whose pairwise
    k* is certified non-significant by Proposition 2.2 (§2.3). NOT a confidence set, and NOT nested in
    the Model Confidence Set -- the two use different criteria (iid population-sd here vs. the MCS's
    block-bootstrap), so a real panel can and does show the certified subset diverging from the MCS in
    either direction; ship this labelled as a lower bound, never as an alternative MCS.

    Raises ValueError for non-uniform weights. FIXED 2026-09-02 (10-agent code-review pass,
    CONFIRMED CRITICAL finding): this function used to accept an arbitrary, non-uniform `w` (a
    documented, supported feature elsewhere in this package) and thread it straight into a WEIGHTED
    breakdown_number(), then certify that weighted k* using prop22_certifies()'s threshold -- which
    is only proved for the UNWEIGHTED i.i.d. population-sd statistic (see _prop22_threshold's own
    derivation; the companion paper's own validation of this exact bound always calls
    breakdown_number with equal weights, for the same reason). Adversarial search found
    0.30% of random weighted panels produced a FALSE certification -- a genuinely significant gap
    (|t| up to 3.32) certified "non-significant". A uniform weight vector (within the uniformity
    test's tolerance, including the w=None default) is accepted and then REPLACED by equal weights
    (H1, parity/PARITY.md section 8.6): Prop 2.2 is proved for the unweighted k*, and near-uniform
    weights can still change k* on discrete losses, so the champion and every pairwise k* are
    computed with unit weights.

    Known limitation (H15): k* treats a margin below about 1e-12 of the loss level as a tie, so when
    per-period loss differences are that small relative to the losses themselves, a consistent lead
    can get a small k* (or k* = 0, when the whole margin is below that tolerance, including when the
    pooled winner's own tie rule names the other model) and a false certificate; check the raw
    differences in that regime. A fix is planned."""
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    T = _validate_losses(L, w)
    w = np.ones(T) if w is None else np.asarray(w, float)
    if not _weights_are_uniform(w):
        raise ValueError(
            "certified_tied_subset() only supports uniform weights (or w=None) -- Proposition "
            "2.2's bound is proved for the unweighted i.i.d. population-sd statistic, and applying "
            "it to a WEIGHTED breakdown point is unsound (it can falsely certify a genuinely "
            "significant gap as non-significant). For a weighted panel, use the Model Confidence "
            "Set (mcs.py) instead, which supports weights correctly."
        )
    w = np.ones(T)              # H1: the certificate is about the unweighted k* (8.6)
    Lf = {m: np.asarray(L[m], float) for m in L}
    champ = _pooled_winner_core(Lf, w)
    la = Lf[champ]
    subset = {champ}
    for m in sorted(mm for mm in L if mm != champ):
        k, _ = _breakdown_number_core(la, Lf[m], w)   # loops call cores (parity/PARITY.md 8.7.4)
        # k == 0 IS CERTIFIED. FIXED 2026-09-02 (round-2 10-agent review, CONFIRMED SEVERE).
        # `prop22_certifies` returns None for k <= 0 (it is a "not applicable" sentinel, not a
        # verdict), and `if prop22_certifies(...)` treated that None as False -- so the STRONGEST
        # possible evidence of a tie was the one case that failed certification, making the relation
        # NON-MONOTONE in tie strength. Reproduced: five byte-identical models returned a certified
        # tied subset of {m0} (size 1, reading as point identification) while model_confidence_set
        # returned all five; and a rival at k*=2 was certified while a rival byte-identical to the
        # champion, at k*=0, was excluded. k*=0 means the champion does not strictly beat this rival
        # on the full sample at all -- no periods need removing to unseat it -- so |t| is zero or
        # undefined and non-significance is immediate, not merely certifiable.
        if k == 0 or prop22_certifies(k, T, z=z):
            subset.add(m)
    return sorted(subset)
