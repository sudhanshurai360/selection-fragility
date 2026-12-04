"""
selection_fragility.fragility — the decision breakdown point (k*) and ranking-fragility diagnostics.

The question it answers: on a pooled accuracy metric, how FEW evaluation periods must you delete before the
"best model" changes? A low number means the pooled verdict rests on a handful of periods (e.g. one shock) and is
fragile — don't trust it. A high number means the ranking is robust.

Lineage: this repurposes the breakdown-point idea (Hampel; Donoho & Huber) and the clinical-trials Fragility Index
(Walsh et al. 2014, J. Clin. Epidemiol. — the minimum number of outcomes to flip statistical significance) to a
model-selection decision on a WEIGHTED PANEL of per-period losses. It complements the Model Confidence Set (which
models are statistically tied) by quantifying how trustworthy the ranking itself is to a few influential periods.

Design: k* is defined on the FIXED-WEIGHT ADDITIVE loss-differential margin, so deleting periods is exactly additive
and the greedy algorithm is provably optimal (and O(T log T)). Inputs are the per-period, cross-sectionally-aggregated
scaled losses (e.g. per-year MASE) plus per-period weights (e.g. observation counts).


NOTE ON WEIGHTS. `w` supports non-uniform per-period weighting (e.g. observation counts), and the
greedy is exact for ANY fixed weights. The weighting choice can change both the pooled winner and k*
on some panels, so weight sensitivity is worth checking rather than assumed away.
"""
import math
import numbers
import warnings

import numpy as np

from ._exact import _scale_weights, _xmean, _xmedian, _xsum, _xwmean


def _unwrap_panel(L, w):
    """Accept a `LossPanel` directly on the raw-array tier (`pooled_winner`, `decision_breakdown`,
    `winner_stability`, `fragility()`), matching `report()`/`compare()`/`resolution_report()`.

    These four public entry points accept a `LossPanel` as well as a `{model: array}` dict, so a user
    who just built one for `report()` can pass it here too rather than getting a confusing internal
    `AttributeError`. Uses the same duck-type check and w-from-panel-if-not-given rule as
    `resolution_report()`. Call this FIRST, before any other operation on `L` (anything that iterates
    `L` as a dict would break on a raw `LossPanel`).
    """
    if hasattr(L, "losses") and hasattr(L, "labels"):     # duck-typed LossPanel
        if w is None:
            w = L.weights
        L = L.losses
    return L, w


def _as_loss_dict(L):
    """Accept a pandas DataFrame (columns = models, rows = periods) as well as {model: array}.

    Users hold per-period losses in a DataFrame far more often than in a dict, and the previous code half-accepted one
    by accident: `L.items()` on a DataFrame does yield (column, Series) pairs, so most of the maths happened to
    work -- but `len(L) < 2`, the "need at least two models" guard, counts ROWS on a DataFrame. A single-model
    frame with 30 rows therefore sailed past the guard it was supposed to trip. Coercing explicitly here makes the
    supported input types deliberate rather than incidental, and preserves column order so results are stable.
    """
    if hasattr(L, "columns") and hasattr(L, "to_dict"):          # duck-typed DataFrame; no hard pandas dependency
        return {str(c): np.asarray(L[c], float) for c in L.columns}
    return L


def _validate_losses(L, w=None):
    """Guard against the common footguns -- fewer than 2 models, ragged/empty arrays, and non-finite (NaN/inf) losses
    -- any of which would otherwise produce a CONFIDENT BUT MEANINGLESS answer (a single NaN silently poisons the
    pooled mean and can crown a spurious 'winner'). Returns the per-period length T."""
    # Check that L is dict-like before `len(L) < 2`: a plausible first mistake for a new user
    # (passing a plain list, a string, None, or a LossPanel object itself instead of its .losses)
    # would otherwise raise a raw AttributeError/TypeError deep inside numpy/Python rather than a
    # clear package message. One case is actively misleading: `identified([1,2,3])` does NOT raise
    # cleanly -- `sorted(L)` on a list silently reinterprets its VALUES as if they were dict keys,
    # producing a message that falsely implies a real model named '1' was passed. report()/compare()
    # already have explicit LossPanel type guards; the raw-array tier (pooled_winner,
    # decision_breakdown, fragility(), resolution_report and siblings, ...) needs this one.
    if not hasattr(L, "items"):
        raise TypeError(
            f"L must be a {{model: array}} dict (or a LossPanel's own .losses attribute); got "
            f"{type(L).__name__}. Build a LossPanel first with LossPanel.from_losses(...) if you "
            f"have a DataFrame/ndarray, or pass panel.losses/panel.weights directly for this "
            f"raw-array entry point."
        )
    if len(L) < 2:
        raise ValueError(f"need >=2 models to compare a selection decision; got {len(L)}.")
    T = None
    for m, v in L.items():
        try:
            a = np.asarray(v, float)
        except (TypeError, ValueError, OverflowError) as e:   # OverflowError: an int beyond float range
            raise TypeError(f"model '{m}'s loss must be an array-like of numeric values; got "
                             f"{type(v).__name__} that could not be converted ({e}).") from e
        if a.ndim != 1 or a.size == 0:
            raise ValueError(f"each model's loss must be a non-empty 1-D array; '{m}' has shape {a.shape}.")
        if T is None:
            T = a.size
        elif a.size != T:
            raise ValueError(f"all models must share the same number of periods; '{m}' has {a.size}, expected {T}.")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"model '{m}' has non-finite loss values (NaN/inf). Drop or impute those periods before "
                             f"calling -- a single NaN silently poisons the pooled mean and the selected winner.")
        _check_loss_magnitude(a, f"model '{m}'")
    if w is not None:
        # The one shared weight helper, given the raw weights.
        from .panel import _validate_weights
        _validate_weights(w, T)
    return T


def pooled_winner(L: dict, w=None):
    """Model with the lowest weighted-mean loss (the pooled 'best'). L: {model: array(T)}; w: array(T). Lower=better."""
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    T = _validate_losses(L, w)
    w = np.ones(T) if w is None else np.asarray(w, float)
    # Exact weighted means on the scaled weights, plus the tie floor. The long
    # history of this floor (why ties are judged per pair, relative to the two means compared) is in the
    # core's docstring; the arithmetic lives in _pooled_winner_core.
    return _pooled_winner_core({m: np.asarray(L[m], float) for m in L}, w)

def per_period_winner(L: dict, return_ties=False):
    """The robust winner: the model that wins the MOST periods (majority vote over per-period lowest loss).
    In social-choice terms this is the PLURALITY winner over periods-as-voters (the pooled winner is the SCORE/range
    winner). Their disagreement is the classic score-vs-plurality reversal.

    STRICT WINS ONLY. A period counts toward a model's total only if that model's loss is the UNIQUE
    minimum that period; a tied period counts toward nobody. Using `M.argmin(axis=0)` instead would,
    on a tie, silently resolve to the LOWEST SORTED-NAME INDEX -- so a period where two models tie
    would be counted as a WIN for whichever model happened to sort first, fabricating a "plurality
    winner" (and a spurious pooled-vs-plurality reversal) out of pure name order. Confirmed on
    `dominance_panel` (b weakly dominates a -- never worse, strictly better once -- the naive code
    awarded the 2 tied periods to 'a' and called 'a' the plurality winner) and on a byte-identical
    triple (should report a genuine 3-way tie; the naive code picked a unique "winner" by sorted
    name). Both are regression-tested and rename-invariant (tests/test_stage3_kstar_prop22.py).

    TIE-BREAK for the reported POINT winner among several models tied for the most strict wins:
    name-sorted, deterministic, independent of dict insertion order -- but this only selects which
    name is reported as `tied[0]`, never fabricates a win out of a tie. Pass return_ties=True to get
    (winner, all_tied) and report the honest range.

    Accepts a `LossPanel` directly, matching `pooled_winner`/`decision_breakdown`/`winner_stability`.
    This and its two "Core API" siblings below, condorcet_winner/condorcet_status, accept a
    `LossPanel` for consistency with the other functions in the same README "Core API" group."""
    L, _ = _unwrap_panel(L, None)
    L = _as_loss_dict(L)
    _validate_losses(L)
    # return_ties must be a single logical. A non-boolean (string/int/float)
    # otherwise runs via Python truthiness where R refuses "...must be a single TRUE/FALSE; got <x>.".
    # Placed after _validate_losses to match R's order (a bad L surfaces its error first). Accepts a
    # genuine bool/np.bool_ only; a length-1 container [True] is refused where R coerces c(TRUE) -- the
    # documented R-vs-Python length-1 idiom. _r_echo mirrors R's format() for the scalar echo.
    if not isinstance(return_ties, (bool, np.bool_)):
        raise ValueError(f"per_period_winner(): return_ties must be a single TRUE/FALSE; "
                         f"got {_r_echo(return_ties)}.")
    models = sorted(L)
    M = np.vstack([np.asarray(L[m], float) for m in models])      # models x T, name-sorted
    per_period_min = M.min(axis=0)
    is_unique_min = (M == per_period_min[None, :]) & (np.sum(M == per_period_min[None, :], axis=0) == 1)
    wins = is_unique_min.sum(axis=1)                                # STRICT per-period wins only
    top = int(wins.max())
    tied = [models[i] for i in range(len(models)) if wins[i] == top]
    return (tied[0], tied) if return_ties else tied[0]


def condorcet_winner(L: dict) -> str | None:
    """The CONDORCET winner: the model that beats every other model in pairwise per-period majority (lower loss more
    often than not). Completes the three canonical voting rules {score=pooled, plurality=per_period, Condorcet}. Returns
    the model name, or None if no Condorcet winner exists (a majority cycle or a pairwise tie). L: {model: array(T)}.

    Accepts a `LossPanel` directly (see per_period_winner's docstring)."""
    L, _ = _unwrap_panel(L, None)
    L = _as_loss_dict(L)
    _validate_losses(L)
    models = list(L)
    M = {m: np.asarray(L[m], float) for m in models}
    for a in models:
        if all(a == b or int((M[a] < M[b]).sum()) > int((M[b] < M[a]).sum()) for b in models):
            return a
    return None


def condorcet_status(L: dict):
    """Classify the pairwise-majority tournament among the models:
      'winner' -- a Condorcet winner exists (one model strictly beats every other in per-period majority);
      'cycle'  -- NO Condorcet winner AND the strict-beats digraph contains a directed cycle of ANY length
                  (a1>a2>...>ak>a1) -- a genuine intransitive majority cycle;
      'tie'    -- NO Condorcet winner and NO directed cycle (the absence is driven by pairwise majority TIES,
                  not intransitivity).
    'cycle' and 'tie' are BOTH 'no Condorcet winner', but only 'cycle' is the severe intransitive disagreement.
    Cycles are detected at ANY length via a topological-sort (Kahn) test on the strict-beats digraph: a 3-permutation
    search misses longer cycles -- e.g. a genuine 4-cycle with no 3-cycle, which can occur when some pairs are TIED
    (ties make the tournament incomplete, so 'no winner' no longer implies a 3-cycle exists).
    'x beats y' iff x has strictly more per-period wins than y (same strict relation as condorcet_winner).

    Accepts a `LossPanel` directly (see per_period_winner's docstring)."""
    L, _ = _unwrap_panel(L, None)
    L = _as_loss_dict(L)
    _validate_losses(L)
    from collections import deque
    models = list(L)
    M = {m: np.asarray(L[m], float) for m in models}
    def beats(x, y):
        return int((M[x] < M[y]).sum()) > int((M[y] < M[x]).sum())
    for a in models:
        if all(a == b or beats(a, b) for b in models):
            return "winner"
    # No Condorcet winner: it is a genuine CYCLE iff the strict-beats digraph is cyclic (not a DAG). Kahn's
    # algorithm -- if a topological order covers every node the graph is acyclic (=> 'tie', absence via pairwise
    # ties); otherwise a directed cycle of some length remains (=> genuine intransitive 'cycle').
    indeg = {m: 0 for m in models}
    adj = {m: [] for m in models}
    for x in models:
        for y in models:
            if x != y and beats(x, y):
                adj[x].append(y); indeg[y] += 1
    q = deque([m for m in models if indeg[m] == 0]); ordered = 0
    while q:
        u = q.popleft(); ordered += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return "cycle" if ordered < len(models) else "tie"


# A PER-PERIOD pooled margin below this fraction of the loss scale is not a win, it is accumulated
# floating-point noise. Mirrors mcs.py's `_SE_REL_FLOOR`: the two modules solve the same problem.
#
# Per-period, not total: the summed margin grows with T, so a total-margin threshold would call the same
# data degenerate at T=10 and sound at T=40. The floor sits about four orders of magnitude above machine
# epsilon, so it catches margins that are indistinguishable from zero in arithmetic.
#
# WHAT IT DELIBERATELY DOES NOT CATCH: a margin that is real but economically trivial (say 1e-9 of the
# loss scale, consistently, every period). That is a genuine, reproducible win, and k* correctly reports
# it as robust -- you would have to delete every period to overturn it. Whether such a win MATTERS is a
# question about the application, not about the arithmetic, and this instrument does not answer it.
# Loss magnitudes beyond this overflow float64 in the margin/scale arithmetic below: `inf <= inf`
# evaluates True, so a maximally decisive win is misclassified as k*=0, "no strict winner". 1e100 sits
# safely under float64's ~1.8e308 limit with room for the squaring and summing this package does.
# The one cap for the whole package: used through _check_loss_magnitude (every loss path, mcs.py included)
# and imported by panel.py (weights) and resolution.py.
_MAX_ABS_LOSS = 1e100


def _check_loss_magnitude(a, where):
    """Every loss value at most 1e100 in magnitude, one message for every path that takes losses.
    `where` names the source: "model 'a'", "la", "lb" or "the loss matrix". The R twin is
    .check_loss_magnitude()."""
    if np.any(np.abs(np.asarray(a, float)) > _MAX_ABS_LOSS):
        raise ValueError(f"loss values must not exceed {_MAX_ABS_LOSS:.0e} in magnitude ({where}); a value "
                         f"this large is almost certainly a units or scaling error, and it would overflow "
                         f"the sums.")

_MARGIN_REL_FLOOR = 1e-12


# ---------------------------------------------------------------------------------------------------------
# Cores. Each public function validates and coerces once, then calls a core;
# loops call cores. Cores take {model: float array of length T >= 1} and w as a float array, do no type,
# length, finiteness or cap checks, and test max|w| > 0 (through _scale_weights). Every sum is the exact sum
# S and every weight-derived quantity uses u = _scale_weights(w), so results do not depend on w's scale.

def _pooled_winner_core(L, w):
    """The model with the lowest weighted-mean loss; near-ties within the relative floor go to the name
    that sorts first (the tie floor, `(FLOOR * (|a| + |b|)) / 2.0`)."""
    u = _scale_weights(w)
    su = _xsum(u)
    means = {m: _xwmean(L[m], u, su) for m in L}
    best = min(means.values())
    best_m = min(sorted(means), key=lambda m: means[m])
    tied = [m for m in L
            if means[m] - best <= _MARGIN_REL_FLOOR * (abs(means[best_m]) + abs(means[m])) / 2.0]
    return min(tied)


def _kstar_search(cs, P, tau):
    """The smallest j in 1..P with R_j = S(cs[j:]) <= tau, by estimate-then-verify: est_j (rounded suffix sums)
    picks j0, then R_j0 is evaluated exactly, a gallop brackets the answer and a bisection finds it. Every
    probe lies in 1..P and est never enters a result. R_P <= 0 <= tau, so the answer exists."""
    def ok(j):
        return _xsum(cs[j:]) <= tau

    est = np.append(np.cumsum(cs[::-1])[::-1], 0.0)    # the k* hint (exempt from the exact-sum rule)
    hits = np.flatnonzero(est[1:P + 1] <= tau)
    j0 = int(hits[0]) + 1 if hits.size else P
    if ok(j0):                                           # gallop down
        hi, step, lo = j0, 1, None
        while hi > 1:
            cand = max(1, hi - step)
            if ok(cand):
                hi = cand
                step *= 2
            else:
                lo = cand + 1
                break
        if lo is None:
            lo = 1
    else:                                                # gallop up
        lo, step, hi = j0 + 1, 1, P
        while lo < P:
            cand = min(P, lo + step - 1)
            if ok(cand):
                hi = cand
                break
            lo = cand + 1
            step *= 2
    while lo < hi:                                       # bisect: R_hi <= tau, R_(lo-1) > tau
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def _kstar_from(la, lb, u, wscale, mean_abs_la):
    """(k*, removed periods, 0-based) for champion la against lb, with the scaled weights u, wscale = mean(u)
    and mean|la| supplied by the caller."""
    T = la.size
    c = u * (lb - la)
    M = _xsum(c)
    scale = (mean_abs_la + _xmean(np.abs(lb))) / 2
    if M <= 0 or M / T <= (_MARGIN_REL_FLOOR * scale) * wscale:
        return 0, []
    tau = ((_MARGIN_REL_FLOOR * scale) * T) * wscale
    order = np.argsort(-c, kind="stable")                # decreasing; ties to the earliest period
    cs = c[order]
    P = int(np.count_nonzero(cs > 0))
    k = _kstar_search(cs, P, tau)
    return k, [int(i) for i in order[:k]]


def _breakdown_number_core(la, lb, w):
    """k* for a pair: (k*, removed periods, 0-based)."""
    u = _scale_weights(w)
    return _kstar_from(la, lb, u, _xmean(u), _xmean(np.abs(la)))


def _decision_breakdown_core(L, w, a):
    """(k*, binding opponent, removed, tied opponents) for champion a against every other model, opponents in
    sorted-name order (the first attaining the minimum binds). u, mean(u) and mean|la| are computed once."""
    u = _scale_weights(w)
    wscale = _xmean(u)
    la = L[a]
    mean_abs_la = _xmean(np.abs(la))
    best, ties = None, []
    for m in sorted(m for m in L if m != a):
        k, removed = _kstar_from(la, L[m], u, wscale, mean_abs_la)
        if best is None or k < best[0]:
            best = (k, m, removed)
            ties = [m]
        elif k == best[0]:
            ties.append(m)
    if best is None:
        return 0, None, [], []
    return best[0], best[1], best[2], ties


def _pair_scale(la, lb, w, T):
    """The magnitude a PAIRWISE margin has to be judged against -- (mean(|la|)+mean(|lb|))/2 *
    mean(w). Shared with winner_stability() so it applies the identical degeneracy check fragility()
    already applies (see _is_degenerate_pair below): called directly, winner_stability() would
    otherwise have no equivalent guard and still return exactly 1.0 ("rock-solid") on an exact tie --
    the single most misleading output this tool can produce."""
    # Exact means, and mean(u) on the scaled weights.
    s = (_xmean(np.abs(np.asarray(la, float))) + _xmean(np.abs(np.asarray(lb, float)))) / 2
    return s * _xmean(_scale_weights(w))


def _is_degenerate_pair(k, la, lb, w, T):
    """True iff the champion-vs-binding-rival margin is degenerate: k*==0 (no strict pooled
    winner) or the margin is negligible relative to the pair's own loss scale. Shared by
    fragility() and winner_stability() -- see _pair_scale's docstring."""
    # The exact margin on the scaled weights; the grouping FLOOR * (s * wscale).
    c = _scale_weights(w) * (np.asarray(lb, float) - np.asarray(la, float))
    M = _xsum(c)
    return bool(k == 0 or (M / T) <= _MARGIN_REL_FLOOR * _pair_scale(la, lb, w, T))


def breakdown_number(la, lb, w):
    """k* for a PAIR: the minimum number of periods to DELETE to flip 'a beats b' on the pooled metric, where a is the
    current pooled winner of the pair. Margin contributions c_t = w_t * (lb_t - la_t)  (>0 means period t favors a; net
    margin M = sum(c_t) > 0 iff a beats b pooled). Deleting set S gives M_S = M - sum_{t in S} c_t. To make M_S <= 0
    with the fewest deletions, remove the largest positive c_t first (greedy) -- EXACT because the margin is additive in
    fixed weights. Returns (k*, responsible_period_indices). If a does not beat b pooled, returns (0, []).

    ASYMMETRY, NOT A BUG. responsible_period_
    indices names periods propping up A's (the CURRENT winner's) margin -- the largest w_t*(lb_t-la_t)
    contributions -- never periods where B unusually outperforms A. A real disruption that TEMPORARILY
    favors the challenger (e.g. a platform regression that briefly helps a losing variant) is therefore
    nearly invisible here even though something genuinely anomalous happened: verified directly on a
    13-period disruption window, 11/13 disrupted periods were named when the disruption reinforced the
    champion's lead, but only 1/13 when it inverted (favored the challenger instead). This is the
    mathematically correct answer to "which periods would need to disappear to flip the CURRENT
    winner" -- it is not an answer to "which periods look anomalous" in general, and a reader should
    not read PIVOT's silence during an inverting disruption as "nothing happened."

    DEGENERATE-MARGIN FLOOR. An EXACT pooled tie
    (mean_a == mean_b) must give k*=0 -- there is no strict winner to break down. But summing T
    individually-rounded float64 differences does not reliably land on exactly 0.0 even when the true
    means are equal (verified: `exact_tie_panel`'s means agree exactly in Decimal arithmetic, but the
    naive float64 M came out ~1e-16, a positive residual). The greedy loop below would then remove the
    single largest c_t -- often orders of magnitude bigger than the residual -- and report k*=1 on data
    that is an exact tie, i.e. `M > 0` in floating point is picking up rounding noise, not a genuine
    margin. Same relative-floor discipline as `mcs.py`'s `_SE_REL_FLOOR` and this module's own
    `_MARGIN_REL_FLOOR` (used downstream in `fragility()`'s degenerate-margin guard) -- applied HERE,
    at the source, so k* itself is correct rather than merely flagged wrong after the fact.

    TIE-BREAK for equal-value margin contributions. `np.argsort(c)` does not
    guarantee stability for equal values (default kind='quicksort'), and a bare `[::-1]` then
    reverses the WHOLE result -- so two periods with the EXACT same margin contribution could be
    named/removed in an order that is an accidental byproduct of the sort algorithm, undisclosed and
    not necessarily even stable across numpy versions, rather than a deliberate convention. k* (the
    removal COUNT) is unaffected -- deleting either member of a tied pair removes the same amount --
    but WHICH periods land in `removed_period_indices` is not. `np.argsort(-c, kind='stable')` gives
    an identical result whenever no two contributions tie exactly, and for a genuine tie
    deterministically prefers the EARLIER period (ascending original index) -- stated and
    reproducible rather than an artifact of an unstable sort's internal behavior."""
    # breakdown_number is PUBLIC and takes raw arrays, so it does not pass through the dict-based
    # callers' weight checks. A negative weight landing on a model's one catastrophic period would
    # otherwise run silently to completion and report a k* built on an inverted contribution rather
    # than refusing. panel._validate_weights already carries the right rules and messages; this
    # entry point calls it.
    # Validation order: (1) the length check on the raw sizes, (2) the shared
    # weight helper on the RAW weights (so its type guards apply), (3) finiteness, (4) magnitude.
    n_la, n_lb, n_w = np.size(la), np.size(lb), np.size(w)
    if not (n_la == n_lb and n_la == n_w):
        raise ValueError(
            f"breakdown_number(): la, lb, and w must all have the same length (one entry per "
            f"period); got len(la)={n_la}, len(lb)={n_lb}, len(w)={n_w}."
        )
    # Deferred import: panel.py imports from this module, so a module-level import would be circular.
    from .panel import _validate_weights
    w = _validate_weights(w, n_la)

    la, lb = np.asarray(la, float), np.asarray(lb, float)   # w is already a float copy from the helper
    # `breakdown_number` is public and takes raw arrays directly, so a caller reaching it WITHOUT
    # going through `decision_breakdown` (which validates `L` via `_validate_losses`, catching
    # NaN/inf there) would hit no finiteness check at all. Example: `breakdown_number(np.array([1.,
    # np.nan, 1., 1.]), np.array([2.]*4), np.ones(4))` would return a confident `(4, [1, 3, 2, 0])`
    # instead of erroring -- `np.argsort` sorts NaN to the end rather than raising, so the greedy
    # loop runs to completion on a margin that was never real, exactly the "confident but meaningless
    # answer" class `_validate_losses` exists to prevent for every other public entry point in this
    # module.
    if not (np.all(np.isfinite(la)) and np.all(np.isfinite(lb))):
        raise ValueError("breakdown_number requires finite (non-NaN/inf) losses for both models; a "
                          "single NaN silently poisons the margin sum and can report a confident, "
                          "meaningless k*.")
    _check_loss_magnitude(la, "la")
    _check_loss_magnitude(lb, "lb")
    # Exact margin and remainders on the scaled weights, found by
    # the estimate-then-verify search. The weight-scale invariance and the relative floor described above
    # are kept: scaling w to [1, 2) makes the result independent of w's
    # overall magnitude by construction.
    return _breakdown_number_core(la, lb, w)


def decision_breakdown(L: dict, w=None, a=None, return_ties=False):
    """DECISION-LEVEL k*: the fewest periods whose deletion makes the pooled winner `a` lose to ANY opponent
    (not just the pooled runner-up). k* = min over opponents m of the pairwise breakdown_number(a, m); greedy is
    exact per pair, so the min over pairs is exact for the decision. k* is a descriptive diagnostic --
    a deletion count, not a hypothesis test -- and applies no multiple-comparisons correction to the
    minimum taken over the K-1 opponents.

    Returns (k*, binding_opponent, removed_idx), or with return_ties=True
    (k*, binding_opponent, removed_idx, all_binding_opponents).

    NOT THE SAME MODEL AS resolution.py's "binding_rival". `binding_opponent` here is picked by the
    FEWEST-DELETIONS criterion (the opponent whose pairwise breakdown_number against the champion is
    smallest); resolution.py's `_binding_rival` (feeding `minimum_detectable_edge`/
    `significance_boundary`/`mcb_bound`/`resolution_report`'s own `binding_rival` field) is picked by
    a DIFFERENT criterion -- whichever rival's pooled mean is closest to the champion's. These answer
    different questions (which opponent is cheapest to flip to, vs. which rival is statistically
    closest) and can name different models on the same panel -- a measured 18.25% disagreement rate
    across 20,000 random panels. `report()`'s PIVOT section (k*/concentration) reflects THIS opponent;
    its RESOLUTION section reflects resolution.py's rival. The near-identical names are a known source
    of possible confusion, not an error -- read the field name in context, not just "binding X".

    TIE-BREAK. k* is a minimum and is unambiguous, but SEVERAL opponents can attain it, and they disagree about the
    derived quantities -- `removed`, the pivotal period, and above all `concentration`, which is computed against
    whichever opponent is named. This previously resolved by dict insertion order, i.e. silently. It now resolves by
    sorted model name: still arbitrary, but deterministic and stated. Use return_ties=True to recover the full tied
    set and report a range, which is what an honest write-up should do when more than one opponent ties."""
    L, w = _unwrap_panel(L, w)
    # return_ties must be a single True/False (R: TRUE/FALSE). A truthy string like "yes" would
    # otherwise silently enable tie-return. Byte-identical to R's message (only the True/False vs
    # TRUE/FALSE literal differs).
    if not isinstance(return_ties, (bool, np.bool_)):
        raise ValueError(f"decision_breakdown(): return_ties must be a single True/False; got {_r_echo(return_ties)}.")
    # Loss magnitudes past ~1e150 overflow float64 in breakdown_number's margin/scale arithmetic
    # (`inf <= inf` is True, so the most decisive win reads as k*=0). _validate_losses below refuses
    # them, the one shared check.

    L = _as_loss_dict(L)
    T = _validate_losses(L, w)
    w = np.ones(T) if w is None else np.asarray(w, float)
    Lf = {m: np.asarray(L[m], float) for m in L}
    # `a = a or pooled_winner(...)` would silently discard a caller-supplied a=0/a="" (falsy but
    # valid); test identity against None, not truthiness.
    if a is None:
        a = _pooled_winner_core(Lf, w)
    elif isinstance(a, (list, tuple, set, dict, np.ndarray)) or (isinstance(a, float) and np.isnan(a)) or a not in Lf:
        # A champion `a` that is non-scalar, NaN, or not a model name gets R's worded message (R guards
        # length(a)!=1 || is.na(a) || !(a %in% names(L))). The isinstance/NaN checks are FIRST so an
        # unhashable `a` (e.g. a list) raises THIS ValueError, not a raw KeyError/TypeError from
        # `a not in Lf`.
        raise ValueError(f"decision_breakdown(): a='{_r_echo(a)}' is not one of the models in L ({', '.join(Lf)}).")
    k, opp, removed, ties = _decision_breakdown_core(Lf, w, a)
    return (k, opp, removed, ties) if return_ties else (k, opp, removed)


def _block_resample_idx(T, block, rng, circular=True):
    """Block-bootstrap indices over evaluation periods, CIRCULAR by default (Politis & Romano 1992).

    Why circular rather than moving-block. The moving-block scheme draws a start uniformly from 0..T-block, so an
    observation near either END of the sample is reachable by only the few blocks that overlap it, while an
    interior observation belongs to `block` distinct windows. Inclusion probabilities are therefore markedly
    non-uniform: measured at T=38, block=3, the first and last observations are resampled at ~0.34x the rate of an
    interior one -- a 3.2x spread, widening to 5.2x at block=5. The circular scheme wraps blocks past the end, so
    every observation lies in exactly `block` windows and inclusion is uniform up to Monte-Carlo noise. It also
    makes the estimate far less sensitive to the block length, which is a tuning parameter no user should have to
    reason about: on a reference cell, winner_stability varies several times more across block lengths under
    moving-block than under circular, and the moving-block curve steps sharply between block=1 and block=2 as the
    edge effect switches on.

    The cost is joining the end of the sample to its beginning, which is legitimate under the stationarity already
    assumed by the Model Confidence Set apparatus; the canonical MCS implementations use the closely related
    stationary bootstrap, which also wraps. Pass circular=False to recover the previous moving-block behaviour.
    """
    if block <= 1:
        return rng.integers(0, T, size=T)                     # iid case: identical under either scheme
    if not circular:
        out = []
        while len(out) < T:
            start = int(rng.integers(0, max(1, T - block + 1)))
            out.extend(range(start, min(start + block, T)))
        return np.asarray(out[:T])
    starts = rng.integers(0, T, size=int(np.ceil(T / block)))
    return np.concatenate([(s + np.arange(block)) % T for s in starts])[:T]


def winner_stability(L: dict, w=None, n_boot=2000, block=None, seed=0, circular=True):
    """Block-bootstrap the evaluation PERIODS and recompute the pooled winner on each resample -> the distribution of
    'who wins'. Returns (stability, freq): `stability` = fraction of resamples whose pooled winner equals the observed
    pooled winner; `freq` = {model: win share}.

    THIS STATISTIC IS NOT INTERPRETABLE ON ITS OWN. Read it against `exchangeable_benchmark(K, T)`, which returns
    (median, p05, p95) of this same statistic on panels where NO model is better and the winner is arbitrary by
    construction. It does NOT go to 1/K under that null -- at K=6, T=32 the null median is about 0.51 and the 5th
    percentile about 0.31, so a value in the 0.4-0.6 range is what CHANCE produces, not evidence of fragility. A
    result is unusually fragile RELATIVE TO CHANCE only if it falls below the benchmark's 5th percentile.

    It is the bootstrap companion to k* (a one-axis, period-resampling view of the winner's sampling variability),
    calibrated only when paired with `exchangeable_benchmark()`."""
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    T = _validate_losses(L, w)
    w = np.ones(T) if w is None else w
    w = np.asarray(w, float)
    T = len(w)
    # `block = block or default` is Python's classic falsy-default footgun -- an explicit block=0 is
    # truthy-false, so it would be silently DISCARDED and replaced with the computed default, the same
    # class as the `a = a or pooled_winner(...)` footgun in decision_breakdown's `a=` parameter ("test
    # identity against None, not truthiness"). Testing identity against None instead honors an explicit
    # block=0 (falls into the `block <= 1` iid branch below), not silently swapped for a different,
    # unrequested bootstrap scheme.
    if block is None:
        block = max(1, round(T ** (1 / 3)))
    else:
        # R coerces block with as.integer() and refuses a string/length!=1-vector with
        # "winner_stability(): block must be a single integer; got <x>." (echoing the ORIGINAL value),
        # so mirror that instead of letting block="abc"/c(1,2) reach a raw ">= not supported" /
        # index-type error. A whole float/numpy-int coerces and runs (R does too); a non-whole block
        # (fractional scalar / numeric string) refuses with the whole-number message, matching R.
        _bi = _require_whole(block, "block", "winner_stability(): ")
        if not (-_I32_MAX <= _bi <= _I32_MAX):
            # R's as.integer(block) overflows to NA above the 32-bit range and trips the same
            # "block must be a single integer" refusal; without this bound a block>=2^31 would fall
            # through to the block>=T wrapper message instead of R's integer refusal.
            raise ValueError(f"winner_stability(): block must be a single integer; got {_r_echo(block)}.")
        block = _bi
    # At block>=T the circular scheme in
    # `_block_resample_idx` draws exactly one start and wraps a full length-T block, i.e. every
    # resample is a PERMUTATION (a rotation) of the same T periods, never a genuine subsample.
    # `pooled_winner`'s weighted mean is invariant to period order, so the winner is IDENTICAL on
    # every resample and this function silently returns exactly 1.0 regardless of the data --
    # verified directly at block==T and at block>T. `mcs()` elsewhere in this package already
    # refuses the analogous degenerate block/T configuration; this function did not, and 1.0
    # ("rock-solid") is the most misleading possible output it could produce here.
    if block >= T:
        raise ValueError(f"block={block} >= T={T} periods -- a circular block bootstrap with a "
                          f"block at least as long as the sample only ever produces a rotation of "
                          f"the same {T} periods, so the pooled winner cannot change across "
                          f"resamples and stability would be trivially 1.0 regardless of the data. "
                          f"Pass a smaller block (default is round(T**(1/3))).")
    # n_boot<=0 must be checked -- n_boot=0 would crash with a bare ZeroDivisionError, and n_boot<0
    # would make `range(n_boot)` empty (the win-tally stays all-zero) so `counts[m]/n_boot` silently
    # computes 0/negative=-0.0 for every model, a plausible-looking float, not an obvious error.
    # Mirror R's `n_boot <- as.integer(n_boot); if (length!=1 || is.na || n_boot <= 0) stop("...single
    # positive integer...")`. _r_whole coerces a whole float / numpy int like as.integer (so n_boot=2.0
    # RUNS as R does, not a raw range(2.0) crash) and the > 2^31-1 bound mirrors as.integer->NA (an
    # absurd n_boot that would otherwise run billions of resamples and hang). A non-whole n_boot
    # (fractional scalar / numeric string) refuses with the whole-number message, matching R; the
    # surviving <=0 / >2^31-1 range check keeps R's "single positive integer" wording for an
    # out-of-range WHOLE n_boot.
    nb = _require_whole(n_boot, "n_boot")
    if nb <= 0 or nb > _I32_MAX:
        raise ValueError(f"n_boot must be a single positive integer; got {_r_echo(n_boot)}.")
    n_boot = nb
    # circular must be a single True/False (R: TRUE/FALSE). Placed HERE -- after n_boot, before seed --
    # to match R's validation ORDER (fragility.R), so when several args are simultaneously invalid
    # Python and R raise the SAME first error. True/False vs TRUE/FALSE is the allowed language-native
    # literal.
    if not isinstance(circular, (bool, np.bool_)):
        raise ValueError(f"winner_stability(): circular must be a single True/False; got {_r_echo(circular)}.")
    # R refuses a string/length!=1-vector/overflow seed with "winner_stability(): seed must be a
    # single non-negative integer; got <x>." (via as.integer + is.na/length), so mirror it --
    # seed="abc"/c(1,2) give R's worded message, not numpy's raw "SeedSequence expects int ..."
    # Validated UP FRONT (with n_boot), before the degenerate-pair early return below, so a bad seed
    # is refused even on a byte-identical panel, exactly as R validates its args before computing. A
    # whole float/numpy-int coerces and runs; a non-whole seed refuses with the whole-number message.
    _si = _require_whole(seed, "seed", "winner_stability(): ")
    if _si < 0 or _si > _I32_MAX:
        raise ValueError(f"winner_stability(): seed must be a single non-negative integer; got {_r_echo(seed)}.")
    seed = _si
    # fragility()'s own inline commentary calls winner_stability()==1.0 on an exact tie "the single
    # most misleading output this tool can produce" and guards against it there via a degenerate-margin
    # check computed BEFORE calling this function. Called directly (its own public,
    # independently-exported entry point, not merely an internal helper of fragility()), this function
    # would otherwise have no equivalent guard and still return exactly 1.0 ("100% rock solid") for
    # models that are byte-identical every period. It applies the identical check fragility() applies
    # (shared via the module-level _pair_scale/_is_degenerate_pair helpers, so the two can never
    # diverge on what counts as degenerate) so BOTH entry points give the same, honest answer.
    Lf = {m: np.asarray(L[m], float) for m in L}
    w = np.asarray(w, float)
    obs = _pooled_winner_core(Lf, w)              # pre-loop calls use cores too
    k, b, _removed, _ties = _decision_breakdown_core(Lf, w, obs)
    la = Lf[obs]
    lb = Lf[b] if b is not None else la
    if _is_degenerate_pair(k, la, lb, w, T):
        # Warn that freq is a hardcoded placeholder, not a computed bootstrap result (no bootstrap
        # runs on a degenerate pair). Byte-identical to R's fragility.R.
        warnings.warn(
            f"winner_stability(): the champion-vs-binding-rival pair is degenerate (k*={k}, margin below "
            f"the degeneracy floor) -- stability=NaN and freq is a hardcoded UNIFORM placeholder, NOT a "
            f"computed bootstrap win frequency (no bootstrap was run). Treat freq as uninformative here, "
            f"not as evidence any model is as likely to win as another.",
            UserWarning, stacklevel=2,
        )
        return float("nan"), {m: 1.0 / len(L) for m in L}
    rng = np.random.default_rng(seed)
    counts = {m: 0 for m in L}
    for _ in range(n_boot):
        idx = _block_resample_idx(T, block, rng, circular=circular)
        Lb = {m: Lf[m][idx] for m in L}
        counts[_pooled_winner_core(Lb, w[idx])] += 1   # loops call cores
    freq = {m: counts[m] / n_boot for m in L}
    return freq[obs], freq


def _r_whole(x):
    """The integer value of `x` when it is a scalar whole number, else None. Mirrors the part of R's
    `suppressWarnings(as.integer(x))` that exchangeable_benchmark's range guards rely on, for every
    numeric scalar type Python can receive -- Python int/float AND numpy integer/float scalars (via
    the `numbers` ABCs, which numpy registers; an np.int64 count from e.g. `T = counts.sum()` must hit
    the same guards as a Python int, or it would silently bypass them). A bool coerces like R's
    as.integer(TRUE)==1. Returns None for a NON-whole scalar (a fractional float, a string, a vector,
    NaN/Inf): the whole-number contract -- callers wrap this via
    _require_whole() to refuse such a value with R's byte-identical "must be a whole number" message.
    The 32-bit range (R's as.integer -> NA above 2**31-1) is NOT checked here -- the guards check it
    explicitly so they can word the refusal the way R does."""
    if isinstance(x, np.ndarray):
        # R treats a length-1 vector as a scalar (as.integer(c(5))==5L); a 0-d array is already scalar.
        # Extract the single element so such inputs hit the guards instead of falling through to a
        # hang (0-d K/T) or a raw error; multi-element arrays stay non-scalar (-> None below).
        if x.ndim == 0 or x.size == 1:
            x = x.item()
        else:
            return None
    if isinstance(x, (bool, np.bool_)):
        return int(x)
    if isinstance(x, numbers.Integral):
        return int(x)
    if isinstance(x, numbers.Real):
        xf = float(x)
        return int(xf) if xf.is_integer() else None
    return None


# R's as.integer() turns any whole value outside the signed-32-bit range into NA; every count-param
# guard treats a coerced int above this as the same "not a usable integer" refusal R gives.
_I32_MAX = 2_147_483_647


def _r_echo(x):
    """The value a refusal message prints after 'got ', formatted the way R's
    `paste(format(x), collapse=", ")` prints it, for the inputs these guards actually receive:
    a string as itself; a whole number WITHOUT a trailing ".0" (R's format drops it); a length>1
    vector with each element right-justified to the common element width and joined by ", " (R
    pads a vector to a common width). This is what makes Python's worded refusals byte-identical
    to R's for the string/vector arguments that trip them (e.g. seed=c(1,2) -> "1, 2", K="abc" ->
    "abc"). A fractional scalar DOES reach this (the whole-number refusal echoes it): a plain
    fractional like 2.5 prints as "2.5" in both languages, but R's 7-significant-digit rounding of an
    EXOTIC fractional (e.g. 2.3333333333 -> R "2.333333") is not emulated here -- that narrow echo
    class is a documented residual difference, not the refusal itself, which is byte-identical."""
    def _one(v):
        if isinstance(v, str):
            return v
        if isinstance(v, (bool, np.bool_)):
            return "TRUE" if bool(v) else "FALSE"
        if v is None:
            return "NULL"
        try:
            f = float(v)
        except (TypeError, ValueError, OverflowError):
            # OverflowError: a Python int too large for float (e.g. 10**400) -- a legal value that
            # reaches here via a count-arg overflow echo (mcs(B=10**400) -> "...got <echo>"). str(v)
            # renders the full digit string without crashing, matching the sibling guard elsewhere.
            return str(v)
        if math.isnan(f):
            return "NaN"
        if math.isinf(f):
            return "Inf" if f > 0 else "-Inf"
        if f.is_integer():
            return str(int(f))
        return repr(f)
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        parts = [_one(v) for v in x]
        width = max((len(p) for p in parts), default=0)
        return ", ".join(p.rjust(width) for p in parts)
    return _one(x)


def _require_whole(x, param, prefix=""):
    """Whole-number contract: the int value of x if it is a bare whole number (int / whole
    float / numpy integer / length-1 vector wrapping one), else raise R's byte-identical refusal
    '<prefix><param> must be a whole number; got <echo>.'. The surviving range/sign check stays
    with the caller so an out-of-range WHOLE number keeps R's existing 'single positive integer'
    wording. Mirrors R's `!is.numeric(x) || length(x)!=1 || !is.finite(x) || x != round(x)` --
    INCLUDING that a logical is NOT numeric in R (`is.numeric(TRUE)` is FALSE), so a Python/numpy
    bool is REFUSED here too (it would otherwise coerce to 0/1 via _r_whole and silently run, where
    R refuses with 'got TRUE'). A boolean count/seed is a user error, not a whole number."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{prefix}{param} must be a whole number; got {_r_echo(x)}.")
    w = _r_whole(x)
    if w is None:
        raise ValueError(f"{prefix}{param} must be a whole number; got {_r_echo(x)}.")
    return w


def exchangeable_benchmark(K, T, n_rep=200, n_boot=500, block=None, seed=0, circular=True):
    """The distribution of `winner_stability` when the winner is ARBITRARY BY CONSTRUCTION.

    K models drawn from one identical distribution, so no model is better and any winner is an artifact
    of the draw. Returns (median, p05, p95) of the statistic over `n_rep` such panels.

    This exists because `winner_stability` was being read against 1/K -- "0.50 is a coin flip" -- which is
    wrong for K > 2: the statistic does not go to 1/K under the null, it goes to roughly 0.52 at K=6,
    T=30. A threshold or a median is only interpretable against this benchmark, and the benchmark is
    cheap enough to compute that asserting one instead is indefensible.

    ASSUMPTION (i.i.d. null): the simulated null panels are drawn independently across periods. Under
    positive autocorrelation -- the normal case for forecast-loss series -- the true null
    winner_stability distribution shifts UPWARD (e.g. at AR(1)=0.8 the null p05 is ~0.51 vs the i.i.d.
    ~0.42), so comparing an observed stability against this i.i.d. benchmark's p05 will UNDER-detect
    fragility on a persistent panel (it calls a genuinely-fragile winner "not fragile"). Treat a
    "not fragile relative to this benchmark" verdict with caution when your loss differentials are
    autocorrelated; check their ACF, or build a null matching your panel's own serial dependence.
    """
    # R's exchangeable_benchmark()
    # R coerces K/T/n_rep/seed with as.integer() and refuses an absurd n_rep or seed up
    # front; Python had NO guards. So (a) invalid whole-number inputs reached raw/downstream errors
    # ("need >=2 models", "negative dimensions", "index -1 out of bounds") instead of R's worded
    # refusal, and (b) a huge K/T/n_rep -- which R rejects in milliseconds -- sent Python into a
    # multi-hour loop or a 16GB allocation. These guards mirror R's refusals and messages EXACTLY for
    # whole-number inputs, for which R's own outcome is the parity target.
    #
    # R's as.integer(x) turns any whole value OUTSIDE the 32-bit range (|x| > 2**31-1) into NA, which
    # then trips the same "must be a single ... integer" refusal -- BEFORE the ceiling/overflow checks.
    # So each guard rejects `< lower bound OR > 2_147_483_647`, echoing the value via _r_echo. NOTE:
    # R echoes `format(the_original_double)`, which switches to scientific for ROUND
    # magnitudes (2147483648 -> "2147483648" but 3e9 -> "3e+09", 5e9 -> "5e+09", -1e6 -> "-1e+06"),
    # whereas _r_echo prints full digits. So the echo matches R for non-round values (e.g. 2147483648)
    # but is a documented scientific-notation residual difference for round ones.
    # The refusal itself is byte-identical in both languages; only the echoed number can differ. This
    # closes the K/T hang (K/T >= 2**31 would otherwise allocate/loop) and makes n_rep/seed >= 2**31
    # give R's validation message rather than the ceiling/overflow message.
    #
    # Non-whole inputs (strings, fractional counts, vectors) REFUSE via _require_whole with the
    # whole-number message (R refuses the same non-whole input), so a fractional/string/vector
    # K/T/n_rep/seed no longer falls through to a raw error.
    #
    # On the ceiling: R's outer seeds are seed+r (r=1..n_rep) and inner seeds seed+1000003+r, so R is
    # collision-free for n_rep<=1000003 and refuses at n_rep>=1000004. Python's realized outer seeds
    # (default_rng(seed+1+r), r=0..n_rep-1) are the SAME set {seed+1..seed+n_rep}; its inner seeds
    # (seed+1000003+r, r=0..n_rep-1) run one lower, so Python is collision-free for n_rep<=1000002 and
    # has a single-value touch at exactly n_rep=1000003. We match R's user-visible refusal boundary
    # (>=1000004) rather than shift the inner offset, because changing the offset would alter every
    # recorded exchangeable_benchmark output (breaking Python result reproducibility) to remove one
    # colliding seed pair at an absurd input one below the ceiling. The residual is documented, not hidden.
    _I32_MAX = 2_147_483_647
    # A non-whole K/T/n_rep/seed (string / length!=1-vector / NaN / fractional scalar) refuses via
    # _require_whole with the whole-number message (R refuses the same non-whole input).
    # _require_whole's echo uses _r_echo so "got abc"/"got 1, 2" read exactly as R
    # prints them; the surviving range checks below keep R's "single integer >= 2" / "single positive
    # integer" / "single non-negative integer" wording for an out-of-range WHOLE value.
    Ki = _require_whole(K, "K", "exchangeable_benchmark(): ")
    if Ki < 2 or Ki > _I32_MAX:
        raise ValueError(f"exchangeable_benchmark(): K must be a single integer >= 2 "
                         f"(need at least 2 models); got {Ki}.")
    Ti = _require_whole(T, "T", "exchangeable_benchmark(): ")
    if Ti < 1 or Ti > _I32_MAX:
        raise ValueError(f"exchangeable_benchmark(): T must be a single positive integer; got {Ti}.")
    Ri = _require_whole(n_rep, "n_rep", "exchangeable_benchmark(): ")
    if Ri <= 0 or Ri > _I32_MAX:
        raise ValueError(f"exchangeable_benchmark(): n_rep must be a single positive integer; got {Ri}.")
    Si = _require_whole(seed, "seed", "exchangeable_benchmark(): ")
    if Si < 0 or Si > _I32_MAX:
        raise ValueError(f"exchangeable_benchmark(): seed must be a single non-negative integer; got {Si}.")
    if Ri >= 1_000_004:
        raise ValueError(
            f"exchangeable_benchmark(): n_rep={Ri} is too large -- this function's internal seed "
            f"arithmetic (seed + r for the outer draw, seed + 1000003 + r for the inner bootstrap) "
            f"is only collision-free while n_rep stays at or below 1000003; at or above 1000004, two "
            f"supposedly-independent replicates would silently share an effective seed. Use n_rep <= 1000003.")
    if Si > 2_147_483_647 - 1_000_003 - Ri:
        raise ValueError(
            f"exchangeable_benchmark(): seed={Si} is too large together with n_rep={Ri} -- this "
            f"function's internal seed arithmetic (seed + 1000003 + r for the inner bootstrap draw, "
            f"r up to n_rep) would overflow R's 32-bit integer range (max 2147483647), silently "
            f"becoming NA and then crashing set.seed() with a raw, unworded error. Use seed <= "
            f"{2_147_483_647 - 1_000_003 - Ri} for this n_rep, or a smaller n_rep.")
    # Rebind to the coerced ints so a VALID whole float or numpy-int argument runs exactly as R does
    # after as.integer() (R coerces K=2.0 / np.int64(2) and runs; without this the raw value would
    # raw-crash `range(2.0)` / `np.ones(np.float32(..))`). A non-whole arg can no longer reach here:
    # _require_whole refuses it above with the whole-number message.
    K = Ki
    T = Ti
    n_rep = Ri
    seed = Si
    # Refuse an absurd K*T up front with a worded message --
    # not run into a multi-GB per-replicate allocation / hang. Each replicate builds K arrays of T
    # doubles ({m_i: g.normal(.,.,T) for i in range(K)}), ~8 bytes x K x T; 1e8 cells ~ 0.8 GB per rep.
    # This is the one guard beyond the literal B/n_boot/reps/n_rep size list; it closes the K/T>=2^31
    # hang (K or T just below int32 passes the as.integer guard, then allocates). Real use is tiny
    # (K<=~50, T<=low thousands -> K*T ~ 1e5). R refuses identically.
    # K and T are always valid coerced ints here (a non-whole K/T was refused above by _require_whole
    # with the whole-number message), so K*T is a plain integer product.
    if K * T > 100_000_000:
        raise ValueError(
            f"exchangeable_benchmark(): K={K} models x T={T} periods = {float(K) * float(T):,.0f} exceeds the "
            f"K*T cost ceiling of 100,000,000 (each replicate allocates ~8 bytes per K x T cell, many GB "
            f"here). Reduce K or T so their product is at most 100,000,000.")
    w = np.ones(T)
    out = []
    for r in range(n_rep):
        g = np.random.default_rng(seed + 1 + r)
        L = {f"m{i}": g.normal(1.0, 0.30, T) for i in range(K)}
        # Each replicate's bootstrap gets its own independent seed, offset well clear of the
        # data-generation stream above so the two never collide. Passing the SAME `seed` to
        # winner_stability for every replicate would make the inner bootstrap's resample draws
        # byte-identical across all n_rep replicates -- an unintentional common-random-numbers scheme
        # that only the DATA varied across, which slightly narrows the reported null spread.
        boot_seed = seed + 1_000_003 + r
        out.append(winner_stability(L, w, n_boot=n_boot, block=block, seed=boot_seed, circular=circular)[0])
    out = np.sort(np.asarray(out, float))
    return float(np.median(out)), float(np.percentile(out, 5)), float(np.percentile(out, 95))


def _eff_count(s):
    """(S(v) * S(v)) / S(v * v) with v = s / max(s) for s >= 0 with a positive entry."""
    v = s / float(np.max(s))
    sv = _xsum(v)
    return (sv * sv) / _xsum(v * v)


def surprise_concentration(L: dict, labels=None):
    """How concentrated is the IRREDUCIBLE forecast difficulty across periods? This is the DATA-side driver of ranking
    fragility, and it distinguishes the two fragility flavors (shock-concentration vs near-tie noise).

    NOTE -- do not confuse this function's `sci` with `fragility()`'s `concentration` field. `sci` is a property of
    the DATA (how lopsided task difficulty is across periods, independent of any winner); `concentration` in
    `fragility()` is a property of the DECISION (the champion's margin concentrated in one period). A series can
    score high on one and low on the other.

    Per period t: difficulty d_t = min_m loss_{m,t}  (the best ANY model achieved -> the surprise no model escaped;
    strips model-specific incompetence, isolates TASK difficulty). Normal difficulty b = median_t d_t (a robust,
    shock-label-free baseline). Excess surprise s_t = max(0, d_t - b). Returns:
      sci                 = max(s)/sum(s) in [0,1]   -- share of all excess surprise in the SINGLE hardest period
      eff_surprising_periods = (sum s)^2 / sum(s^2)  -- effective number of surprising periods (participation ratio)
      hardest             = label of argmax d_t      -- WHICH period is the surprise
      d_max_over_median   = max(d)/b                 -- how many times normal the hardest period was; NaN if b and
                                                         max(d) have opposite signs (the ratio is then undefined --
                                                         reachable with negative losses, e.g. log/skill scores)
    Reading: high sci + fragile ranking = SHOCK-driven inversion; low sci + fragile = NEAR-TIE leaderboard noise.

    Accepts a `LossPanel` directly, like per_period_winner/condorcet_winner/condorcet_status above."""
    # Honor a passed LossPanel's own labels when no explicit `labels=` was given, so `hardest` is
    # reported by label (e.g. 2005) not position -- as R does.
    if labels is None and hasattr(L, "losses") and hasattr(L, "labels"):
        labels = list(L.labels)
    L, _ = _unwrap_panel(L, None)
    L = _as_loss_dict(L)
    _validate_losses(L)
    models = list(L)
    Mmat = np.vstack([np.asarray(L[m], float) for m in models])   # models x T
    d = Mmat.min(axis=0)                                           # irreducible per-period difficulty
    # The median, exact sums, and the effective count
    # (S(v) * S(v)) / S(v * v) with v = s / max(s), which cannot underflow to 0/0.
    b = _xmedian(d)
    s = np.maximum(0.0, d - b)
    tot = _xsum(s)
    # R refuses a `labels=` whose length != T rather than silently return a
    # `hardest` label that maps to no real period. Mirror R's worded refusal exactly.
    if labels is not None:
        lab = list(labels)
        if len(lab) != len(d):
            raise ValueError(f"labels has length {len(lab)}, expected {len(d)} (one per period).")
    else:
        lab = list(range(len(d)))
    d_max = float(np.max(d))
    return {
        "sci": float(s.max() / tot) if tot > 0 else 0.0,
        "eff_surprising_periods": _eff_count(s) if tot > 0 else float(len(d)),
        "hardest": lab[int(np.argmax(d))],
        # b == 0 must not be blanket-mapped to inf, which would conflate two different panels. If the
        # hardest period is ALSO zero, every period is exactly at baseline and nothing is surprising --
        # the honest ratio is 1.0, not "infinitely more than normal". inf is correct only when the
        # numerator is genuinely positive over a zero baseline.
        # NEGATIVE BASELINES. A SIGN test (`b > 0`) rather than a ZERO test would send ANY panel with a
        # negative median difficulty into the else-branch and return inf even though max(d)/b is
        # perfectly finite. Negative losses are routine and pass _validate_losses (which checks
        # finiteness only): log scores, skill scores, negative log-likelihood. Example: b=-5.175,
        # max(d)=-3.958, true ratio 0.765 (not inf).
        # MIXED-SIGN BASELINES. The b!=0 handling is only correct when max(d) and b share a sign (both
        # negative -- e.g. the 0.765 example above -- or both positive). Because max(d) >= b always
        # holds (max of an array is never
        # below its own median), a NEGATIVE b with a NON-NEGATIVE max(d) is reachable and produces
        # max(d)/b <= 0 -- a negative or zero "times normal" multiplier, which is not a coherent
        # reading of "how many times normal the hardest period was" (reproduced directly:
        # L={'a':[-10,-9,-8,5],'b':[-9,-8,-7,6]} -> d=[-10,-9,-8,5], b=-8.5, max(d)=5.0, ratio
        # -0.588). The ratio is well-defined only when b and max(d) share a sign (or b==0, handled above);
        # a sign mismatch is reported as NaN rather than a number that reads as "less than normal"
        # when it is, in fact, an undefined comparison.
        "d_max_over_median": (
            1.0 if b == 0.0 and d_max == 0.0 else
            np.inf if b == 0.0 else
            np.nan if (b < 0.0) != (d_max < 0.0) else
            float(d_max / b)
        ),
    }


def fragility(L: dict, w=None, shock_periods=None, labels=None, n_boot=2000, seed=0, *,
              stability_block=None, benchmark=None):
    """Full ranking-fragility diagnostic for a selection decision.

    Parameters
    ----------
    L : dict {model_name: array(T)}   per-period loss for each model (lower is better).
    w : array(T) or None              per-period weights (e.g. observation counts). Defaults to equal weights.
    shock_periods : iterable or None  labels of known shock periods; if given, `shock_coincidence` reports whether the
                                      k* responsible periods are all known shocks.
    labels : iterable(T) or None      period labels (e.g. years); used to report the responsible periods by name.
    n_boot, seed :                    block-bootstrap settings for winner_stability.

    Returns a dict with: pooled_winner, per_period_winner, condorcet_winner, runner_up, k_star, k_over_T,
    concentration (share of the margin from the single most influential period), reversal (score != plurality),
    reversal_condorcet, condorcet_status ('winner'|'cycle'|'tie'), condorcet_cycle, condorcet_undefined,
    responsible (the k* periods), shock_coincidence, winner_stability, winner_freq, fragile (bool).

    Notes
    -----
    - k_star == 0 means the pooled winner does NOT strictly beat some opponent (a tie / no strict winner). It is NOT
      "maximally fragile" -- it signals no strict winner exists; read the Model Confidence Set for identification.
    - TWO DIFFERENT FIELDS, not to be conflated. `screen` is the uncalibrated convenience
      flag: True if the margin is degenerate, OR winner_stability < 0.60, OR k_star/T < 0.25. That 0.60 cut is NOT
      calibrated -- under `exchangeable_benchmark()` (no true skill difference at all) the null median is about
      0.50 at K=6/T=32, so it flags much of a pure-null panel. `fragile` is the CALIBRATED verdict and is
      `None` -- unknown -- unless you pass `benchmark=`, because fragility relative to chance cannot be decided
      without the null at your own (K, T). Note that an exact tie is a degenerate margin and returns
      fragile=True, and without a benchmark the answer is None rather than False. Read `fragile`
      together with the MCS: it does not by itself capture non-identification.
    - concentration is np.nan when there is no strict winner (k_star == 0); a value > 1 means one period's margin
      exceeds the champion's whole net margin.
    - `stability_block` sets the winner_stability bootstrap block length (default T**(1/3)); set it to reflect the
      serial dependence of your losses (e.g. ~12 for monthly data)."""
    # Honor a passed LossPanel's own labels when no explicit `labels=` was given, so `responsible`
    # reports period labels (e.g. 2003) not positions -- R does
    # `if (is.null(labels)) labels <- up$labels`. Captured before _unwrap_panel strips the panel.
    if labels is None and hasattr(L, "losses") and hasattr(L, "labels"):
        labels = list(L.labels)
    L, w = _unwrap_panel(L, w)
    L = _as_loss_dict(L)
    _validate_losses(L, w)
    if w is None:
        w = np.ones(len(next(iter(L.values()))))
    w = np.asarray(w, float)
    T = len(w)
    a = pooled_winner(L, w)
    # sorted(): on an exact pooled-loss tie, `min` otherwise returns whichever model the caller happened to
    # insert into the dict first, so the same data in a different key order gives a different runner-up.
    # Same determinism rule as pooled_winner() and decision_breakdown().
    #
    # The sorted-name tie-break above only guards an EXACT float tie. Comparing raw means with no
    # relative floor for NEAR-ties is the same degenerate-tie-floor gap already handled in
    # pooled_winner() itself, just a few lines above. Reproduced directly: with two non-champion models
    # tied at the same pooled mean to within float64 noise, pooled_runner_up flipped under a uniform
    # weight rescaling (w -> w*1e-6, a documented no-op for np.average's ratio) while pooled_winner()
    # called on the identical remaining-models dict did not. Routed through pooled_winner() so this
    # field always agrees with what the rest of the package would call second place.
    #
    # SINGLE-OPPONENT GUARD (caught by the existing test suite before trusting this fix): a 2-model
    # panel leaves exactly one non-champion model, and pooled_winner() itself refuses fewer than 2
    # models (`_validate_losses`'s own >=2-model guard) -- there is no tie to floor when only one
    # candidate remains, so that trivial case is returned directly rather than routed through
    # pooled_winner().
    _rest = {m: L[m] for m in L if m != a}
    pooled_runner_up = next(iter(_rest)) if len(_rest) == 1 else pooled_winner(_rest, w)
    k, b, removed, binding_ties = decision_breakdown(L, w, a, return_ties=True)
    la = np.asarray(L[a], float)
    lb = np.asarray(L[b], float) if b is not None else la          # guard: single-model dict (no opponents)
    # `b is None` is currently unreachable here too, for the same reason as decision_breakdown's own
    # `best is None` branch above -- `_validate_losses` already enforces len(L) >= 2. Left in place,
    # not removed.
    # Exact margins on the scaled weights u (the concentration ratios do not depend on w's scale).
    u = _scale_weights(w)
    c = u * (lb - la)
    M = _xsum(c)
    # A degenerate-margin floor is required here: with `if M > 0` alone, if M is a tiny POSITIVE
    # number at or below floating-point noise, dividing by it produces an enormous, meaningless
    # concentration ratio.
    #
    # A PER-PAIR scale is used, not a WHOLE-PANEL `_loss_scale(L)`. `breakdown_number()` itself
    # (which actually computes k*, the thing `degenerate`/`concentration` are supposed to describe)
    # uses a PER-PAIR scale (see its own inline comment for why: a whole-panel scale lets one
    # large-magnitude, never-winning model contaminate the floor for an unrelated, genuinely near-tied
    # pair). The inconsistency is real, not just a style mismatch: a 3-model panel with a genuine k*=1
    # breakdown between two near-tied models, plus an unrelated third model at a much larger
    # magnitude, would report degenerate_margin=True / concentration=NaN even though
    # breakdown_number() on that exact pair alone correctly finds a real, non-degenerate k*=1 --
    # contradicting this function's own docstring ("concentration is NaN when k_star==0"). So the SAME
    # per-pair scale formula as breakdown_number (mean(|la|)+mean(|lb|))/2 * mean(w)) is used for both
    # `concentration`/`conc_by_opp` here AND `degenerate` below -- all three agree with the actual k*
    # computation on what counts as degenerate.
    #
    # This calls the module-level _pair_scale(la, lb, w, T) above rather than reimplementing it as a
    # local closure, so the two can never diverge on what counts as degenerate.
    _pscale_ab = _pair_scale(la, lb, w, T)
    concentration = (float(np.max(c) / M)
                     if M > 0 and (M / T) > _MARGIN_REL_FLOOR * _pscale_ab else np.nan)
    # `concentration` is computed against the NAMED binding opponent. When several opponents tie at k*, each
    # implies a different value, so report the range too and let the caller decide whether a point estimate is
    # honest. Silently reporting one of several is how a large concentration gets quoted when a co-equal
    # opponent would have given a small one.
    conc_by_opp = {}
    for _m in binding_ties:
        _lm = np.asarray(L[_m], float)
        _cm = u * (_lm - la)
        _Mm = _xsum(_cm)
        _pscale_am = _pair_scale(la, _lm, w, T)
        conc_by_opp[_m] = (float(np.max(_cm) / _Mm)
                           if _Mm > 0 and (_Mm / T) > _MARGIN_REL_FLOOR * _pscale_am else np.nan)
    _fin = [v for v in conc_by_opp.values() if np.isfinite(v)]
    concentration_range = (min(_fin), max(_fin)) if _fin else (np.nan, np.nan)
    pp, plurality_ties = per_period_winner(L, return_ties=True)
    cw = condorcet_winner(L)
    cstat = condorcet_status(L)                # 'winner' | 'cycle' | 'tie' (cw is not None <=> 'winner')
    # R refuses a `labels=` whose length != T up front rather than let it index
    # out of range (too short -> raw IndexError) or SILENTLY return a label that maps to no real
    # period (too long -> wrong output). Mirror R's worded refusal exactly.
    if labels is not None:
        lab = list(labels)
        if len(lab) != T:
            raise ValueError(f"labels has length {len(lab)}, expected {T} (one per period).")
    else:
        lab = list(range(T))
    resp = [lab[i] for i in removed]
    coincide = None
    if shock_periods is not None:
        sset = set(shock_periods)
        coincide = (len(resp) > 0) and all(r in sset for r in resp)
    # DEGENERATE MARGIN GUARD. k*==0 means there is no STRICT pooled winner -- the margin against the binding
    # opponent is <= 0, i.e. an exact or effective tie. In that case `winner_stability` is meaningless as
    # evidence: every bootstrap resample tie-breaks to the same (name-sorted) model, so it returns 1.0 --
    # "rock-solid" -- for two byte-identical models, with fragile=False. That is the single most misleading
    # output this tool can produce, and it is the opposite of the truth: an exact tie is MAXIMALLY
    # non-identified. Report the degeneracy explicitly rather than letting the null speak for it.
    # The guard was `k == 0`, reachable only on a BIT-EXACT pooled tie, so any epsilon escaped it into the
    # maximum robustness score: two models separated by one part in 1e13 reported k*/T = 1.00,
    # winner_stability = 1.00, degenerate = False and fragile = False -- maximally robust on every axis at
    # once, which is worse than the bug this guard was written to fix. A margin is degenerate when it is
    # negligible RELATIVE TO THE LOSS SCALE, never when it is exactly zero. mcs.py already reached this
    # conclusion and fixed it there (`_SE_REL_FLOOR * scale`); the same defect sat here untouched.
    #
    # COMPUTED BEFORE the bootstrap call, not after: both of `degenerate`'s
    # ingredients (k, M) were already available here, but the full winner_stability() bootstrap (n_boot=2000 by
    # default) used to run FIRST regardless, then get its result discarded to NaN the moment `degenerate` turned
    # out True -- wasted work on exactly the near/exact-tie panels this whole project has repeatedly found to be
    # common in real decimal-quantized data. `stability`/`freq` are set directly below without paying for the
    # bootstrap when it can't change the answer.
    #
    # Reuses `_pscale_ab` (computed above for `concentration`, same la/lb pair), a PER-PAIR scale
    # consistent with breakdown_number()'s own convention (the function that actually computes `k`),
    # not the WHOLE-PANEL `_loss_scale(L)` -- so `degenerate` and `concentration` never disagree about
    # whether the SAME margin is degenerate.
    degenerate = bool(k == 0 or (M / T) <= _MARGIN_REL_FLOOR * _pscale_ab)
    if degenerate:
        stability = float("nan")          # not 1.0 -- there is nothing for the bootstrap to be stable about
        freq = {m: 1.0 / len(L) for m in L}   # no meaningful win-share distribution on a degenerate margin
    else:
        stability, freq = winner_stability(L, w, n_boot=n_boot, block=stability_block, seed=seed)
    # k* must have an independent path to the summary flag: if k* entered ONLY in conjunction with a
    # reversal, a cell with k*=1 -- one period outweighing the entire net margin -- would report
    # fragile=False. Every axis that can independently establish fragility must raise it.
    # TWO DIFFERENT OBJECTS. `screen` is the cheap heuristic (a round-number stability cut plus a k*/T
    # cut); `fragile` is fragility RELATIVE TO CHANCE, which requires this panel's own exchangeable
    # null. `exchangeable_benchmark()` -- the correct standard, defined in this same module -- is the
    # calibrated path; a bare round-number cut is not.
    #
    # The null is not computed inline (~120,000 bootstrap evaluations per cell). Pass
    # `benchmark=exchangeable_benchmark(K, T, ...)` for a verdict; without one `fragile` is None,
    # meaning UNKNOWN, never False.
    # `screen` follows a fixed triage rule: a round-number winner_stability cut, OR a score-vs-plurality
    # reversal TOGETHER WITH k*/T < 0.25 -- plus a degenerate-margin guard (a no-strict-winner margin is
    # maximally fragile). v1.0.3 applied the k*/T cut on its own (no reversal conjunction), which flagged
    # strictly more cells; v1.0.4 restores the conjunction. It is still a cheap triage flag, NOT a
    # calibrated verdict -- use `fragile` against your own (K, T) benchmark for that.
    reversal = (a != pp)
    screen = bool(degenerate or (stability < 0.60) or (reversal and (k / T < 0.25)))
    if degenerate:
        fragile = True
    elif benchmark is None:
        fragile = None
    else:
        # `fragile` = winner_stability below the exchangeable null's 5th percentile at this panel's own
        # (K, T) -- a one-sided 5% fragility flag. By simulation (K=6, T=30, 400 trials/condition,
        # n_boot=500) the flag fires 6.8% under PURE NOISE (near the nominal 5%, slightly oversized by
        # the usual finite-sample effect) and 0.0% against a PLANTED STRONG WINNER. noise-rate >
        # true-winner-rate is the CORRECT direction for a fragility detector. The behavior is locked by
        # a standing fire-rate test (tests/test_v1_0_4_fixes.py). `report()`/`resolution_report()`
        # remain available as an alternative presentation; they are not a correction of this field.
        # Resolve benchmark -> a single finite p05, matching R's .resolve_benchmark_p05. A mapping
        # without 'p05' and an ambiguous/non-numeric value are refused with a worded message instead of
        # silently taking an element / raising a raw error. The embedded type-name token is the allowed
        # language-native difference.
        bm = benchmark
        if isinstance(bm, dict):
            if "p05" not in bm:
                raise ValueError(
                    "fragility(): benchmark is a dict but has no 'p05' element -- pass the full "
                    "exchangeable_benchmark() result (median, p05, p95) or just its p05 scalar. "
                    f"Got a dict with keys: {', '.join(str(k) for k in bm)}.")
            _raw = bm["p05"]
        elif hasattr(bm, "p05"):
            _raw = bm.p05
        elif isinstance(bm, (tuple, list)) and len(bm) == 3:
            _raw = bm[1]
        else:
            _raw = bm
        _arr = None
        if not isinstance(_raw, (str, bytes, dict)):
            try:
                _arr = np.asarray(_raw, dtype=float).ravel()
            except (TypeError, ValueError):
                _arr = None
        # R's .resolve_benchmark_p05 checks is.na only (NOT is.finite), so +/-Inf is ACCEPTED (fragile then
        # True); reject NaN / non-numeric / length!=1. `length` mirrors R's length(): 1 for a scalar/string,
        # the element count for a vector. The embedded type-name is the allowed language-native token;
        # R prints the word "class", kept verbatim.
        if _arr is None or _arr.size != 1 or np.isnan(_arr[0]):
            _n = (_arr.size if _arr is not None
                  else 1 if isinstance(_raw, (str, bytes)) else (len(_raw) if hasattr(_raw, "__len__") else 1))
            raise ValueError(
                f"fragility(): benchmark must resolve to a single finite numeric p05 value; got {_r_echo(_raw)} "
                f"(class {type(_raw).__name__}, length {_n}). Pass exchangeable_benchmark()'s result or its p05 "
                f"scalar, not an ambiguous multi-element vector or a non-numeric value.")
        _p05 = float(_arr[0])
        fragile = bool(stability < _p05)
    return {
        "pooled_winner": a, "per_period_winner": pp, "condorcet_winner": cw,
        # `binding_opponent` is the model that unseats `a` in the FEWEST deletions -- NOT the pooled second
        # place, which is `pooled_runner_up`. These differ on real data. `runner_up` is a deprecated alias.
        "screen": screen,                           # cheap heuristic triage flag, NOT a calibrated verdict
        "binding_opponent": b, "runner_up": b, "pooled_runner_up": pooled_runner_up,
        "binding_opponents": binding_ties,
        "plurality_winners": plurality_ties,
        "concentration_by_opponent": conc_by_opp,
        "concentration_range": concentration_range,
        "degenerate_margin": degenerate,   # True => no strict pooled winner; stability is NaN by design
        "k_star": int(k), "k_over_T": float(k / T) if T else np.nan,
        "concentration": concentration, "reversal": reversal,
        "reversal_condorcet": (cw is not None and a != cw),
        "condorcet_status": cstat,
        "condorcet_cycle": (cstat == "cycle"),
        "condorcet_undefined": (cw is None),
        "responsible": resp, "shock_coincidence": coincide,
        "winner_stability": float(stability), "winner_freq": freq, "fragile": fragile,
    }
