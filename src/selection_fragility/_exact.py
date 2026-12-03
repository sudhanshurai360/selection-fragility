"""Exact summation primitives (parity/PARITY.md section 8.7.1-8.7.2).

`_xsum(x)` returns S(x) of PARITY.md 8.7.1: the correctly rounded (round-half-even) value of the exact sum
of the doubles `x`, except on the rescaled path (unreachable under E21), where it is S(x * 2^-64) * 2^64. The
result is unique, so the R package's `.xsum()` returns the same bits. Nothing here is public API.
"""
import math

import numpy as np

# Number of pass totals formed by the last _xsum call made from outside _xsum (0 for the math.fsum branch
# and for empty, all-zero or non-finite input). Read it as a module attribute: tests use it to check that
# the certified early exit runs on the normative schedule (8.7.5).
_XSUM_PASSES = 0

_P2_64 = float.fromhex("0x1p64")
_P2_M64 = float.fromhex("0x1p-64")
_FSUM_BELOW = 256  # Python uses math.fsum below this length; both branches return the same bits


class SelectionFragilityInternalError(RuntimeError):
    """Raised for broken internal invariants; never for user input (8.7.2)."""


def _internal_error(msg):
    raise SelectionFragilityInternalError("selectionfragility internal error: " + msg)


def _p2(k):
    """2^k as an exact double, for a single whole number k in -1074..1023; refuses what R's .p2 refuses."""
    try:
        kk = int(k)
    except (TypeError, ValueError, OverflowError):
        kk = None
    if kk is None or isinstance(k, (bool, np.bool_)) or kk != k or not -1074 <= kk <= 1023:
        _internal_error(f"_p2() needs a whole number in -1074..1023, got {k!r}")
    return float.fromhex(f"0x1p{kk}")


_REAL_SCALARS = (int, float, np.integer, np.floating)


def _positive_finite(m):
    """m as a float, for a single real number (not a bool) that is finite and > 0; as R's .frexp_e()."""
    if isinstance(m, (bool, np.bool_)) or not isinstance(m, _REAL_SCALARS):
        _internal_error(f"_frexp_e() needs a finite m > 0, got {m!r}")
    try:
        f = float(m)
    except OverflowError:
        f = math.inf
    if not (f > 0) or math.isinf(f):
        _internal_error(f"_frexp_e() needs a finite m > 0, got {m!r}")
    return f


def _frexp_e(m):
    """The frexp exponent e of a finite m > 0 (m = f * 2^e with f in [0.5, 1))."""
    return math.frexp(_positive_finite(m))[1]


def _ceil_log2(m):
    """ceil(log2 m) for a finite m > 0: e - 1 when m is a power of two, else e."""
    f, e = math.frexp(_positive_finite(m))
    return e - 1 if f == 0.5 else e


def _is_check_point(count):
    """The normative check schedule of the certified early exit: 1, 2, 3, 4, then powers of two."""
    return count <= 4 or (count & (count - 1)) == 0


def _combine(totals):
    """Correctly rounded sum of the exact pass totals."""
    if len(totals) == 1:
        return totals[0]
    if len(totals) == 2:
        return totals[0] + totals[1]  # one IEEE addition is the correctly rounded sum of two doubles
    return math.fsum(totals)


def _extract(x):
    """Plain path (finite, max|x| > 0, below the rescale trigger). Returns (sum, pass totals formed)."""
    n = x.size
    mx = (n + 1).bit_length()  # ceil(log2(n + 2))
    p = x.copy()
    totals = []
    while True:
        mu = float(np.max(np.abs(p)))
        if mu == 0.0:
            break
        if totals and _is_check_point(len(totals)):
            beta = mu * _p2(mx)
            if len(totals) == 1:
                s_lo, s_hi = totals[0] - beta, totals[0] + beta
            else:
                s_lo, s_hi = math.fsum(totals + [-beta]), math.fsum(totals + [beta])
            if s_lo == s_hi:
                return s_lo + 0.0, len(totals)
        sigma = _p2(mx + _ceil_log2(mu))
        q = (sigma + p) - sigma
        p = p - q
        totals.append(float(np.add.reduce(q)))  # exact in any order: every partial sum is representable
    return _combine(totals) + 0.0, len(totals)


def _xsum_inner(x, branch):
    n = x.size
    if n == 0:
        return 0.0, 0
    m = float(np.max(np.abs(x)))  # propagates NaN, unlike the built-in max
    if math.isnan(m):
        return math.nan, 0
    if math.isinf(m):
        has_pos, has_neg = bool(np.any(x == math.inf)), bool(np.any(x == -math.inf))
        if has_pos and has_neg:
            return math.nan, 0
        return (math.inf if has_pos else -math.inf), 0
    if m == 0.0:
        return 0.0, 0
    a = (n + 1).bit_length()
    if a + _ceil_log2(m) > 1022:  # rescale trigger (8.1): sum x * 2^-64, then multiply by 2^64
        with np.errstate(under="ignore"):  # scaling down may underflow tiny elements, silently as in R,
            scaled = x * _P2_M64          # whatever the caller's np.seterr (the only NumPy op here that can)
        s, k = _xsum_inner(scaled, branch)
        return s * _P2_64, k
    use = branch if branch is not None else ("fsum" if n < _FSUM_BELOW else "extract")
    if use == "fsum":
        return math.fsum(x.tolist()) + 0.0, 0
    if use != "extract":
        _internal_error(f"unknown _branch {branch!r}")
    return _extract(x)


def _xsum(x, *, _branch=None):
    """S(x) for real or boolean x (never modifies x); anything else is an internal error, as in R."""
    global _XSUM_PASSES
    if _branch not in (None, "fsum", "extract"):
        _internal_error(f"unknown _branch {_branch!r}")
    if type(x) is np.ndarray and x.dtype == np.float64:   # every internal call: no conversion needed
        arr = x.ravel()
    else:
        raw = None
        if x is not None and not isinstance(x, (bytes, bytearray, memoryview, np.ma.MaskedArray)):
            try:
                raw = np.asarray(x)
            except ValueError:  # ragged nesting
                raw = None
        if raw is None or raw.dtype.kind not in "biuf":
            _internal_error(f"_xsum() needs real or boolean numbers, got {type(x).__name__}")
        arr = raw.astype(float, copy=False).ravel()
    s, k = _xsum_inner(arr, _branch)
    _XSUM_PASSES = k
    return s


# ---------------------------------------------------------------------------------------------------------
# The other primitives (PARITY.md 8.1 and 8.7.3). Internal: callers pass validated, finite data. Each sum is
# S, so the R twins in R/exact.R return the same bits. `_branch` is passed to every S call (tests only).

_ZERO_WEIGHTS_MSG = "weights are all zero; at least one period must carry positive weight."


def _scale_weights(w):
    """u = w * 2^(1-e), e the exponent of max|w|, so max u is in [1, 2) and unit weights are unchanged (H2).
    One multiply when 1 - e <= 1023, else two (2^1023, then the rest). All-zero weights raise the existing
    user-facing ValueError."""
    w = np.asarray(w, dtype=float)
    m = float(np.max(np.abs(w))) if w.size else 0.0
    if math.isnan(m) or math.isinf(m):  # callers validate weights; as R's .scale_weights()
        _internal_error(f"_scale_weights() needs finite weights, got max|w| = {m!r}")
    if not (m > 0):
        raise ValueError(_ZERO_WEIGHTS_MSG)
    k = 1 - _frexp_e(m)
    with np.errstate(under="ignore"):  # scaling down may produce subnormals, silently as in R
        if k <= 1023:
            return w * _p2(k)
        return (w * _p2(1023)) * _p2(k - 1023)


def _xmean(x, *, _branch=None):
    """mean(x) = S(x) / n, for n >= 1."""
    x = np.asarray(x, dtype=float)
    return _xsum(x, _branch=_branch) / x.size


def _xwmean(x, u, su, *, _branch=None):
    """S(x * u) / su, with the elementwise products in IEEE double and su = S(u) computed once by the caller."""
    with np.errstate(over="ignore", under="ignore"):  # +-Inf or underflow by definition, silently as in R
        prod = np.asarray(x, dtype=float) * np.asarray(u, dtype=float)
    return _xsum(prod, _branch=_branch) / su


def _xvar(x, *, _branch=None):
    """Sample variance, corrected two-pass (8.1): +Inf if S(d * d) is +Inf, else
    max(0, S(d * d) - S(d) * S(d) / n) / (n - 1), d = x - mean(x); n >= 2. The floor is written
    `v if v > 0 else 0.0` (R: `if (isTRUE(v > 0)) v else 0`), so in both languages a -0.0 or a NaN floors to +0.0."""
    x = np.asarray(x, dtype=float)
    n = x.size
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):  # 8.1's rules, silently as in R
        d = x - _xmean(x, _branch=_branch)
        dd = d * d
    ss = _xsum(dd, _branch=_branch)
    if ss == math.inf:
        return math.inf
    sd = _xsum(d, _branch=_branch)
    v = ss - (sd * sd) / n
    return (v if v > 0 else 0.0) / (n - 1)


def _xmedian(x):
    """Stable ascending sort; odd n: the middle element; even n: (x[h] + x[h+1]) / 2 in double; a zero is +0.0."""
    s = np.sort(np.asarray(x, dtype=float), kind="stable")
    n = s.size
    h = n // 2
    with np.errstate(over="ignore", under="ignore"):  # (a + b) / 2 may overflow or underflow, as in R
        v = float(s[h]) if n % 2 else float((s[h - 1] + s[h]) / 2)
    return 0.0 if v == 0 else v
