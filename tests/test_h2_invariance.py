"""H2 weight-scale invariance (parity/PARITY.md 8.7.2 and 8.7.5): every weight-derived quantity uses
u = w * 2^(1-e), so a call with w and the same call with w * 2^k give identical results -- every float field
(bit for bit), string and warning -- for k in -1060, -520, 300, on one-decimal losses and the same losses
times 1e-20. Excluded: outputs that return the weights, and at -1060 the churn rate (S20 averages the unscaled
w, which is subnormal there). The R twin is tests/testthat/test-h2-invariance.R."""
import math
import warnings

import numpy as np
import pytest

import selection_fragility as sf

T = 12
W = np.tile([1.0, 1.25, 1.5, 1.75], 3)
BASE = {
    "a": np.array([1.2, 0.9, 1.4, 1.1, 1.0, 1.3, 0.8, 1.2, 1.1, 1.5, 0.9, 1.0]),
    "b": np.array([1.1, 1.0, 1.5, 1.0, 1.2, 1.2, 0.9, 1.3, 1.0, 1.4, 1.0, 1.1]),   # close to a: k* > 0, stability < 1
    "c": np.array([1.6, 1.4, 1.5, 1.3, 1.8, 1.2, 1.6, 1.4, 1.5, 1.9, 1.3, 1.6]),
}
VARIANTS = {"one_decimal": BASE, "times_1e-20": {m: v * 1e-20 for m, v in BASE.items()}}


def _norm(x):
    """A comparable form: floats as hex (bit for bit), containers recursively, objects by their fields."""
    if isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return "nan" if math.isnan(x) else float(x).hex()
    if isinstance(x, np.ndarray):
        return [_norm(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {str(k): _norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    if hasattr(x, "__dict__"):
        return {k: _norm(v) for k, v in vars(x).items()}
    return repr(x)


def _outputs(L, w, *, drop_churn):
    calls = {
        "pooled_winner": lambda: sf.pooled_winner(L, w),
        "decision_breakdown": lambda: sf.decision_breakdown(L, w, return_ties=True),
        "breakdown_number": lambda: sf.breakdown_number(L["a"], L["b"], w),
        "winner_stability": lambda: sf.winner_stability(L, w, n_boot=50),
        "fragility": lambda: sf.fragility(L, w, n_boot=50),
        "concentration_share": lambda: sf.concentration_share(L, w),
        "pivot_agreement": lambda: sf.pivot_agreement(L, w, n_boot=50),
        "minimum_detectable_edge": lambda: sf.minimum_detectable_edge(L, w),
        "significance_boundary": lambda: sf.significance_boundary(L, w),
        "mcb_bound": lambda: sf.mcb_bound(L, w),
        "resolution_report": lambda: sf.resolution_report(L, w),
        "selection_regret": lambda: sf.selection_regret(L, w),
        "report": lambda: sf.report(sf.LossPanel.from_losses(L, weights=w)),
        "compare": lambda: sf.compare(sf.LossPanel.from_losses(L, weights=w),
                                      sf.LossPanel.from_losses(L, weights=w), n_perm=50),
    }
    out = {}
    for name, call in calls.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                value = _norm(call())
            except ValueError as e:
                value = {"$error": str(e)}
        if name == "compare" and drop_churn and isinstance(value, dict):
            value.pop("churn_base_rate", None)
        out[name] = (value, sorted(str(c.message) for c in caught))
    return out


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("k", [-1060, -520, 300])
def test_scaling_w_by_a_power_of_two_changes_nothing(variant, k):
    L = VARIANTS[variant]
    scaled = W * float.fromhex(f"0x1p{k}")
    back = (scaled * float.fromhex(f"0x1p{-k // 2}")) * float.fromhex(f"0x1p{-k - (-k // 2)}")
    assert np.array_equal(back, W)   # every w * 2^k is exact (undone in two steps: 2^1060 overflows)
    base, other = _outputs(L, W, drop_churn=k == -1060), _outputs(L, scaled, drop_churn=k == -1060)
    for name in base:
        assert base[name] == other[name], name


def test_subnormal_weights_still_find_a_breakdown():
    L = VARIANTS["times_1e-20"]
    w = W * float.fromhex("0x1p-1060")
    assert sf.decision_breakdown(L, w)[0] > 0
    stability, _freq = sf.winner_stability(L, w, n_boot=50)
    assert stability < 1


def test_report_on_1e_310_weights():
    la = np.full(8, 1e-20)
    lb = la + np.array([1, 2, 1, 1, 9, 1, 1, 1]) * 1e-21
    text = sf.report(sf.LossPanel.from_losses({"a": la, "b": lb}, weights=np.full(8, 1e-310)))
    assert "k*=8 of 8 periods" in text
    assert "largest single contributor: 4" in text
