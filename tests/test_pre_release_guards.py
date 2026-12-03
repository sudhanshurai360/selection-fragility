"""Regression tests for the 2026-12-01 pre-release review fixes.

(1) mcs() transpose guard: a K x T (models-as-rows) array -- the natural wrong orientation -- must warn.
(2) report()'s MCB-bound line must be gated: framed as an upper bound only when the edge is NOT resolved,
    and as the confident "may be as large as" phrasing only when it IS resolved.
"""
import warnings

import numpy as np
import pytest

from selection_fragility import mcs, LossPanel, report


def _rng_panel(K, T, seed=0):
    rng = np.random.default_rng(seed)
    return np.abs(rng.normal(1.0, 0.3, (T, K))) + 0.1  # T x K (correct orientation)


class TestMcsTransposeGuard:
    def test_transposed_array_warns(self):
        TxK = _rng_panel(5, 30)          # correct 30 x 5
        KxT = TxK.T                       # transposed 5 x 30 (K=30 > T=5)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            mcs(KxT, alpha=0.10, seed=0)
        msgs = [str(w.message) for w in wl]
        assert any("transposed" in m and "K > T" in m for m in msgs), msgs

    def test_correct_orientation_does_not_warn_transpose(self):
        TxK = _rng_panel(5, 30)          # 30 x 5, T=30 > K=5
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            mcs(TxK, alpha=0.10, seed=0)
        msgs = [str(w.message) for w in wl]
        assert not any("transposed" in m for m in msgs), msgs


class TestReportMcbGating:
    # README panel: ar1 wins pooled, nbeats wins 9/10 periods -> NOT identified / not resolved.
    UNRESOLVED = {
        "ar1":    np.array([1.00, 0.98, 1.02, 1.01, 0.99, 1.03, 0.97, 1.00, 1.02, 0.98]),
        "nbeats": np.array([0.90, 0.88, 0.92, 0.91, 0.89, 0.93, 0.87, 0.90, 2.60, 0.88]),
        "ets":    np.array([1.20, 1.18, 1.22, 1.21, 1.19, 1.23, 1.17, 1.20, 1.22, 1.18]),
    }

    def test_unresolved_mcb_is_upper_bound_only(self):
        out = report(LossPanel.from_losses(self.UNRESOLVED))
        mcb = [ln for ln in out.splitlines() if "MCB bound" in ln]
        assert mcb, out
        line = mcb[0]
        assert "upper" in line.lower() and "does NOT establish" in line, line
        assert "may be as large as" not in line, line

    def test_resolved_mcb_keeps_confident_phrasing(self):
        rng = np.random.default_rng(1)
        T = 60
        good = np.abs(rng.normal(1.0, 0.02, T))
        L = {"good": good, "bad": good + 0.5}
        out = report(LossPanel.from_losses(L))
        mcb = [ln for ln in out.splitlines() if "MCB bound" in ln]
        assert mcb, out
        assert "may be as large as" in mcb[0], mcb[0]
