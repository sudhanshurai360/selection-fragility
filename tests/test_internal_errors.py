"""The internal error (parity/PARITY.md 8.7.2) must pass through the report() and compare() sites that turn
ordinary errors into "not available" output. Python's sites catch ValueError only, and the internal error is a
RuntimeError subclass; each site is checked in isolation with a planted error. The R twin is
tests/testthat/test-internal-errors.R."""
import importlib
import warnings

import numpy as np
import pytest

from selection_fragility import LossPanel, compare, report
from selection_fragility import _exact

report_mod = importlib.import_module("selection_fragility.report")
compare_mod = importlib.import_module("selection_fragility.compare")


def _panel():
    return LossPanel.from_losses({"a": [1, 1.2, 0.9, 1.1, 1.0, 1.3], "b": [2, 2.1, 1.9, 2.2, 2.0, 2.3]})


def _planted(*args, **kwargs):
    _exact._internal_error("planted")


@pytest.mark.parametrize("site", ["_run_mcs", "resolution_report", "mcb_bound"])
def test_report_lets_an_internal_error_through_each_site(monkeypatch, site):
    p = _panel()
    real = {"_run_mcs": report_mod._run_mcs(p.losses, alpha=0.10, w=p.weights, seed=0),
            "resolution_report": report_mod.resolution_report(p.losses, p.weights, alpha=0.05, power=0.80,
                                                              mcs_alpha=0.10, mcs_seed=0),
            "mcb_bound": report_mod.mcb_bound(p.losses, p.weights)}
    for name, value in real.items():
        monkeypatch.setattr(report_mod, name, _planted if name == site else (lambda *a, v=value, **k: v))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_exact.SelectionFragilityInternalError):
            report(p)


def test_compare_lets_an_internal_error_through(monkeypatch):
    monkeypatch.setattr(compare_mod, "_run_mcs", _planted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_exact.SelectionFragilityInternalError):
            compare(_panel(), _panel())
