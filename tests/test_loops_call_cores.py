"""Loops call cores (parity/PARITY.md 8.7.4): each loop calls its core once per iteration and never the
validating public function, and a resample whose weights are all zero still raises exactly the existing
message (H18). The R twin is tests/testthat/test-loops-call-cores.R."""
import importlib

import numpy as np
import pytest

import selection_fragility as sf

frag = importlib.import_module("selection_fragility.fragility")
pivot = importlib.import_module("selection_fragility.pivot")
compare_mod = importlib.import_module("selection_fragility.compare")
resolution = importlib.import_module("selection_fragility.resolution")
prop22 = importlib.import_module("selection_fragility.prop22")

L = {
    "a": np.array([1.2, 0.9, 1.4, 1.1, 1.0, 1.3, 0.8, 1.2, 1.1, 1.5, 0.9, 1.0]),
    "b": np.array([1.1, 1.0, 1.5, 1.0, 1.2, 1.2, 0.9, 1.3, 1.0, 1.4, 1.0, 1.1]),
    "c": np.array([1.6, 1.4, 1.5, 1.3, 1.8, 1.2, 1.6, 1.4, 1.5, 1.9, 1.3, 1.6]),
}
T = 12


def _spy(monkeypatch, module, name):
    real = getattr(module, name)
    calls = []

    def wrapper(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapper)
    return calls


def test_winner_stability_calls_the_winner_core_once_per_resample(monkeypatch):
    calls = _spy(monkeypatch, frag, "_pooled_winner_core")
    sf.winner_stability(L, n_boot=50)
    assert len(calls) == 1 + 50        # the observed winner, then one per resample


def test_pivot_agreement_calls_the_contributions_core_once_per_subsample(monkeypatch):
    calls = _spy(monkeypatch, pivot, "_champ_opp_contributions_core")
    sf.pivot_agreement(L, n_boot=40)
    assert len(calls) == 1 + 40


def test_churn_calls_the_winner_core_once_per_permutation(monkeypatch):
    calls = _spy(monkeypatch, compare_mod, "_pooled_winner_core")
    p = sf.LossPanel.from_losses(L)
    sf.compare(p, p, n_perm=30)
    assert len(calls) == 30


def test_selection_regret_calls_the_winner_core_once_per_fold(monkeypatch):
    calls = _spy(monkeypatch, resolution, "_pooled_winner_core")
    sf.selection_regret(L)
    assert len(calls) == T


def test_opponent_loops_call_the_pair_core_once_per_opponent(monkeypatch):
    calls = _spy(monkeypatch, frag, "_kstar_from")
    sf.decision_breakdown(L)
    assert len(calls) == len(L) - 1
    calls_ct = _spy(monkeypatch, prop22, "_breakdown_number_core")
    sf.certified_tied_subset(L)
    assert len(calls_ct) == len(L) - 1


def test_loops_never_call_the_validating_functions(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a loop called a validating public function")
    for module in (frag, pivot, compare_mod, resolution, prop22):
        for name in ("pooled_winner", "decision_breakdown", "breakdown_number"):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, refuse)
    frag.winner_stability(L, n_boot=20)
    pivot.pivot_agreement(L, n_boot=20)
    resolution.selection_regret(L)
    prop22.certified_tied_subset(L)


def test_a_zero_weight_resample_raises_the_existing_message():
    w = np.zeros(T)
    w[0] = 1.0                       # some block resamples miss the only weighted period (H18)
    with pytest.raises(ValueError, match=r"^weights are all zero; at least one period must carry positive weight\.$"):
        sf.winner_stability(L, w, n_boot=200, block=1)
