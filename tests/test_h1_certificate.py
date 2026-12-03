"""H1 (parity/PARITY.md section 8.6): the Prop 2.2 certificate is computed on the equal-weights decision.
Pinned panels P1-P7 and their measured values are in 8.6; the R twin is
tests/testthat/test-h1-certificate.R (same panels, same texts). Weights 1.000001 and 0.999999 are
1+1e-6 and 1-1e-6 exactly (R writes them as hex)."""
import pytest

import selection_fragility as s
from selection_fragility.report import _prop22_certificate_text as cert_text

CERT = "certifies non-significance at the 5% level (Prop. 2.2, no simulation)"
NOCERT = "does not certify non-significance at the 5% level"
NOCON = "no constraint from Proposition 2.2 at this k*"

P1 = ({"a": [4.0, 4.0, 3.0, 2.0, 3.0, 1.0, 1.0, 2.0, 4.0, 3.0, 2.0, 2.0], "b": [2.0, 2.0, 4.0, 0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 0.0], "c": [3.0, 2.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 0.0, 0.0, 3.0, 4.0]}, [1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999])
P2 = ({"a": [3.0, 1.0, 4.0, 2.0, 1.0, 2.0, 4.0, 2.0, 0.0, 1.0, 4.0, 2.0], "b": [1.0, 4.0, 1.0, 1.0, 0.0, 4.0, 4.0, 1.0, 2.0, 1.0, 4.0, 4.0], "c": [0.0, 1.0, 4.0, 1.0, 1.0, 4.0, 1.0, 4.0, 3.0, 0.0, 0.0, 0.0]}, [1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0])
P3 = ({"a": [2.0, 3.0, 3.0, 0.0, 4.0, 4.0, 4.0, 1.0, 2.0, 2.0], "b": [0.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 4.0, 0.0, 1.0], "c": [1.0, 2.0, 4.0, 0.0, 0.0, 1.0, 0.0, 0.0, 4.0, 1.0]}, [0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999])
P4 = ({"a": [3.0, 3.0, 0.0, 4.0, 4.0, 4.0, 4.0, 3.0], "b": [1.0, 4.0, 1.0, 2.0, 3.0, 3.0, 1.0, 2.0], "c": [2.0, 1.0, 1.0, 4.0, 1.0, 2.0, 0.0, 3.0]}, [0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0])
P5 = ({"a": [4.0, 4.0, 3.0, 3.0, 0.0, 3.0, 2.0, 0.0], "b": [1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 3.0, 1.0]}, [1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001])
P6 = ({"a": [4.0, 2.0, 3.0, 1.0, 4.0, 3.0, 4.0, 0.0, 0.0, 0.0, 2.0, 2.0], "b": [2.0, 0.0, 0.0, 2.0, 0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2.0, 2.0]}, [0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001])
P7 = ({"a": [0.0] * 6, "b": [1.0] * 6}, [1.0] * 6)

def disp(L):
    return {m: m for m in L}

# literal weighted (champ, k, opp) and equal-weights (ku, ru), measured in 8.6
WEIGHTED = {"P1": ("b", 3, "c"), "P2": ("c", 3, "a"), "P3": ("b", 2, "c"), "P4": ("c", 2, "b"), "P5": ("a", 1, "b"),
            "P6": ("b", 5, "a")}
EQUAL = {"P1": (2, "c"), "P2": (2, "a"), "P3": (1, "c"), "P4": (1, "b"), "P6": (4, "a")}
PANELS = {"P1": P1, "P2": P2, "P3": P3, "P4": P4, "P5": P5, "P6": P6}


def test_branch1_non_uniform_weights():
    L = P3[0]
    assert cert_text(L, [float(i) for i in range(1, 11)], "b", 1, "c", 10, disp(L)) == (
        "no constraint from Proposition 2.2 (panel has non-uniform weights)", None)


def test_branch3_equal_weights_k_zero():
    L, w = P5
    assert cert_text(L, w, "a", 1, "b", 8, disp(L)) == (
        "no constraint from Proposition 2.2 (with equal weights, a does not lead b: k*=0)", None)


@pytest.mark.parametrize("name", ["P1", "P2", "P3", "P4"])
def test_branch4_true_when_printed_decision_is_the_equal_weights_one(name):
    L, w = PANELS[name]
    ku, ru = EQUAL[name]
    assert cert_text(L, w, WEIGHTED[name][0], ku, ru, len(w), disp(L)) == (CERT, True)


def test_branch4_false_and_na():
    L, w = P6
    assert cert_text(L, w, "b", 4, "a", 12, disp(L)) == (NOCERT, False)
    L, w = P7
    assert cert_text(L, w, "a", 6, "b", 6, disp(L)) == (NOCON, None)


@pytest.mark.parametrize("name", ["P1", "P2", "P3", "P4"])
def test_branch5_names_the_equal_weights_decision(name):
    L, w = PANELS[name]
    champ, k, opp = WEIGHTED[name]
    ku, ru = EQUAL[name]
    assert cert_text(L, w, champ, k, opp, len(w), disp(L)) == (
        f"for the equal-weights statistic, {champ} vs {ru} has k*={ku}: {CERT}", True)


def test_branch5_false_text():
    L, w = P6
    assert cert_text(L, w, "b", 5, "a", 12, disp(L)) == (
        f"for the equal-weights statistic, b vs a has k*=4: {NOCERT}", False)


@pytest.mark.parametrize("name", ["P1", "P2", "P3", "P4", "P5", "P6"])
def test_contract1_weights_that_pass_are_replaced_by_equal_weights(name):
    L, w = PANELS[name]
    assert s.certified_tied_subset(L, w) == s.certified_tied_subset(L)


@pytest.mark.parametrize("name", ["P1", "P2", "P3", "P4", "P6"])
def test_contract2_certificate_matches_subset_membership(name):
    L, w = PANELS[name]
    champ, k, opp = WEIGHTED[name]
    ru = EQUAL[name][1]
    _, cert = cert_text(L, w, champ, k, opp, len(w), disp(L))
    assert (cert is True) == (ru in s.certified_tied_subset(L))


def test_subset_changes_where_8_6_says():
    assert s.certified_tied_subset(*P1) == ["b", "c"]
    assert s.certified_tied_subset(*P2) == ["a", "b", "c"]


def test_non_uniform_weights_still_refused():
    with pytest.raises(ValueError, match="only supports uniform weights"):
        s.certified_tied_subset(P3[0], [float(i) for i in range(1, 11)])


# Added after the H1 confirmation review (2026-11-20): values measured identical in Python and R.
P8 = ({"a": [4.0, 1.0, 0.0, 3.0, 5.0, 2.0, 3.0], "b": [4.0, 1.0, 1.0, 4.0, 5.0, 2.0, 4.0],
       "c": [3.0, 1.0, 2.0, 3.0, 6.0, 2.0, 5.0]},
      [0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999])


def test_report_prints_the_equal_weights_certificate():
    # report() must use the helper: weighted k*=3 vs b, equal-weights k*=2 vs c (the old code printed a bare
    # certificate attached to the weighted k*).
    L, w = P8
    text = s.report(s.LossPanel.from_losses(L, weights=w))
    assert ("  k*=3 of 7 periods (2, 3, 6) -- for the equal-weights statistic, a vs c has k*=2: " + CERT) \
        in text.splitlines()


def test_branch4_needs_the_same_rival_too():
    # same k*, different binding rival: the text must name the equal-weights rival
    L = {"a": [0.0, 0.0, 1.0, 0.0], "b": [1.0, 1.0, 1.0, 1.0], "c": [1.0, 1.0, 1.0, 1.0]}
    assert cert_text(L, None, "a", 3, "c", 4, disp(L)) == (
        f"for the equal-weights statistic, a vs b has k*=3: {NOCERT}", False)
    assert cert_text(L, None, "a", 3, "b", 4, disp(L)) == (NOCERT, False)


def test_display_names_are_used():
    L, w = P8
    assert cert_text(L, w, "a", 3, "b", 7, {"a": "A!", "b": "b ", "c": "C"}) == (
        f"for the equal-weights statistic, A! vs C has k*=2: {CERT}", True)


def test_exactly_uniform_subnormal_weights_use_equal_weights():
    # before H1 these weights reached the weighted computation and admitted b
    L = {"a": [1e-20] * 10, "b": [3e-20] * 10}
    assert s.certified_tied_subset(L, [1e-310] * 10) == ["a"] == s.certified_tied_subset(L)


# Added after the second confirmation review (2026-11-20): values measured identical in Python and R.
def test_champion_is_chosen_with_equal_weights_too():
    # a and b have equal sums; the weights pick b, equal weights pick a. Old code gave [a, b].
    L = {"a": [0.0, 3.0, 1.0, 0.0, 3.0, 4.0, 1.0, 1.0], "b": [3.0, 1.0, 4.0, 1.0, 1.0, 3.0, 0.0, 0.0],
         "c": [4.0, 3.0, 4.0, 2.0, 2.0, 1.0, 0.0, 3.0]}
    w = [0.999999, 1.0, 1.000001, 0.999999, 1.0, 1.000001, 0.999999, 1.0]
    assert (s.pooled_winner(L, w), s.pooled_winner(L)) == ("b", "a")
    assert s.certified_tied_subset(L, w) == ["a", "b", "c"] == s.certified_tied_subset(L)


def test_branch3_uses_the_printed_champion_and_display_names():
    # P5 with the names swapped: the weighted champion b does not lead a with equal weights
    L = {"b": [4.0, 4.0, 3.0, 3.0, 0.0, 3.0, 2.0, 0.0], "a": [1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 3.0, 1.0]}
    w = P5[1]
    assert s.pooled_winner(L, w) == "b"
    assert cert_text(L, w, "b", 1, "a", 8, {"a": "A1", "b": "B1"}) == (
        "no constraint from Proposition 2.2 (with equal weights, B1 does not lead A1: k*=0)", None)
