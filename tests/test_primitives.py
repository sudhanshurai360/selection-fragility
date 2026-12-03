"""Exact-sum primitives against the shared fixture parity/fixtures/primitives.json (PARITY.md 8.7.5).

The fixture's expected values come from an independent reference (exact rational arithmetic) written by
parity/tools/make_primitive_cases.py; the R twin of this test reads the same file. Comparison is bit for
bit (float.hex strings, which distinguish -0.0 and every NaN-free value). Step 1 tests the `sum`,
`frexp_e` and `pow2` kinds; the other kinds are tested as their primitives arrive (steps 2 and 3).
"""
import json
import os

import numpy as np
import pytest

from selection_fragility import _exact

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "parity", "fixtures", "primitives.json")
pytestmark = pytest.mark.skipif(not os.path.exists(FIXTURE), reason="parity fixtures not present")


def _records(kind):
    with open(FIXTURE, encoding="utf-8") as fh:
        data = json.load(fh)
    return [r for r in data["records"] if r["kind"] == kind]


def _floats(hexes):
    return np.array([float.fromhex(h) for h in hexes], dtype=float)


@pytest.mark.parametrize("branch", [None, "fsum", "extract"])
def test_xsum_matches_every_sum_record_bit_for_bit(branch):
    records = _records("sum")
    assert len(records) > 500
    bad = []
    for rec in records:
        x = _floats(rec["inputs"]["x"])
        before = x.copy()
        got = _exact._xsum(x, _branch=branch).hex()
        assert np.array_equal(x, before, equal_nan=True), "S modified its argument"
        if got != rec["expected"]["s"]:
            bad.append((rec["family"], got, rec["expected"]["s"]))
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"


def test_frexp_e_matches_every_record():
    records = _records("frexp_e")
    assert len(records) > 1000
    bad = [r for r in records if _exact._frexp_e(float.fromhex(r["inputs"]["m"])) != r["expected"]["e"]]
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"


def test_p2_matches_every_power_of_two():
    records = _records("pow2")
    assert {r["inputs"]["k"] for r in records} == set(range(-1074, 1024))
    bad = [r for r in records if _exact._p2(r["inputs"]["k"]).hex() != r["expected"]["p"]]
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"


def _pinned_numpy():
    req = os.path.join(os.path.dirname(FIXTURE), "..", "tools", "requirements-parity.txt")
    with open(req, encoding="utf-8") as fh:
        return next(line.strip().split("==", 1)[1] for line in fh if line.startswith("numpy=="))


def test_generated_files_match_their_generators(tmp_path):
    """primitives.json and the inline tests are exactly what their generators write today, so a change to
    the reference or the generators cannot go unnoticed (the generators run under the pinned NumPy only)."""
    if np.__version__ != _pinned_numpy():
        pytest.skip(f"generators need numpy {_pinned_numpy()} (requirements-parity.txt)")
    import subprocess
    import sys
    tools = os.path.join(os.path.dirname(FIXTURE), "..", "tools")
    out = tmp_path / "primitives.json"
    subprocess.run([sys.executable, "make_primitive_cases.py", str(out)], cwd=tools, check=True,
                   capture_output=True)
    with open(FIXTURE, "rb") as a, open(out, "rb") as b:
        assert a.read() == b.read(), "primitives.json differs from make_primitive_cases.py's output"
    (tmp_path / "py" / "tests").mkdir(parents=True)
    (tmp_path / "r" / "tests" / "testthat").mkdir(parents=True)
    subprocess.run([sys.executable, "make_inline_tests.py", str(tmp_path / "py"), str(tmp_path / "r"),
                    "--md5-out", str(tmp_path / "inline_tests.md5")], cwd=tools, check=True, capture_output=True)
    with open(os.path.join(tools, "inline_tests.md5"), "rb") as a, open(tmp_path / "inline_tests.md5", "rb") as b:
        assert a.read() == b.read(), "parity/tools/inline_tests.md5 differs from make_inline_tests.py's output"
    import hashlib
    r_bytes = (tmp_path / "r" / "tests" / "testthat" / "test-xsum-inline.R").read_bytes()
    with open(os.path.join(tools, "inline_tests.md5"), encoding="utf-8") as fh:
        assert hashlib.md5(r_bytes).hexdigest() == fh.read().split()[0], "R inline file and its md5 disagree"
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_xsum_inline.py")
    with open(here, "rb") as a, open(tmp_path / "py" / "tests" / "test_xsum_inline.py", "rb") as b:
        assert a.read() == b.read(), "tests/test_xsum_inline.py differs from make_inline_tests.py's output"


@pytest.mark.parametrize("branch", [None, "fsum", "extract"])
def test_mean_var_median_wmean_match_every_record(branch):
    bad = []
    for kind in ("mean", "var", "median", "wmean"):
        records = _records(kind)
        assert len(records) > 100, kind
        for rec in records:
            x = _floats(rec["inputs"]["x"])
            if kind == "mean":
                got = _exact._xmean(x, _branch=branch)
            elif kind == "var":
                got = _exact._xvar(x, _branch=branch)
            elif kind == "median":
                got = _exact._xmedian(x)
            else:
                u = _exact._scale_weights(_floats(rec["inputs"]["w"]))
                got = _exact._xwmean(x, u, _exact._xsum(u, _branch=branch), _branch=branch)
            if got.hex() != rec["expected"]["v"]:
                bad.append((kind, rec["family"], got.hex(), rec["expected"]["v"]))
    assert not bad, f"{len(bad)} mismatches, first: {bad[:3]}"


def test_scale_weights_matches_every_record():
    records = _records("scale_weights")
    assert len(records) > 50
    bad = [r for r in records if [v.hex() for v in _exact._scale_weights(_floats(r["inputs"]["w"]))]
           != r["expected"]["u"]]
    assert not bad, f"{len(bad)} mismatches, first: {bad[:2]}"


def test_kstar_records_through_both_cores():
    """Every kstar record through _breakdown_number_core and _decision_breakdown_core (8.7.5)."""
    import importlib
    frag = importlib.import_module("selection_fragility.fragility")
    records = _records("kstar")
    assert len(records) > 200
    bad = []
    for rec in records:
        la, lb, w = (_floats(rec["inputs"][k]) for k in ("la", "lb", "w"))
        want = (rec["expected"]["k"], rec["expected"]["removed"])
        got = frag._breakdown_number_core(la, lb, w)
        k, opp, removed, _ties = frag._decision_breakdown_core({"a": la, "b": lb}, w, "a")
        if tuple(got) != want or (k, removed) != want or opp != "b":
            bad.append((rec["family"], got, want))
    assert not bad, f"{len(bad)} mismatches, first: {bad[:2]}"
