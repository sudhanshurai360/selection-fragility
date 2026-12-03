"""The coverage registry parity/tools/sites.json lists every public name (PARITY.md 8.7.5).

A new export without a registry entry would silently escape the reduction scanner, the site oracle, panel
capture and the H2 invariance test, so this test fails until the entry is added. The R twin checks R's
exports against the same file.
"""
import json
import os

import pytest

import selection_fragility

REGISTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "parity", "tools", "sites.json")
pytestmark = pytest.mark.skipif(not os.path.exists(REGISTRY), reason="parity tools not present")


def test_registry_python_entries_equal_the_exports():
    with open(REGISTRY) as fh:
        functions = json.load(fh)["functions"]
    registered = {name for name, entry in functions.items() if entry["py"]}
    exported = {name for name in selection_fragility.__all__ if not name.startswith("__")}
    assert registered == exported, (
        f"missing from sites.json: {sorted(exported - registered)}; "
        f"registered but not exported: {sorted(registered - exported)}"
    )


def test_registry_entries_have_the_spec_fields():
    with open(REGISTRY, encoding="utf-8") as fh:
        functions = json.load(fh)["functions"]
    fields = {"py", "r", "sites", "phase4", "unchanged", "s3", "oracle_fields", "exclusions", "h2"}
    allowed_sites = {f"S{i}" for i in range(1, 22)}
    for name, entry in functions.items():
        assert set(entry) == fields, name
        assert set(entry["sites"]) <= allowed_sites, name
    phase4 = {name for name, entry in functions.items() if entry["phase4"]}
    assert phase4 == {"identified", "mcs_size", "mcs", "model_confidence_set", "exchangeable_benchmark"}
