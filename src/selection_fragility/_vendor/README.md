# Vendored dependencies

Code here is **not** part of selection-fragility. It is a minimal, unmodified-in-
behaviour subset of a third-party package, bundled so the library can run in
environments where that dependency cannot be installed (notably Pyodide / WebAssembly,
where `arch` cannot be built because it needs compiled extensions and `statsmodels`,
`Cython` and `numba`).

## `_vendor/arch`

A subset of **[`arch`](https://github.com/bashtage/arch)** (v8.0.0) — only the
`arch.bootstrap.MCS` Model Confidence Set implementation and its transitive
dependencies within `arch`. Copyright (c) 2017 Kevin Sheppard; licensed under the
NCSA Open Source License (see `arch/LICENSE.md`).

The edits to the upstream files are limited to: (1) import rewriting — internal `arch.*`
imports are repointed to `selection_fragility._vendor.arch.*`; and (2) removal of
re-exports and module-level constants that the `MCS` subset does not use (e.g. the extra
bootstrap classes re-exported from `bootstrap/__init__.py`, and unused `pandas`-version
constants in `compat/pandas.py`). No numerical logic is altered; the Model Confidence Set
results are bit-identical to upstream `arch` (verified across 220 panels).

## How it is used

`selection_fragility.identify` prefers the real, installed `arch` and only falls back
to this copy when `arch` cannot be imported:

```python
try:
    from arch.bootstrap import MCS as _ArchMCS
except ImportError:            # e.g. Pyodide / WebAssembly
    from ._vendor.arch.bootstrap import MCS as _ArchMCS
```

A normal `pip install selection-fragility` pulls in `arch` as a dependency and uses it
directly; this fallback is never exercised there.

## Updating

Re-vendor from the pinned `arch` version, re-apply the import rewrite, and re-run the
Model Confidence Set parity checks before release.
