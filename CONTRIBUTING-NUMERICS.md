# Numerics: the exact-sum discipline

`selection-fragility` (Python) and `selectionfragility` (R) are one tool: for the same input they return
the same number, to the last bit. This file is the short version of how that is kept; the full contract is
`parity/PARITY.md` (owned by the Python repo, synced read-only into the R repos — never edit `parity/`
there).

## The rule
Every sum, mean, weighted mean, variance and median in a user-facing (non-random) code path goes through
the exact primitives, never through a plain floating-point reduction:

| use | Python | R |
|---|---|---|
| sum | `_xsum` | `.xsum` |
| mean / weighted mean | `_xmean`, `_xwmean` | `.xmean`, `.xwmean` |
| variance (two-pass) | `_xvar` | `.xvar` |
| median | `_xmedian` | `.xmedian` |
| weight scaling (H2) | `_scale_weights` | `.scale_weights` |

`_xsum`/`.xsum` is correctly rounded (round-half-even), so it does not depend on summation order, SIMD
width, or long-double accumulation. Weights are scaled to `[1, 2)` before any product, so results depend
only on the *relative* weights — which is why tiny weights (e.g. `1e-200`) now work.

**Banned in those paths:** `np.sum`/`np.mean`/`np.average`/`np.var`/`np.median`/`np.dot`, built-in `sum`,
`@`, float `**` (Python); `sum`/`mean`/`weighted.mean`/`var`/`sd`/`median`/`cumsum`/`%*%`/`crossprod`,
`^` on floats (R). Integer counts of booleans (e.g. `(a < b).sum()`) are fine.

## What enforces it
- `tests/test_reduction_scanner.py` / `tests/testthat/test-reduction-scanner.R` walk the call graph from
  every public export and **fail** on any banned reduction that is not an explicit, reasoned exemption.
  If you add a genuinely-exact call the scanner doesn't know, add it to that file's exemption list with a
  one-line reason — that is a reviewed change, not a silent one.
- `tests/test_primitives.py` + `tests/test_xsum_inline.py` (and the R twins) check the primitives bit-for-bit
  against an independent reference; the inline tests never skip, so CRAN/sdist exercise them too.
- The parity suites replay a shared fixture through both languages and require agreement to 1e-12.

## Changing a number on purpose
If a change moves a recorded output, rebuild the fixtures (`parity/PARITY.md` "Regenerating everything"),
and `parity/tools/diff_panels.py` must classify every moved field as sanctioned — an unexplained move fails
the gate. Never hand-edit a fixture.
