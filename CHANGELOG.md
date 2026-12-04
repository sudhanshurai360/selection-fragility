# Changelog

All notable changes to `selection-fragility` are recorded here. Versions follow
[semantic versioning](https://semver.org/).

## [2.0.1] — 2026-12-04

Released 2026-12-04. [GitHub release](https://github.com/sudhanshurai360/selection-fragility/releases/tag/v2.0.1)
· Zenodo (this version): [10.5281/zenodo.24812401](https://doi.org/10.5281/zenodo.24812401)
· concept DOI (always the latest version): [10.5281/zenodo.22652326](https://doi.org/10.5281/zenodo.22652326)

A packaging-only release. **No change to any result, API, or behaviour** for a normal
`pip install selection-fragility` — the numbers, functions and outputs are identical to 2.0.0.

### What changes for you

- **The package now also runs in pure-Python environments where `arch` cannot be installed**
  — notably in the browser via [Pyodide](https://pyodide.org) / WebAssembly, where `arch`
  can't be built (it needs compiled extensions plus `statsmodels`, `Cython` and `numba`).
  A normal install still depends on `arch` and uses it directly; only when `arch` cannot be
  imported does the package fall back to a bundled copy of the one piece it uses, the
  `arch.bootstrap.MCS` Model Confidence Set. The fallback produces the same results as `arch`.

### Under the hood

- Vendored a minimal subset of `arch` (v8.0.0 — the `MCS` implementation and its
  transitive `arch` dependencies) into `src/selection_fragility/_vendor/arch/`. The only
  edits to the upstream files are import-path rewrites (`arch.*` →
  `selection_fragility._vendor.arch.*`) plus removal of re-exports and constants not used
  by the `MCS` subset; no numerical logic is changed, and Model Confidence Set results are
  bit-identical to upstream `arch` (verified across 220 panels). `arch`'s NCSA license
  ships alongside it. See `src/selection_fragility/_vendor/README.md`.
- `identify.py` now imports `MCS` through a `try: from arch.bootstrap … except ImportError:
  from ._vendor.arch.bootstrap …` guard.

## [2.0.0] — 2026-12-03

Released 2026-12-03. [GitHub release](https://github.com/sudhanshurai360/selection-fragility/releases/tag/v2.0.0)
· Zenodo (this version): [10.5281/zenodo.24769164](https://doi.org/10.5281/zenodo.24769164)
· concept DOI (always the latest version): [10.5281/zenodo.22652326](https://doi.org/10.5281/zenodo.22652326)

### What changes for you

- **The Python and R packages now give the same numbers, to the last bit** (to a relative 1e-12; the only
  remaining sub-1e-12 difference is the Student-t / normal critical value, which SciPy and R's `qt`/`qnorm`
  round differently in their final bit). Every sum, mean, weighted mean, variance and median is now a
  correctly-rounded exact computation, so results no longer depend on summation order, the platform, or
  which language you use.
- **Very small weights are now accepted.** Weights such as `1e-200`, or discount factors like `0.95**t` over
  a long horizon whose earliest values fall below `1e-100`, used to be refused ("the largest weight is below
  1e-100…"). They now give exactly the same result as the same weights times any power of two, and match
  unit weights where the weighting is uniform. Only relative weights matter.
- **A few outputs move in their last digit or two** versus 1.0.4 — always toward the correct value (e.g. a
  concentration ratio or a minimum-detectable-edge whose old value carried accumulated rounding error). On
  realistic data every *decision* — the pooled winner, k\*, the removed periods, the resolved verdict, the
  fragility read — is unchanged; a 24-cell real-data check against 1.0.4 moved only concentration ratios, in
  the last one or two bits.
- **Non-whole numeric arguments are now refused — in both languages.** Every argument that is a count or a
  random seed — `n_boot`, `n_perm`, `B`, `reps`, `block`, `block_size`, `K`, `T`, `n_rep`, `seed`, `mcs_seed`,
  and `prop22_certifies`'s `k`/`T` — now raises a clear `"… must be a whole number"` error when given a
  fraction (`2.5`), a number as text (`"3"`), a length-≠1 vector, `NaN`/`Inf`, `None`, or a logical (`TRUE`). A
  whole number passed as a float (`5.0`) or a length-1 vector still runs. **This is a behaviour change, chiefly
  on the R side**, which used to truncate or coerce these (e.g. `T=10.7` ran as `10`, `"3"` as `3`); Python used
  to raise a raw error or crash deep in NumPy. Both now refuse identically.
- **An out-of-range `alpha`/`mcs_alpha` now errors instead of a silent "undetermined" verdict.** `report(alpha=2)`
  and `resolution_report(mcs_alpha=2)` used to swallow the bad value and return a report reading "undetermined";
  they now refuse with `"alpha must be strictly between 0 and 1 …"`.
- **`mcs()` warns if you pass a transposed matrix.** `mcs()` takes a T×K array (periods as rows, models as
  columns). If you pass it K×T (models as rows) — the natural mistake when stacking per-model loss vectors — it
  now warns (`K > T … did you mean to pass the data transposed?`) instead of silently computing a meaningless
  confidence set over your periods. `model_confidence_set()` (the `{model: array}` wrapper) was never exposed to
  this.
- **`report()`'s MCB-bound line no longer reads like a positive result when the edge is unresolved.** On a panel
  the report calls "not identified / cannot determine", the MCB line is now phrased as a one-sided upper bound
  that explicitly does **not** establish a real edge exists, instead of "may be as large as X%". When the edge
  *is* resolved the wording is unchanged.
- **No change to any function name, argument, or how you call the package.**

### Changed — exact sums and weight scaling (parity contract `parity/PARITY.md` section 8.7, vs 1.0.4 / `5b9463b`)

- Every non-random statistic at the sites in 8.2 (S1–S21) now uses the exact-sum primitives (`_xsum`,
  `_xmean`, `_xwmean`, `_xvar`, `_xmedian`) and shared cores, so it is bit-identical to the R twin. Weights
  are scaled to [1, 2) before use (H2) — this is what makes tiny weights work and the result independent of
  the weights' magnitude. The `1e-100` tiny-weight refusal is removed.
- `_xvar` is a corrected two-pass variance; on a constant differential it is exactly 0, so
  `minimum_detectable_edge` / `significance_boundary` are exactly 0 there (previously tiny non-zero). k\* is
  found by an estimate-then-verify search over exact remainders.

### Changed — integer-like arguments refuse non-whole input (parity contract E19 / B4, plus B2 and C-i/C-j; `parity/PARITY.md`, `parity/fixtures/`)

- **E19 (both languages).** `n_boot`, `n_perm`, `B`, `reps`, `block`, `block_size`, `K`, `T`, `n_rep`, `seed`,
  `mcs_seed` (and `prop22_certifies`'s `k`/`T`) now refuse any non-whole value with the uniform message
  `"<fn>(): <param> must be a whole number; got <value>."`, byte-identical across R and Python. R previously
  truncate-and-ran a fractional or numeric-string count (`as.integer`); it no longer does — **a breaking change
  for code that relied on that coercion**. A whole value given as a float or length-1 vector still coerces and
  runs; a logical (`TRUE`) is refused (it is not a number). Out-of-range *whole* values keep their existing
  range wording (e.g. `n_boot=0` → "single positive integer").
- **C-i / C-j.** `report()` and `resolution_report()` now validate `alpha`/`mcs_alpha` before the
  model-confidence-set step, so an out-of-range value refuses instead of being swallowed into "undetermined".
- **B2.** `mcs()` now echoes the original `block` value in its refusal (it printed `NA` before), matching its
  `B`/`seed` siblings.
- Measured: 18 Python parity cases and 14 R cases leave `known_failing` (Python 1956→1939, R 49→35); 5 behaviour
  contracts (B4 ×2, E10, E11, E14) now pass in both languages. Full Python suite green; R parity + unit suites green.

The remaining changes merged since 1.0.4 — the R/Python parity contract and combined test suite, the
`exchangeable_benchmark` i.i.d.-null caveat, the `breakdown_number()` weight-length check, and the
pre-release review fixes — are recorded in the sections below.

### Changed — Proposition 2.2 certificate on the equal-weights decision (parity contract item H1, `parity/PARITY.md` section 8.6)
- `certified_tied_subset()`: weights that pass the uniformity test are replaced by equal weights before the
  champion and every pairwise k* are computed (Proposition 2.2 is proved for the unweighted k*). Near-uniform
  weights can change k* on discrete losses, so on such panels the subset can change; for example, losses a
  4,4,3,2,3,1,1,2,4,3,2,2 / b 2,2,4,0,1,2,3,2,1,0,1,0 / c 3,2,1,2,2,2,2,3,0,0,3,4 with weights cycling 1,
  1+1e-6, 1-1e-6 gave [b] and now give [b, c]. Exactly equal weights are replaced too, for example:
  losses a 1e-20 / b 3e-20 (10 periods each) with every weight 1e-310 gave
  [a, b] and now give [a], the same as without weights. The champion is chosen with equal weights too, so
  where only the weights break an equal-weights tie the subset can change: losses a 0,3,1,0,3,4,1,1 / b
  3,1,4,1,1,3,0,0 / c 4,3,4,2,2,1,0,3 with weights cycling 1-1e-6, 1, 1+1e-6 gave [a, b] and now give
  [a, b, c].
- `report()`'s PIVOT certificate line is computed on the equal-weights decision for the printed champion. When
  that decision differs from the printed k* and rival, the line names it ("for the equal-weights statistic, X
  vs Y has k*=N: ...").
- Known limitation (H15): k* treats a margin below about 1e-12 of the loss level as a tie, so when per-period
  loss differences are that small relative to the losses themselves, a consistent lead can get a small k* (or
  k* = 0, when the whole margin is below that tolerance, including when the pooled winner's own tie rule
  names the other model) and a false certificate; check the raw
  differences in that regime. A fix is planned.

### Changed — uniform magnitude caps (R/Python parity contract item E21, `parity/PARITY.md` section 8.4)
"Before" below means the code just before this change (measured 2026-11-20).
- **Huge losses are refused everywhere.** Every function that takes losses now refuses any above 1e100 in
  magnitude, with one message, `loss values must not exceed 1e+100 in magnitude (<where>); ...`. Before,
  `LossPanel`, `decision_breakdown()` and the functions that call it (`winner_stability()`, `fragility()`,
  `concentration_share()`, `pivot_agreement()`), `mcs()` and `identified()`/`mcs_size()` refused them in several
  different wordings, while `pooled_winner()`, `per_period_winner()`, `condorcet_winner()`,
  `condorcet_status()`, `surprise_concentration()`, `certified_tied_subset()`, `selection_regret()` and the
  resolution functions (`resolution_report()`, `mcb_bound()`, `minimum_detectable_edge()`,
  `significance_boundary()`) accepted them and returned results, and `breakdown_number()` returned a wrong k*.
- **Huge weights are refused everywhere.** Weights above 1e100 are refused with `weights must not exceed
  1e+100 in magnitude; only relative weights matter, so rescale them.` Before, only the resolution functions
  (`resolution_report()`, `mcb_bound()`, `minimum_detectable_edge()`, `significance_boundary()`) refused them
  for their size. `certified_tied_subset()` and `identified()`/`mcs_size()` refused
  only non-uniform weights, for an unrelated reason, and accepted uniform huge ones; `LossPanel` (and so
  `report()` and `compare()`), `pooled_winner()`, `decision_breakdown()`, `winner_stability()`, `fragility()`,
  `concentration_share()`, `pivot_agreement()`, `selection_regret()` and `breakdown_number()` accepted them.
  Every weight check now goes through one helper (finite, non-negative, not all zero, at most 1e100).
- **Fewer refusals of tiny weights.** The effective-sample-size check refuses only when the LARGEST weight is
  below 1e-100 (`the largest weight is below 1e-100; ...`). Discount weights such as 0.9**(T - t) over long
  panels, whose earliest weights fall below 1e-100, are accepted.
- **Scale-free uniformity.** The "weights are uniform" test (MCS, Proposition 2.2 certificate, report) runs on
  w / max(w), so non-uniform weights far below 1 in scale (e.g. `[1e-9, 5e-9]`) are no longer treated as
  uniform. They now get what any non-uniform weights get: `identified()`, `mcs_size()` and
  `certified_tied_subset()` refuse them, and every MCS-based output is unavailable for them (`report()`'s verdict
  reads "not available for this panel", `resolution_report()`'s `identified` and `compare()`'s
  `old_champion_still_in_mcs` are `None`), where before they reported an MCS result.
- **MCS weights.** `identified()`/`mcs_size()` validate weights with the shared helper after the panel is built
  and after the reps and block checks (Python has no worded seed check yet), so negative or wrong-length weights are refused even when uniform
  (before, they were accepted, and 1 x T non-uniform weights were silently treated as uniform).
- **Weight shape.** Weights must be one-dimensional. A 2-D array is refused with `weights must be a 1-D array of
  T values ...`; a scalar is refused too (by the same message, or by `breakdown_number()`'s length check).
  Before, what happened depended on the function and the data: some accepted 2-D weights (sometimes with a wrong
  result, e.g. `breakdown_number()` returning k* = 0), others crashed with raw numpy errors or gave unrelated
  messages.
- **Messages.** `decision_breakdown()` given an infinite loss now refuses with the non-finite-loss message (it
  used to give the magnitude message). On the raw-input paths the combined `weights must be finite and of length T` is now two messages
  (length; non-finite values), a bare string reads `weights must be an array-like of T numeric values (one per
  period), not a string; ...` (naming `from_forecasts()`'s "count" shorthand), and weights that cannot be
  converted read `weights must be an array-like of T
  numeric values (one per period); got ... that could not be converted to a numeric array (...)`.
  `breakdown_number()` checks lengths, then weights, then finiteness, then magnitude; some invalid inputs now
  raise `TypeError` where they raised `ValueError`, and the reverse. An integer weight beyond float range, or
  such an integer loss passed to `pooled_winner()` and the other functions that share its loss check, is refused
  with a worded `TypeError` instead of a raw `OverflowError` (code catching `OverflowError` there will miss it); `LossPanel.from_losses()`, `mcs()`,
  `identified()`/`mcs_size()` and `breakdown_number()` still raise the raw error for such a loss (parity
  contract item H6).
- **Rounding at the cap.** `compare()`'s churn base rate and `LossPanel.from_forecasts()`'s per-period means
  (losses and a weights column) are clamped to the range of the values they average, which removes only
  rounding: `np.mean` / pandas' mean of identical values can land one ulp off them (above the cap at 1e100).
  Visible effects: `from_forecasts()` used to refuse a panel whose rows were all exactly 1e100 when a period had a
  few hundred rows (e.g. 463), and now accepts it; and a weights column that repeats one weight on every row of a
  period now gives that weight exactly, where pandas' mean was sometimes one ulp off -- so statistics computed
  from such panels can differ from 1.0.4 in the last digit.

### Added — R/Python parity contract and combined test suite

- The cross-language parity contract (`parity/PARITY.md`) and a combined, replayable case suite
  (`parity/fixtures/cases.json`, replayed by `tests/test_parity_cases.py` and its R twin) now pin that both
  packages accept and refuse the same inputs, return the same fields, and agree to a relative 1e-12 on every
  non-random statistic, with cross-language differences tracked as explicit known-failures until closed.

### Changed — statistical honesty

- `exchangeable_benchmark()` now carries the i.i.d.-null caveat its R port added (a statistical-referee finding):
  the benchmark assumes exchangeable-across-periods losses, which overstates the null spread under the positive
  autocorrelation typical of forecast loss differentials.
- `breakdown_number()`'s weight-length check, previously a no-op on some paths (found by the R port's
  cross-language parity audit), now actually validates the weight vector's length.

### Fixed — pre-release review (2026-12-01, independent oracle + mutation + 6 review lenses)

- **`mcs()` transpose guard** — the one public entry taking a raw T×K array silently returned a meaningless
  confidence set on a transposed (models-as-rows) array; it now warns (K > T), matching every other entry point.
- **`report()` MCB-bound line gated** — on an unresolved panel it now reads as a one-sided upper bound that does
  not establish a real edge exists, rather than implying a possibly-large edge next to a "cannot determine"
  verdict. Both languages, byte-identical.
- **Docs** — removed a stale hard test-count that had drifted through five prior corrections (now points at
  `pytest tests/`); reconciled a power/FDR table that differed between `mcs.py` and `EVALUATION_CARD.md` (the
  card is now the single source of record); softened a "validated at" overstatement; added a README "Gotchas:
  choosing the right field" section (concentration vs concentration_share, the binding-opponent rules, mcs
  indices vs names, `None`-as-undetermined); aligned the shipped `examples/quickstart.py` reading with
  `report()`'s framing.

## [1.0.4] — 2026-10-12

**PUBLISHED 2026-10-12**: GitHub release live, Zenodo minted the version DOI `10.5281/zenodo.23322466`
(v1.0.3 was `10.5281/zenodo.22699905`; v1.0.0 was `10.5281/zenodo.22652327`). `CITATION.cff` and
`EVALUATION_CARD.md` updated with the version, date, and DOI read directly from the live Zenodo record. The
three fields the accompanying paper's Supplement S12 flagged in v1.0.3 are now addressed. Patch release — the
one behavior change is a bug fix that brings a public field into line with the paper's own published rule.

### Fixed

- **`fragility()`'s `fragile` field no longer emits a "retired/inverted" warning.** v1.0.3 warned that the
  `winner_stability < null_p05` verdict was "measured to be INVERTED … fires more under pure noise than against
  a genuine strong winner" and steered callers to `report()`/`concentration_share`. That label was wrong:
  firing *more* under noise than against a true winner is the CORRECT direction for a fragility detector, and
  is exactly what the paper's Section 5.4 recipe is supposed to do. VERIFIED 2026-10-07 by simulation
  (K=6, T=30, 400 trials/condition, n_boot=500): the flag fires **6.8%** under pure noise (near the nominal 5%,
  slightly oversized — the same finite-sample oversizing the paper documents) and **0.0%** against a planted
  strong winner. Even the warning's own cited numbers (10.7% noise vs 1.4% winner) were noise > winner, i.e.
  the correct direction. The warning is removed; the computation is unchanged. The field's direction is now
  locked by a standing fire-rate test (`tests/test_v1_0_4_fixes.py::test_fragile_fire_rate_is_correct_direction`).
  `import warnings` dropped from `fragility.py` (its only use was this warning).

- **`screen` now follows Table 1's fixed Fragile rule EXACTLY** (behavior change). The rule is
  `winner_stability < 0.60` OR (a score-vs-plurality **reversal** TOGETHER WITH `k*/T < 0.25`). v1.0.3 applied
  the `k*/T < 0.25` cut on its own, with no reversal conjunction, so it flagged strictly more cells than the
  published rule. On the real curated panel this over-flagged four series (RSAFS, BOPGEXP, UNEMPLOY, PAYEMS):
  they have `k*/T < 0.25` and stability ≥ 0.60 but no reversal, so Table 1 says Fragile = no and v1.0.4 now
  agrees. `screen` is still documented as a cheap triage flag, not a calibrated verdict.

- **`mcs()` now documents the oversized first-step (elimination) size** (Section 4.2): empirical rejection
  ~0.265 (i.i.d.) / ~0.367 (AR(1), rho=0.25) at K=6, T=30, alpha=0.10 (~2.6× nominal), and ~0.179 / ~0.307 at
  K=4, T=35. Because |MCS| is non-increasing in alpha, a non-identification count read off this test is a
  LOWER BOUND. Documentation only; no behavior change.

### Verified / tested

- **12/12 reproduction re-confirmed against Table 1** on the frozen curated panel: `fragility()` reproduces the
  winner and k* for all 12 series, `model_confidence_set()` reproduces |MCS| under BOTH elimination rules, and
  (new) `screen` now equals Table 1's Fragile column for all 12. Added as a standing guard
  (`test_curated_panel_reproduces_table1`).
- **~50 new tests** in `tests/test_v1_0_4_fixes.py` proactively lock all three fixes (not just regression-on-find):
  no-warning, fire-rate direction, `screen == Table 1 rule` on random panels, the real-data behavior change on
  the four flip series, the first-step-size docstring, and the 12/12 reproduction (both elimination rules).
- **Re-anchored one pre-existing stale test** (`test_stage4_pivot.py::test_recentred_null_benchmark_near_052`):
  its expected ~0.518 reflected a transient PI SARIMA vintage not present in the frozen curated CSV, which gives
  ~0.675. Confirmed the frozen CSV is the paper-consistent vintage (it reproduces all of Table 1) and that PI's
  SARIMA is competitive (pooled loss 1.408, not a flat-forecast bug), so the band was re-anchored to the frozen
  data. Unrelated to the three fixes above.
- Full suite green after the changes: 606 passed, 1 xfailed.

## [1.0.3] — 2026-09-09

**PUBLISHED 2026-09-10**: GitHub release live, Zenodo minted a new version DOI
`10.5281/zenodo.22699905` (v1.0.0's own version DOI, `10.5281/zenodo.22652327`, remains separately
resolvable). See `CITATION.cff` for the current citation metadata.

### Fixed — 2026-09-10, a structural audit finds a fifth instance, then closes the pattern for good

Prompted by an external second opinion (an independent review of this whole remediation history),
which flagged that the champion-floor bug being found FOUR separate times across three rounds was
"not four unrelated bugs — one architectural weakness" and recommended a dedicated structural audit
rather than trusting the next reviewer to catch a fifth instance by luck.
That audit found one: **`pivot.py`'s `_champ_opp_contributions`** picked among decision_breakdown's
tied opponents by total margin `M`, computed via `c.sum()` — order-dependent floating-point
summation. Two opponents whose per-period contributions are exact PERMUTATIONS of each other are
mathematically tied on `M` by construction, but numpy's pairwise summation gave different float64
rounding for the two orderings, and a weight-scale rescaling (a documented no-op) changed which
ordering artifact appeared, flipping which opponent — and therefore which pivotal period /
`concentration_share` value — got named. A relative-floor-plus-name-fallback (the fix used the prior
four times) was deliberately NOT used here: this function's own docstring explicitly rejects a
name-based tie-break, because that reintroduces the exact rename-dependence bug
`TestPivotRenameInvariance` exists to prevent. Fixed instead with `math.fsum` (Shewchuk's algorithm),
which is provably order-invariant — permutation-tied inputs now sum to the bit-identical float
regardless of scale, fixing the root cause rather than adding a threshold around it.

The rest of the audit (every `min`/`max`/`argmin`/`argmax` site across the package) found no further
instances: `decision_breakdown`'s own tie-break compares an exact INTEGER k* (no float-summation
risk); `per_period_winner`/`report()`'s win-counting and every "which period is the largest single
contributor" `argmax` compare individual array elements directly, not summed aggregates (scale-
invariant for positive scale by construction, no accumulation-order ambiguity); `mcs()`'s own
elimination rule is HLN's published, already-studentized statistic and takes no weight parameter at
all, so the bug's precondition (a rescalable weight vector) does not exist there. Documented inline
at each site so a future change doesn't have to re-derive this reasoning.

### Fixed — a third and fourth instance of the same champion-floor bug class

Round-5 stress-review (`champion_pattern_hunt` lens, a dedicated systematic sweep of every source
file for this exact pattern after it was found independently twice before today): two more internal
"champion pick" comparisons that bypassed `pooled_winner()`'s degenerate-tie floor.

- **`resolution.py`'s `_binding_rival`** picked the rival closest to the champion via a raw
  `abs(means[m] - means[champ])` comparison with only a sorted-name tie-break for *exact* ties, no
  relative floor for *near*-ties. Measured directly: a uniform weight rescaling (`w -> w*1e-6`, a
  documented no-op for `np.average`'s ratio) flipped which rival was named "binding," moved
  `significance_boundary` by 73%, and flipped the headline `resolved` verdict itself on unchanged
  data. This is the third confirmed instance of this bug class (after `compare.py`'s
  `_churn_base_rate` and `resolution.py`'s own `selection_regret`, both fixed in `[1.0.2]`) and the
  most consequential — it can flip RESOLUTION's own refusal-rule verdict. Fixed with a floor matching
  `pooled_winner()`'s own (not the module's `_pair_scale`, which carries a `mean(w)` term appropriate
  for raw un-normalized margins, not for `np.average`-computed ratios — an intermediate fix attempt
  using `_pair_scale` was caught still flipping under the same repro before landing this one).
- **`fragility()`'s `pooled_runner_up`** field had the identical raw-min pattern; fixed by routing
  through `pooled_winner()` on the remaining (non-champion) models, with a guard for the case where
  only one non-champion model remains (`pooled_winner()` itself requires >=2 models).
- **`report()`'s LEADERBOARD** printed two models under a byte-identical label when their names
  differed only in trailing/internal whitespace (e.g. `'ar1'` vs `'ar1 '`) — `f"{mm:<15}"` padding
  absorbed the difference. Same "distinct data renders as an indistinguishable duplicate" bug class
  already fixed for PIVOT's period labels; extended to model names (colliding names now print via
  `repr()`; non-colliding reports are byte-identical to before).
- Added regression tests for all three fixes above, plus for the two `[1.0.2]` fixes that shipped
  without dedicated tests (`_churn_base_rate`, `selection_regret`) — an independent review of this
  fix found the first attempt at these two tests were *vacuous* (they hand-built a near-tied panel
  where the champion identity disagreed but, coincidentally, the held-out-period loss values were
  identical either way, so the asserted output never actually changed); replaced with monkeypatch-
  based wiring checks that force a deliberately wrong `pooled_winner` and confirm the reported value
  changes.
- `code/gates/differential_test.py`'s `KNOWN_DIVERGENT` extended to disclose that the frozen pipeline
  copy (`code/instrument/fragility.py`, intentionally unfixed — the historical record behind every
  published number) can now diverge from the package on `pooled_runner_up` for a near-tied panel.

### Fixed — 2026-09-10, 10-lens pre-publish due-diligence round (still `[1.0.3]`, not yet published)

Not a new version bump: the round above already moved this repo's local state to 1.0.3 without ever
publishing it, so this round's fixes accumulate into the same entry per this project's own practice
of publishing once, not once per internal batch (see `[1.0.1]`/`[1.0.2]`'s own history below for why
that convention exists). All 21 findings from a dedicated 10-lens tool-only review were confirmed
real; fixed here.

- **CLI: an invalid `--alpha` silently defeated `--exit-code`'s entire purpose.** `compare()`'s
  broad `except ValueError` (added for a *different*, legitimate case — non-uniform weights
  unsupported by `arch.bootstrap.MCS`) also caught `_validate_alpha`'s error for a malformed
  `--alpha` (the classic "meant 10%" slip, or `nan`/negative), silently classified it as "MCS
  undetermined," and forced `.act = False` — so a real champion change combined with a broken
  `--alpha` still exited 0 under `--exit-code`, the flag whose sole purpose is failing CI on a real
  change. Alpha is now validated before that try/except.
- **CLI: only `FileNotFoundError` was caught, not its `OSError` siblings.** Pointing `compare` at a
  directory (`IsADirectoryError`) or an unreadable file (`PermissionError`, plausible under a CI
  runner's restrictive permissions) raised a raw traceback at exit 1 — the SAME code `--exit-code`
  uses to mean "act on this." Now catches `OSError` directly (`FileNotFoundError`'s own base class).
- **`dist/` held stale, never-published v1.0.1 build artifacts** that a naive `twine upload dist/*`
  would have shipped instead of v1.0.3, silently publishing an old, unreviewed version. Cleaned;
  rebuilt fresh immediately before any future publish step.
- **No bound on period count (T) let an ordinary-looking large input exhaust minutes of runtime and
  multiple GB of memory with zero warning** — `K` (model count) got exactly this treatment in an
  earlier round, `T` never did, despite `mcs()`'s own bootstrap cost scaling with `T*B`. Now warns
  (not a hard error — large T is a legitimate use case) past `T*B > 20,000,000`.
- **Input validation gaps let realistic mistakes escape as raw, unhelpful Python errors** — passing
  a non-dict `L` (a list, string, `None`) or malformed `w`/`weights` (a dict, a bad string) bypassed
  every domain-specific validation this package otherwise applies everywhere else, surfacing as raw
  `AttributeError`/`TypeError`/`ValueError` naming neither the argument nor the calling function.
  Worst case: `identified([1,2,3])` did not raise cleanly at all — it silently reinterpreted the
  list's VALUES as if they were dict keys, producing a message that falsely implied a real model
  named `'1'` was passed. Added clear, consistent `TypeError`s across the raw-array entry points
  (`fragility.py`, `identify.py`, `panel.py`).
- **`report()`'s own docstring and README.md falsely claimed cost "scales fine even to T=5000."**
  False for a panel that reaches a RESOLVED verdict and contains a decisively-separated pair (an
  everyday shape) — measured directly: 10.8-16.1s at a modest K=20, T=20,000 once resolved, with
  zero warning (K=20 is under the K>100 warning threshold). Corrected in `report.py`, `README.md`,
  and `panel.py`'s own K-count warning text; no algorithmic change made under publish-deadline
  pressure — the documentation was wrong, not (necessarily) the code, and fixing an O(T) greedy loop
  correctly deserves its own dedicated, unhurried pass.
- **`selection_regret(L, weights=None)` was the only function in its module not named `w=`** — every
  sibling (`minimum_detectable_edge`, `significance_boundary`, `mcb_bound`, `resolution_report`)
  accepts `w=`; a caller moving between them got a raw `TypeError`. `weights=` is kept as the
  primary/positional name (published in v1.0.0; a patch release must not break it) — `w=` added as a
  purely additive keyword-only alias.
- **`resolution_report()`'s returned dict never named the champion**, only the rival — added a
  `"champion"` key (purely additive).
- **`binding_opponent` (fragility.py, fewest-deletions criterion) and `binding_rival` (resolution.py,
  closest-mean criterion) are different selection rules that can name different models on the same
  panel** (18.25% disagreement measured across 20,000 random panels) — documented explicitly in both
  docstrings rather than renamed, to avoid a breaking API change.
- Smaller error-message and packaging cleanups: consistent `type(x).__name__` formatting, a private
  helper's name no longer leaks into public-API errors, a confusing past-tense guard message
  rephrased, an unreachable dead-code check removed from `mcb_bound()`, `KeyError` standardized to
  `ValueError` for `from_forecasts()`'s "column not found" cases, a `Development Status :: 4 - Beta`
  trove classifier added, and cross-referencing docstring notes added where two functions
  legitimately use different conventions (`alpha` vs `z` in `prop22.py`; the MCS family's alpha
  default of 0.10 vs the resolution family's 0.05).
- Five new regression tests added (`test_stage5_compare.py`, `test_security_adversarial.py`,
  `test_stage2_resolution.py`) for the CLI, resource-exhaustion, validation, and API-alias fixes
  above — an independent review reverted three of them one at a time and confirmed each new test
  fails exactly as expected against the pre-fix code, not just passes against the post-fix code.

### Fixed — 2026-09-10, round 7, the final pre-publish review before v1.0.3 actually ships

Still `[1.0.3]`, not a new bump, same reasoning as round 6 above. A 10-lens tool-only round with no
further review planned after it — 6 raw findings, 5 confirmed real, 1 not real (the smallest,
tightest batch of any round today, consistent with genuinely diminishing severity rather than an
open-ended search).

- **`from_forecasts()` silently misinterpreted an unpivoted long/tidy frame as a valid panel** when
  `group=None` — the single most natural mistake in this documented API. Reproduced on real project
  data (`multiseries/results/breadth_distinct/breadth_distinct_predictions.csv`): auto-inference
  crowned a leftover calendar-year column, the raw prediction column, and three precomputed
  error/scale columns as "6 competing models," pooling every real model's rows together within each
  period, and `report()` printed a fully confident VERDICT over nonsense columns — zero warnings.
  The existing duplicate-(period,group) guard is deliberately scoped to skip `group=None` (a
  legitimate shape on its own), so it structurally could not catch this. Added a differently-scoped
  warning, keyed on rows repeating within a period (a genuinely wide frame has exactly one row per
  period) rather than on `group=None` alone, so it does not fire on the common, correct case.
- **The CLI crashed with an unhandled `UnicodeEncodeError`**, not the documented exit code, when a
  model/label name has characters outside stdout's codepage (CJK, emoji) and stdout isn't UTF-8 —
  the DEFAULT on Windows once output is redirected/piped, exactly the CI-capture scenario
  `python -m selection_fragility compare` exists for. Exit 1 with a raw traceback, the same ambiguity
  round-2/round-6's fixes specifically eliminated for every other failure path. `sys.stdout`
  is now reconfigured (`errors="backslashreplace"`) so an out-of-codepage name degrades to a
  readable escaped form instead of crashing.
- **A ragged (jagged) nested list for a model's loss array leaked a raw numpy error** instead of
  this package's usual clear, model-attributed message — reachable via `LossPanel.load()` on a
  tampered/malformed saved panel file. The sibling `weights=` path was already protected against the
  identical shape; `from_losses()`'s per-model loop now is too.
- Two stale-number touch-ups this round's own version-metadata sweep caught: `pyproject.toml`'s
  classifier-justification comment (548 → current test count) and `this_project_readme.md`'s
  file-map table (`__version__` still listed as `"1.0.1"`).
- Three new regression tests added (`test_stage0_losspanel.py`, `test_stage5_compare.py`) for the
  long-frame warning, the CLI encoding fix, and the ragged-array message.

## [1.0.2] — 2026-09-09

**CORRECTED 2026-09-09** (round-4 stress-review, rounding_sensitivity lens): this version did not
originally exist as its own entry -- two more commits (`f1a0fae`, `f8a3fce`) landed real,
behavior-changing bug fixes under the *same* `1.0.1` version label the doc-only entry below already
used, so `[1.0.1]`'s own "No code/behavior changes" claim had gone false under later commits sharing
its version number. Split out here as a genuine patch bump, per this project's own practice of a
version bump per real change (the `1.0.0 -> 1.0.1` bump below was itself exactly that).

### Fixed — two real correctness bugs, both the same class, found by two different stress-review rounds

- **`compare()` ran the full `arch.bootstrap.MCS` elimination twice per call** (a discarded
  `mcs_size()` call immediately before an identical `_run_mcs()` call) -- a pure performance bug, no
  wrong answers, but ~2x the necessary cost per call.
- **`_churn_base_rate()` (inside `compare()`) and `selection_regret()` both picked their internal
  "champion" via a raw, un-floored comparison**, bypassing `pooled_winner()`'s documented
  degenerate-tie floor that every other champion determination in this package goes through. On a
  near-tied panel this could silently disagree with the champion `compare()`/`resolution_report()`
  actually report to the caller -- measured directly on one such panel: `churn_base_rate` read 0.029
  ("very stable") keyed to an internally-tracked champion different from the one
  `ChangeReport.current_champion` named, versus 0.97 ("very unstable") keyed to the champion actually
  reported. Both now route through `pooled_winner()`.
- `fragility()`'s local `_pair_scale()` closure, duplicating the module-level function of the same
  name, removed (no behavior change, confirmed identical logic).
- Refreshed every stale "13 curated series" figure found across `mcs.py`'s own module docstring,
  `README.md`, and `EVALUATION_CARD.md` (detection rates, false-discovery rate, arch cross-check
  count, the winner_stability-below-threshold callout, the concentration_range example, and the
  evaluation-period median) against the current 12-series panel and current `canonical.json` values,
  independently re-derived, not just relabeled.
- `CONTRIBUTING.md` no longer describes the repository as private.

## [1.0.1] — 2026-09-09

### Fixed — post-release doc-sync gaps, found by a fresh adopter-POV review of the shipped v1.0.0

No code/behavior changes; documentation only, and no `.zenodo.json` involved (see the v1.0.0 note below on why
that file remains absent by design).

- **`README.md`'s `fragile`/`screen` callout described `screen`'s three-way OR rule under `fragile`'s name**,
  contradicting the correct `fragile` definition given nine lines above it in the field table -- the exact
  conflation `fragility.py`'s own docstring already documents catching and fixing once, in the *source*, which
  never propagated to this separately-maintained file. Rewritten to describe each field correctly, and to disclose
  explicitly that neither `screen` nor `fragile` reproduces the accompanying paper's own published `Fragile` column
  (a third, distinct rule with a `reversal` gate neither has): naively applying `screen` to the paper's own Table 1
  flags 11 of 12 series where the paper's own rule flags 7 of 12, on identical data.
- README.md Quick Start's own toy-example comment had its arithmetic backwards — it said the shock-prone model was
  "better on average"; that model actually wins 9 of the 10 example years, but its one shock-year loss (2.60) makes
  its pooled mean worse than the steady model's, which is why the steady model is the pooled winner in that
  example. Comment corrected to describe what the numbers actually show. (Prose-only; not a function-level claim,
  so no dedicated regression test applies here.)
- **`EVALUATION_CARD.md` still said "this package is not yet released to Zenodo"**, contradicting `CITATION.cff`'s
  already-correct, already-live DOI (`10.5281/zenodo.22652327`, confirmed 2026-09-08) — a one-fact-in-three-files
  update that landed in `CITATION.cff` but not here at release time. Corrected.
- **This file's own `## [1.0.0]` header still said "unreleased"** after the actual release. Corrected below.

## [1.0.0] — 2026-09-08

First public release, accompanying an unpublished companion paper (in journal review) applying the same
diagnostic to real official-statistics forecasting panels.

### Added — the v1.0 diagnostic surface (`LossPanel`, identification, resolution, pivot, compare, report)

A full redesign of the reporting layer around one validated entry point, replacing the retired `fragile`/`screen`
verdict (above) with statistics whose calibration was independently verified before shipping, and a discipline of
refusing to answer rather than printing a confident number the data cannot support (R1/R2, in `resolution_report`).

- **`LossPanel`** — the single validated entry point: `.from_losses()` (wide `DataFrame` / 2-D `ndarray` / dict of
  per-model arrays) and `.from_forecasts()` (long forecast-vs-actual frame, computes the loss). Rejects fewer than
  two models or two periods, ragged or non-finite arrays, NaN/inf, duplicate columns (including labels that only
  collide after `str()` coercion), stray metadata columns misread as models, boolean flag columns, mismatched
  weight/label lengths, and loss magnitudes beyond any real per-period metric (`>1e100`, well below where float64
  arithmetic starts to silently overflow). `.save()`/`.load()` round-trip through JSON with the exact same
  validation as building a panel fresh — a saved file is not a shortcut around any of the above.
- **`identified()` / `mcs_size()`** — the Model Confidence Set via `arch.bootstrap.MCS` (`bootstrap='circular'`
  explicitly, since `arch`'s own default is `'stationary'`), column order and dict insertion order independent by
  construction. Refuses non-uniform weights outright rather than silently computing an unweighted MCS while the
  reported champion is weighted.
- **`resolution_report()`, `minimum_detectable_edge()`, `mcb_bound()`, `significance_boundary()`,
  `selection_regret()`** — R1 (is the observed edge against the closest rival actually resolvable at this sample
  size, tested at the correct significance boundary — not the stricter minimum-detectable-edge, a common
  conflation that silently halves the claimed statistical power) and R2 (is the champion point-identified before
  any fragility-adjacent read is answered). `mcb_bound` corrects for having picked the closest rival post-hoc out
  of several candidates (Bonferroni on the critical value). `selection_regret` is a deterministic,
  leave-one-period-out empirical cost of the picking rule.
- **`decision_breakdown()` / `breakdown_number()`** carried over from the original k\* design (below), now
  wired into `prop22_certifies()` / `certified_tied_subset()` — a zero-simulation lower bound on the tied set,
  derived by inverting Proposition 2.2's significance bound directly (no bootstrap at all), certifying
  non-significance only, never significance.
- **`concentration_share()` / `pivot_agreement()`** — replacements for the original `concentration` field
  (rejected after measurement: near-zero power exactly where fragility matters most) and an unshipped
  `pivot_sharpness` candidate (rejected for a structural degeneracy at near-ties). Both were accepted only after
  matched-false-positive-rate testing against real shock configurations, not an AUC comparison.
- **`compare(previous, current)`** — the most-requested missing feature from practitioner review: did the pooled
  champion change since the last run, and is that signal or noise? Identifies genuinely new periods by label (not
  position), refuses to guess when two panels share no periods at all, and reports whether the old champion
  actually left the Model Confidence Set (a real separation) versus still being statistically tied. `.act` is the
  single boolean a CI/pipeline promotion step should gate on.
- **`report(panel)`** — the one-screen summary (VERDICT / LEADERBOARD / RESOLUTION / PIVOT) tying all of the above
  together, with R1/R2 refusal applied consistently so no two sections of the same report can contradict each
  other.
- A CLI (`python -m selection_fragility compare <previous.json> <current.json>`) for gating a promotion step
  without writing Python.

### Fixed after implementation, before shipping

Extensive independent adversarial review (multiple review rounds, several distinct lenses — statistical
correctness, reproducibility, hostile/malformed input, numerical extremes, mutation/aliasing, cross-fix
interaction, statistical calibration) found and fixed real defects across the surface above, including: a churn
statistic that was measuring close to the opposite of its own definition; report sections that could contradict
each other on the same undetermined decision; `LossPanel` silently aliasing (not copying) caller-owned arrays, so
mutating your own data after building a panel could silently change the panel; `LossPanel.load()` bypassing the
same validation `.from_losses()` enforces (accepting negative or all-zero weights, mismatched label lengths, and
non-standard JSON `NaN`/`Infinity` tokens); several statistics whose tie-breaking depended on Python dict
insertion order rather than model identity; and the resolution report's headline "resolved" field claiming a power
target it did not actually deliver (comparing the observed edge against the wrong critical value delivered roughly
50% power at the stated minimum detectable edge, not the intended 80%). None of these affected the retired
`fragility()`/`model_confidence_set()` surface below, which predates this redesign and was not part of it. See the
test suite for the specific regression each fix locks in.

### Fixed in a later, wider round (personal line-by-line review of every source file, not delegated)

Several more rounds of fresh adversarial review, then a personal file-by-file read of the entire package with no
method commitment ("never assume anything is fine"), found real defects that had survived every prior round,
including in files reviewed many times before:

- **`resolution.py`**: the SE estimator used `ddof=0` (population variance) against its own documented intent of
  "sample variance," understating SE worst at small T; `minimum_detectable_edge`/`significance_boundary`/
  `mcb_bound` used a normal (z) critical value when SE was estimated from the same small sample — textbook grounds
  for Student-t (df=T−1) — silently inflating confidence in the `resolved` verdict exactly at small T, the regime
  the tool is meant to serve best; `mcb_bound`'s docstring/`report()` text/README all said "the champion may be up
  to X% *worse*" when the formula computes an upper bound on how much *better* the champion's edge could be —
  math unchanged (already coverage-tested), wording corrected; no T≥2 guard (silent NaN on a 1-period call) and no
  weight-magnitude cap (silent overflow) on the raw-array entry points.
- **`identify.py`**: the exact-tie-breaking jitter's scale was computed panel-wide, so one model with a
  legitimately large-but-valid magnitude (a plausible mixed-units mistake — raw-dollar loss alongside a normalized
  metric) silently corrupted the tie-break for two *unrelated*, decisively-separated small-scale models sharing the
  same panel.
- **`mcs.py`** (the legacy, independently-hand-rolled MCS implementation): no magnitude cap at all — an
  astronomically worse model was silently crowned the *sole* MCS survivor, the opposite of correct, from only a
  `RuntimeWarning`.
- **`panel.py`**: `from_forecasts()` let a model missing a forecast for *some* (not all) rows within a period-group
  silently average over only the rows it did have — comparing models on different, non-comparable denominators
  with no warning; a `(T, 0)`-shaped ndarray crashed with a bare `StopIteration` instead of the clear `ValueError`
  every sibling zero-model path already raises.
- **`report.py`**: two genuinely distinct sub-monthly responsible periods could both truncate to the same `%Y-%m`
  label, printing e.g. `(2020-04, 2020-04)` and reading as a duplicate. Labels are now disambiguated (day-level,
  or an index suffix as a last resort) only within a report whose own responsible-period set actually collides —
  a report with no collision looks exactly as before.
- **`__main__.py`**: every CLI error path (bad file, malformed panel, mismatched models) exited with the same code
  (1) as `--exit-code`'s intentional "block the promotion" signal — indistinguishable to a calling CI pipeline.
  Errors now exit 2.
- **`__init__.py`**: the package's own top-level docstring — the first thing `help()` shows — no longer opens with
  an internal recovery note; it now states what the package does and how to start, matching every other public
  docstring's convention.

### Fixed in a third round (round-2 "does it deliver on its promises" review, 2026-08-26)

The prior round's own CHANGELOG entries above were re-verified against the shipped source rather than trusted, and
three of them were found to describe an intended fix that had never actually been applied — the same defect class
this round exists to catch, recurring inside its own changelog:

- **`__main__.py`**: the "errors now exit 2" claim above was false — no `try`/`except` existed anywhere in the CLI
  dispatch, so a missing/malformed file surfaced as a raw, unhandled Python traceback at exit 1, indistinguishable
  from an actual internal bug. Now genuinely wraps `LossPanel.load()`/`compare()` in a try/except scoped to the
  user-input-class exceptions those functions document (a missing file, corrupt/non-`LossPanel` JSON, a real data
  problem such as a mismatched model set) and exits 2 with a one-line message; anything else still propagates
  uncaught, so a genuine programming error is never mistaken for bad input.
- **`report.py`**: the same-month disambiguation claim above was also false — `_fmt_label` was still a bare
  `strftime("%Y-%m")` with no collision handling anywhere in the file; `k*=2 of 5 periods (2020-04, 2020-04)` was
  reproduced verbatim. `_disambiguate_labels()` now does this for real.
- **`panel.py`**: `from_forecasts()`'s partial-row-NaN guard above was also never shipped — a model with 7 valid
  rows and 3 NaN rows in a period where a sibling model had all 10 built a "clean" panel with no warning, since
  `groupby().mean()` skips NaN by default and the existing NaN/inf check only ever sees the already-averaged
  (NaN-free) result. Now compares each model's non-null row count against the period's true total row count and
  warns, naming the model and the under-covered period(s), before the caller ever gets an "already validated"
  panel with a silently different effective sample size per model.

### Fixed in round 3 (5-persona adoption stress test, 2026-08-26)

Five isolated reviewers, each required to actually install and run the package against a scenario realistic to
their role (an M-competition organizer, an applied forecasting practitioner, a strict IJF referee, an
AMIP-literature-aware researcher, a government/policy adopter) — find only, then a second pass fixed everything
actionable:

- **`EVALUATION_CARD.md`** claimed results were "verified with `python code/gates/frozen_manifest.py --check`"
  against SHA-256-pinned inputs in `FROZEN_INPUTS.md` — neither file was ever built for this package. Corrected to
  honestly describe what verification actually exists (the test suite, the `arch` cross-check, the CI matrix)
  instead of fabricating matching files to make the old claim true. A separate unqualified reference to
  `.zenodo.json`, read as though a Zenodo deposit already existed, was corrected the same way.
- The package's **own docs** (README, CITATION.cff, EVALUATION_CARD.md) had zero engagement with the closest
  prior art (Broderick, Giordano & Meager's AMIP) even though the accompanying paper already handled this
  correctly — a referee or adopter evaluating the standalone package would never see the paper. Ported the
  already-vetted positioning (k\* is exact on AMIP's linear-functional case; the non-reducible contribution is the
  calibrated null plus transport to dependent-data model selection) into the package's own citable docs.
- **`resolution_report()`** didn't accept a `LossPanel` the way `report()`/`compare()` do — passing one gave a
  confusing internal `TypeError` from inside `_validate_losses` instead of a clean top-level message. Fixed for
  API consistency across all three primary entry points.
- Two real, cheap documentation gaps closed: the README quickstart never demonstrated the `labels=` parameter
  (PIVOT printed meaningless period indices instead of real dates — the feature worked, it was just undocumented),
  and never showed how to reshape long/tidy-format data into the Nixtla-style wide shape `from_forecasts()`
  expects.

### Fixed in round 4 (automated fuzzing + zero-context walkthrough, 2026-08-26)

Property-based fuzzing (`hypothesis`, 11 properties, 40–200 examples each) found zero crashes anywhere across the
full public API on valid input, and one real bug:

- **`fragility.py`**: `decision_breakdown`'s k\* was not invariant to positive-scalar rescaling of the weight
  vector, contrary to its documented guarantee ("only relative weights matter"). Root cause:
  `breakdown_number`'s degenerate-margin floor compared a weight-scaled running margin against a threshold
  computed only from the raw loss values, never rescaled by `w` — scaling `w` down far enough could trip the
  floor one period early, understating k\* by 1 (the safer failure direction). Fixed by making the floor
  weight-aware; byte-identical to prior behavior at `w=1` (every pre-existing test).
- The fuzzer's own panel-generator could occasionally draw a column that legitimately triggers `panel.py`'s
  deliberate metadata-column guard — a fuzzer/guard collision, not a product bug — filtered via `hypothesis`'s
  `assume()`.
- Verified release-readiness mechanically for the first time: builds cleanly (sdist+wheel), `twine check` passes,
  installs and imports correctly from a fresh venv, zero known CVEs in dependencies (`pip-audit`).

### Fixed in round 5 (security, reproducibility, extensibility, competition-integrity, R-interop, 2026-08-26)

- **`mcs.py`**: `model_confidence_set`'s bootstrap count `B` had no upper bound — `B=1,000,000` ran unbounded for
  25+ seconds. Fixed with a 100,000 ceiling and a clear error.
- **`pyproject.toml`**: declared dependency floors (`numpy>=1.20`/`pandas>=1.3`/`scipy>=1.7`) predated the
  package's own `>=3.10` Python floor and didn't even build on 3.13. Bumped to the real floors
  (`numpy>=2.1.0`/`pandas>=2.2.3`/`scipy>=1.14.1`), verified by installing at exactly those versions and running
  the full suite unchanged. Added `requirements-lock.txt` pinning the exact currently-tested versions.
- **`__init__.py`**: `from .X import X` re-export pattern silently shadows **four** submodules (`mcs`,
  `fragility`, `compare`, `report`) at their own dotted path — `import selection_fragility.mcs as m;
  m._block_idx` silently returned the wrong object with a confusing `AttributeError`. Fixed with a new,
  documented `_internals.py` giving contributors a stable, non-shadowed path to real submodules without touching
  the existing public API.
- Two real, confirmed (not hypothetical) competition-integrity risks documented, not fixed as code (they're
  correct arithmetic, not bugs): a model with a genuinely worse mean loss can survive MCS elimination up to 100%
  of the time simply by carrying high per-period noise; a participant-controlled weight vector can flip both the
  pooled winner and k\* entirely. See README's "Adversarial use / competition settings" section.
- The package's MCS defaults (`alpha=0.10`, `B=2000`, fixed `block=3`) diverge from R's `MCS::MCSprocedure`
  defaults on all three tunable parameters — previously undocumented. Added a "Using from R" README section with
  a `reticulate` example and an explicit default-mapping table.

### Fixed in round 6 (8-persona forecasting-research + cross-domain review, 2026-08-26)

The headline finding of this round, independently reproduced by 6 of 8 reviewers: **`pooled_winner()`** was not
invariant to positive-scalar rescaling of the weight vector on a near/exact-tied panel — the same
float64-residue-near-a-tie defect class already fixed twice in round 4, in a third independent location. Fixed
with the same relative-floor discipline; verified 0/200,000 mismatches on the exact repro (was 101/200,000).

- **`decision_breakdown`/`pooled_winner`/`winner_stability`/`fragility()`** (the "raw-array tier") gave confusing
  internal errors when passed a `LossPanel` instead of a dict — the same class of gap round 3 found for
  `resolution_report()`. Fixed the same way, via the shared `_unwrap_panel()` helper.
- `report()`'s internal MCS path (`identify.py`, wraps `arch`, default `reps=500`) and calling
  `model_confidence_set()` directly (`mcs.py`'s own implementation, default `B=2000`) can give contradicting
  identification verdicts on the identical panel for highly-correlated candidates (0.998+ correlation). Confirmed
  this is a deliberate cross-check independence, not an accidental mismatch — fixed via explicit
  cross-referencing warnings in both docstrings rather than forcing the defaults to match.
- **The most statistically consequential finding of the whole project**: the package's own guidance to increase
  MCS block length for more persistent/dependent data is actively counterproductive under realistic serial
  dependence. Real simulation (K=5, T=30, alpha=0.10, rho=0.7): P(true best wrongly excluded) is 11.4% at the
  default `block=3`, already above nominal, and 16.4% at `block=12` — the larger block the docstring recommended.
  The counterproductive advice in `mcs.py`/README/EVALUATION_CARD.md was replaced with an honest disclosure
  citing the real numbers, not guidance that doesn't hold up.
- One sentence added distinguishing k\* (descriptive, no multiple-comparisons correction needed) from
  `mcb_bound` (a real corrected confidence bound for the same post-hoc rival-selection structure); an inline
  hint added after VERDICT whenever a result is unresolved, so a reader can't stop at "VERDICT: identified"
  before reaching the power caveat.
- Cross-domain findings disclosed, not code bugs: MCS becomes entirely unavailable under realistic
  traffic-weighted A/B panels (`arch` has no native non-uniform-weight support — the tool correctly refuses
  rather than computing something silently wrong); no native multi-metric reconciliation for recommender-system
  evaluation; Walsh's clinical Fragility Index relationship independently re-verified as related in philosophy
  but not a strict mathematical generalization.

### Fixed in round 7 (integrity audit + realistic long-tenure domain deep-dives, 2026-08-27)

Explicitly requested to answer a direct concern about whether the test suite's "all green" was genuinely real.
A fresh clone from GitHub into an independent venv reproduced the exact claimed test result and independently
re-executed 5 major fixes against that clean install. A hollow-test hunter deliberately reverted two major fixes
and watched tests fail across 8 different files, proving they're load-bearing; found exactly 1 genuinely hollow
test (fixed) and one `xfail`-strictness gap (closed, `xfail_strict = true` now set). Mutation testing (8
controlled, fully-reverted mutations) found 6 of 8 caught immediately by specific tests, and pinpointed 2 real,
previously-unprotected regression gaps — `mcs.py`'s own overflow guard and `panel.py`'s dict-input metadata-column
guard could both have been silently reintroduced-broken with zero test failures; both now have real regression
tests.

- **`resolution_report()`** crashed raw and uncaught on non-uniform weights (only visible with realistic
  enrollment-ramp weighted data, not a smaller uniform example) — fixed internally, preserving real computed
  values rather than falling back to an external NaN pattern.
- **`breakdown_number`**'s "responsible periods" diagnostic finds periods propping up the *current winner's*
  margin specifically — a disruption that temporarily favors the challenger is nearly invisible in that output
  even though something real happened. Not a bug; now stated explicitly in the docstring.
- Domain deep-dives (clinical trials, A/B testing, government/policy at up to 50-year horizons, LLM benchmark
  leaderboard evaluation) found no other bugs.

### Fixed in round 7.5 (first real cross-platform CI run, 2026-08-27)

A CI matrix (Linux/Windows/macOS × Python 3.10–3.13) had existed since round 2 but had never actually triggered
on GitHub — it lived at the wrong path (`.github/workflows/` is only discovered at the repository root, not
inside this package's own subdirectory). Moved to the real root; the first real run found genuine
cross-platform bugs no amount of single-machine testing could have caught:

- The packaging test suite imported the tomllib standard-library module unconditionally, which failed outright on
  Python 3.10 (that module only entered the standard library in 3.11). Added a fallback import and the matching
  conditional test dependency — a CI-environment-level fact verified by the cross-platform matrix itself running
  green, not a single unit test.
- Reading README.md raised a decode error on Windows specifically: any file read without an explicit encoding
  uses the OS default (`cp1252` on Windows, not UTF-8), and README.md contains a real UTF-8 character outside
  that range. Swept the whole tree for unencoded `open()`/`read_text()` calls — 8 sites fixed, including one in
  real library code (`panel.py`), not just tests — again verified by the cross-platform CI matrix itself, not a
  single named function.
- A malformed path (a hardcoded `.rsplit("/tests/", 1)` assuming forward-slash paths, silently wrong on
  Windows' backslash separators) fixed with `pathlib` in two files.
- A CLI stderr-matching test compared a full Windows path string against differently-escaped subprocess output —
  fixed to assert on the filename only.
- A performance-regression guard's 20-second ceiling (calibrated on one fast local machine) was too tight for
  GitHub's shared, slower CI runners — hit on both Linux (20.5s) and Windows (24.2s). Raised to 60 seconds, still
  tight enough to catch a genuine algorithmic regression by a wide margin.

All 12 jobs (3 OSes × 4 Python versions) now pass, confirmed on a real run.

### Fixed in round 8 (10-agent code-validation + 6-domain stress test, 2026-08-27)

The most valuable finding of the whole project came from a holistic, line-by-line fresh-eyes read of the current
codebase (distinct from every prior theme-targeted review): **six public, prominently-exported functions**
(`minimum_detectable_edge`, `significance_boundary`, `mcb_bound`, `selection_regret`, `concentration_share`,
`pivot_agreement`) plus `certified_tied_subset` had never received the `LossPanel`-acceptance fix their sibling
functions got in rounds 3 and 6 — a blind spot no theme-targeted review could structurally catch, since each
prior round's fix was scoped to whichever specific function that round's reviewer happened to test. Fixed via
the existing `_unwrap_panel()` pattern, applied consistently this time. Also corrected a false claim made in a
round-7 fix comment (that `compare()` already degraded gracefully on non-uniform weights) that this same read
caught.

- **`panel.py`**: `LossPanel.save()`/`.load()` was not atomic under concurrent access — a real stress test
  reproduced ~300 corrupted reads per 800 attempts. Fixed with the standard write-to-temp-then-`os.replace()`
  pattern (atomic on both POSIX and Windows). Multiprocessing and threading were both independently confirmed
  safe via real adversarial stress tests otherwise.
- **`compare.py`**: crashed raw and uncaught on non-uniform weights. Fixed to degrade gracefully like its
  documented peers, with a deliberately conservative failure mode — on an MCS computation error it reports
  "undetermined" rather than a default, and forces its action flag to `False`, so an automated pipeline can
  never mistake "couldn't compute" for "genuinely safe to act."
- Four functions that legitimately return `None` per their own accurate docstrings (`condorcet_winner`,
  `prop22_certifies`, `concentration_share`, `pivot_agreement`) had signatures that didn't say so — fixed.
- An exhaustive independent mathematical re-derivation of every formula in the package against its cited
  literature source (Hansen-Lunde-Nason 2011, Kish 1965, Politis-Romano 1992, Bonferroni-corrected MCB bounds)
  found zero discrepancies.
- Six new-domain deep-dives (epidemiology, energy grid, insurance, manufacturing, marketing, sports analytics)
  found zero code bugs and three genuine, now-documented non-bug findings: a pooled `report()` can mask a large
  regime-driven reversal (see README's domain-specific pitfalls section); a single catastrophic observation can
  dominate the whole comparison in a way the leaderboard view alone won't reveal; right-censored data is silently
  accepted with no warning. Epidemiology separately found that evaluating against premature vs. settled ground
  truth can flip the winner in any backfill-revised domain — not a tool defect, permanently regression-locked.
- A formatting defect (squished single-line docstrings in 4 files) and an efficiency issue (`fragility()` ran an
  expensive bootstrap before checking a cheap condition that would discard the result anyway) also fixed.

430 passed, 1 xfailed at the close of round 8 (up from 259 at the close of the initial 6-agent review) — see the
test suite itself for the specific regression each entry above locks in.

### Fixed in round 9 (Phase-2 holistic review of the paper repo, 2026-08-27/28)

- **`fragility.py`**: `concentration`/`conc_by_opp` divided a near-zero-but-technically-positive weighted margin
  `M` through to a huge, meaningless ratio instead of reporting the pair as an effective tie — the same
  degenerate-margin floor `breakdown_number()` already applies (`_MARGIN_REL_FLOOR`) had never been extended to
  these two fields. First fix reused the pre-existing `degenerate` flag's whole-panel scale (`_loss_scale(L)`);
  an independent review found a concrete counterexample where an unrelated, never-winning, large-magnitude model
  elsewhere in the panel inflates that whole-panel scale enough to falsely mark a genuinely decisive margin as
  degenerate — inconsistent with `breakdown_number()`'s own per-pair convention, the function that actually
  computes `k_star`. Corrected to a per-pair scale (`_pair_scale()`, matching `breakdown_number()`'s own formula
  exactly), recomputed independently for each opponent in `conc_by_opp` so one wide-magnitude co-binding
  opponent can't contaminate another's degeneracy read. The pre-existing `degenerate` field was updated to the
  same per-pair scale so it and `concentration` can no longer disagree about whether the same margin is
  degenerate (their documented mutual-consistency contract). A second, fresh-context review independently
  reproduced both the original bug (negative control) and the fix, and confirmed the corrected formula matches
  `breakdown_number()`'s character-for-character.

464 passed, 1 xfailed at the close of round 9.

### Fixed in round 10 (Phase-2 holistic review of the paper repo, 2026-08-28)

- **`fragility.py`**: `breakdown_number()`'s greedy removal order, `np.argsort(c)[::-1]`, does not guarantee
  stability for equal margin contributions (default `kind='quicksort'`), and the trailing `[::-1]` reverses the
  whole result -- so two periods with the exact same contribution could be removed in an order that is an
  accidental byproduct of the sort algorithm rather than a stated convention. k* (the removal count) is
  unaffected -- deleting either member of a tied pair removes the same amount -- but which periods land in
  `removed_period_indices` is not, when the greedy loop stops partway through a tied group. Fixed via
  `np.argsort(-c, kind="stable")`: identical to the old code whenever no two contributions tie exactly, and for
  a genuine tie, deterministically prefers the earlier period (ascending original index). A fresh-context review
  independently reproduced the old-vs-new behavior on a constructed tie-at-the-boundary example, fuzz-tested
  200,000 all-distinct arrays (0 mismatches between the old and new sort) and 50,000 forced-tie arrays (0
  tie-break violations), and confirmed "earliest period" is a more principled convention than a sort-algorithm
  accident given periods (unlike model names) already carry a real chronological order.

465 passed, 1 xfailed at the close of round 10.

### Fixed in rounds 11-13 (11-angle deep review + two further 10-agent audits, 2026-08-29 -- 2026-09-05)

**CORRECTED 2026-09-07** (round-4 8-lens PyPI-preflight audit): this file previously jumped straight
from round 10 to nothing, even though substantial work happened in between (test files carrying
mtimes and in-file comments through 2026-09-05) -- EVALUATION_CARD.md's own test-count claim ("379")
and this file's own last recorded count (465) had both drifted from the real, current figure with no
record of what moved the number. Filling the gap at commit-level detail (full line-item history for
these rounds lives in the paper monorepo's own commit messages and session records, not duplicated
here) rather than leaving it unrecorded:

- **`7be69eb`** (2026-08-29) — closed 6 code/data issues found by an 11-angle deep review, touching
  `test_stage3_kstar_prop22.py` and `test_stage4_pivot.py`.
- **`2d52972`** (2026-09-02) — a 10-agent code review across the paper and this tool together; added
  `test_stage5_compare.py`/`test_stage6_report.py` coverage among 13 files changed.
- **`54669ea`** (2026-09-02, round-2 phase 1) — fixed six confirmed tool bugs, one CRITICAL
  (`pooled_winner()`'s whole-panel-vs-per-pair tie-tolerance defect, see `code/instrument/`'s own
  changelog in the paper repo for the full account); added `test_security_adversarial.py` and more
  of `test_stage3_kstar_prop22.py`.
- **`8a1b0c5`** (2026-09-05, round 3) — a 10-agent audit of round 2's own work, closing findings
  including a `d_max_over_median` mixed-sign fix in `surprise_concentration()` and a hollow-test fix
  in `test_stage3_kstar_prop22.py`'s tie-strength monotonicity check.

### Fixed in round 14 (8-lens external pre-PyPI-publish audit, 2026-09-07)

The first review round to simulate a stranger about to `pip install` this package cold, rather than
auditing it as an insider. Found and fixed real defects none of rounds 1-13 had surfaced, despite
their combined depth -- being correct internally and being safe to hand to an external user turned
out to be different properties:

- **`panel.py`, `from_forecasts()` (BLOCKING)**: the `models=None` auto-inference branch silently
  EXCLUDED any genuinely numeric model column stored as object/string dtype (e.g. from a CSV read
  without explicit dtype control) -- no warning, no error. Reproduced: the actual best model,
  stored as numeric strings, vanished entirely and `report()` printed a confident verdict over the
  remaining models as if nothing were missing. Fixed via scoped `pd.to_numeric` coercion on
  object-dtype columns (explicitly excluding datetime64, which "succeeds" under naive coercion by
  reinterpreting itself as nanosecond-epoch integers).
- **`panel.py`, `from_forecasts()` (HIGH)**: `group` was validated as a column but never used as
  part of the aggregation key, so a duplicated `(group, period)` row (a re-appended CV fold, a
  fan-out join) was silently pooled into that period's mean -- reproduced flipping a verdict with
  zero warning. Fixed with a `ValueError` when `(period, group)` isn't unique, scoped to
  `group`-not-`None` only (a broader version broke a legitimate, intentionally-designed test proving
  multiple rows per period with no group column is a real, supported shape).
- **LossPanel-acceptance gap (HIGH)**: following the README's own Stage 0 -> Stage 1 example
  literally raised a raw internal `TypeError`. `identified()`/`mcs_size()` (identify.py),
  `per_period_winner`/`condorcet_winner`/`condorcet_status`/`surprise_concentration` (fragility.py),
  and `model_confidence_set` (mcs.py) all now accept a `LossPanel` directly via the same shared
  `_unwrap_panel` helper every other panel-accepting function already used -- a completeness sweep
  confirmed every applicable public function now accepts one, with the one correct, documented
  exception (`mcs()`, the raw T x K matrix engine).
- **`report.py` (HIGH)**: `report()` called `identified()`, `mcs_size()`, AND `_run_mcs()`
  separately -- three independent calls each re-running the same `arch` bootstrap MCS computation
  from scratch. Deduped to one call (~3x measured speedup at K=200/T=50: 9.3s -> 3.1s), verified as
  a pure speedup with no behavior change. Added a K-scaling warning to `LossPanel` construction
  (K>100) since no guidance existed anywhere despite `mcs()` having explicit ceilings on other
  parameters.
- **Documentation**: `surprise_concentration()` and the `python -m selection_fragility compare` CLI
  were both real, working, exported/implemented features with zero README mentions -- documented,
  every claim independently verified against real execution.
- **Packaging**: `MANIFEST.in` was missing `requirements-lock.txt` and `tests/*.py` (including
  `conftest.py` -- a downloaded sdist's own test suite gave 140 fixture errors, not a clean pass);
  the CI matrix referenced from EVALUATION_CARD.md only ever lived in the private monorepo, so the
  standalone public repo would have shipped with zero registered CI -- a repo-root-adapted copy now
  ships inside this package itself.

541 passed, 1 xfailed at the close of round 14.

### Fixed in round 15 (final pre-publish real `pip install` + clean-venv test run, 2026-09-07)

Round 14 audited the package's *contents*; this round actually did the thing a first user does --
built fresh sdist/wheel artifacts, installed each into a genuinely clean virtualenv (not the
long-lived dev environment every prior round ran tests in), and ran the real test suite against the
installed copy rather than the source tree. That surfaced one thing internal testing never would,
because the dev environment's own pinned `pandas==2.3.3` (see `requirements-lock.txt`) never
exercises it:

- **`panel.py`, `from_forecasts()` (BLOCKING, pandas 3.x)**: round 14's own numeric-string-column
  fix (above) scoped its `pd.to_numeric` coercion to `is_object_dtype` columns only. pandas 3.0 --
  the version any `pip install selection-fragility` resolves to today, since `pyproject.toml` pins
  no upper bound -- made its dedicated string dtype the DEFAULT representation for string data,
  including a plain `pd.Series(["1.5", "2.3"])`; such a column is no longer `is_object_dtype` at
  all. Reproduced directly against a clean pandas-3.0.5 install: the round-14 fix's own worked
  example (a numeric-string `nbeats` column, the best model) vanished from `model_cols` again,
  silently, the identical failure mode round 14 closed for pandas 2.x. Fixed by also matching
  `isinstance(dtype, pd.StringDtype)`, which correctly catches the new default on 3.x, an explicit
  opt-in `dtype="string"` column on 2.x, and -- confirmed directly -- never a datetime64 column
  (native or object-boxed), so it cannot reopen the datetime-swept-in-as-numeric bug the
  object-only scoping was written to prevent in the first place. Verified against a genuinely clean
  install on both pandas 2.3.3 and 3.0.5: 541/541 and 529/529 (12 tests skip cleanly in the minimal
  sdist-only venv, each for the same reason -- the private golden-master data file those tests read
  isn't shipped with the package or present outside the project's own dev environment, exactly as
  intended) respectively, both from the built sdist, not the source tree. A second, independent
  review then found the fix above still missed a third string-dtype shape (`pd.ArrowDtype`); widened
  to `pd.api.types.is_string_dtype`, confirmed to cover all three shapes and still correctly exclude
  datetime64 -- see the code comment for the full account.
- The one test whose own setup asserted `dtype == object` (`test_numeric_string_column_is_recovered
  _as_a_model`) had the identical pandas-generation assumption baked into its precondition; loosened
  to accept either representation of "a column of number-looking strings," matching the fix above.
