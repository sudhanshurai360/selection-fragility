"""selection_fragility.mcs — the Model Confidence Set (Hansen, Lunde & Nason 2011), the identification companion to k*.

Given a T x K matrix of per-period losses (T periods, K models), the MCS returns the set of models that are
statistically INDISTINGUISHABLE from the best at level alpha. |MCS| = 1 means the best model is point-identified;
|MCS| > 1 means selection is not identified -- a set of models is tied, and which one you "crown" is not
supported by the data. k* then measures how fragile a crowned winner is; the MCS says whether a unique winner
exists at all.

Range statistic T_R = max_{i,j} |dbar_i - dbar_j| / se_ij, with se from a CIRCULAR block bootstrap over periods
(Politis-Romano; see _block_idx); iteratively eliminate the worst-mean-loss model until the equal-predictive-
ability null is not rejected at alpha. The Monte-Carlo p-value uses the standard (b+1)/(B+1) form (Davison &
Hinkley 1997).

Caveats
--------
LIMITED POWER AT SMALL EDGES. Under the DEFAULT studentized elimination rule the equal-predictive-ability test
has low power against small accuracy edges: on the accompanying study's 12 curated shock-prone macro series
(25-36 evaluation periods each, median 33) detection rose from roughly 0.2 at a 2% edge to about 0.65 at 10%
and ~0.78-0.79 at 30-50%, with a false-discovery rate on genuinely null panels of about 1%. Part of the
small-edge shortfall is arithmetic rather than resolution: an edge handed to a model already well behind does
not make it best; the rest is shock-year variance, not panel length. SINGLE SOURCE OF RECORD: the exact
detection-rate and FDR figures live in EVALUATION_CARD.md's Limitations table (reconciled 2026-12-01 to end a
drift where this docstring restated slightly different numbers than the card/README); cite that table, not these
rounded figures.

THESE FIGURES REPLACE an earlier docstring reporting 0.00 at every edge up to 10%, which came from a superseded
design that re-centred all models to an equal pooled mean and made one high-variance benchmark uneliminable.
That docstring also quoted raw-rule detection rates of 19%/35%/45%; no producer in this project computes them
and they must not be relied on.

At small T the MCS will frequently return |MCS| > 1, so a large tied set can reflect LOW POWER as much as a
genuine tie. Do NOT read |MCS| > 1 as a well-powered "these models are equivalent" -- read it as "cannot be
distinguished at this sample size", and report an MCS block-length sweep rather than a single number.

- The elimination step defaults to Hansen-Lunde-Nason's published e_max statistic (studentized deviation from
  the survivor-set average), not the raw-mean simplification used before 2026-07-27. Switching between the two
  rules changes NOTHING on the accompanying study's 12 curated series -- both give identical tied sets on every
  series -- so the simplification was never load-bearing there, but pass `elimination="raw"` to recover the old
  rule if you need it. Either way, cardinality is cross-checked against an independent MCS implementation
  (`arch`): the identified/non-identified verdict agrees on all 12 series in the accompanying study; exact
  tied-set cardinality agrees on 10 of 12 (the two disagreements each differ by exactly one model and remain
  non-identified under either implementation). Cross-check against an independent MCS implementation for your
  own headline claims too."""
import warnings

import numpy as np

from .fragility import _unwrap_panel, _check_loss_magnitude, _r_echo, _require_whole, _I32_MAX

# Below this many evaluation periods, a zero bootstrap standard error is a small-sample artifact
# rather than evidence of a deterministic gap. See the se<=0 branch below.
MIN_T_FOR_ZERO_SE = 8
# Relative floor below which a bootstrap standard error is arithmetic noise rather than a measurement.
# See the long note at its use site. Mirrored in the pipeline copy, code/pipeline/mcs_test.py.
_SE_REL_FLOOR = 1e-12
# Elimination rule: "studentized" is Hansen-Lunde-Nason's published e_max; "raw" is the pre-2026-07-27
# simplification. Module-level so it is visible and overridable without threading a new kwarg everywhere.
ELIMINATION = "studentized"
# Magnitude cap: mcs() refuses |loss| > 1e100 through fragility._check_loss_magnitude (E21, parity/PARITY.md
# section 8.4). Without it, squaring a ~1e200 deviation inside the bootstrap se overflows to inf, t_obs becomes 0,
# and the survivor set depended on column order (confirmed by reproduction before the cap existed).
# Bootstrap resample count ceiling. mcs()'s cost scales with T*B; nothing previously bounded B, so a
# small, innocuous-looking config value (B=1_000_000) could run unbounded for tens of seconds or more
# even on a small panel -- found in round-5's adversarial security review. 100,000 is 50x the
# documented default (2000) and comfortably above any legitimate precision need (Monte-Carlo p-value
# resolution beyond B=100,000 is far finer than the alpha thresholds this package operates at), while
# still rejecting the clearly-pathological end of the range.
_MAX_BOOTSTRAP_B = 100_000
def _block_idx(T, block, rng, circular=True):
    """Block-bootstrap indices over evaluation periods, CIRCULAR by default (Politis & Romano 1992).
    Why circular rather than moving-block. The moving-block scheme draws a start uniformly from 0..T-block, so an
    observation near either END of the sample is reachable by only the few blocks that overlap it, while an
    interior observation belongs to `block` distinct windows. Inclusion probabilities are therefore markedly
    non-uniform: measured at T=38, block=3, the first and last observations are resampled at ~0.34x the rate of an
    interior one -- a 3.2x spread, widening to 5.2x at block=5. The circular scheme wraps blocks past the end, so
    every observation lies in exactly `block` windows and inclusion is uniform (measured ratio 1.02-1.04, i.e.
    Monte-Carlo noise). It also makes the estimate far less sensitive to the block length, which is a tuning
    parameter no user should have to reason about: on one reference cell, winner_stability spans 0.168 across
    block lengths 1-8 under moving-block versus 0.039 under circular, and the moving-block curve shows an
    unjustifiable 0.157 jump between block=1 and block=2 that is purely the edge effect switching on.
    The cost is joining the end of the sample to its beginning, which is legitimate under the stationarity already
    assumed by the Model Confidence Set apparatus; the canonical MCS implementations use the closely related
    stationary bootstrap, which also wraps. Pass circular=False to recover the previous moving-block behaviour.
    """
    if block <= 1:
        return rng.integers(0, T, size=T)
                     # iid case: identical under either scheme
    if not circular:
        out = []
        while len(out) < T:
            start = int(rng.integers(0, max(1, T - block + 1)))
            out.extend(range(start, min(start + block, T)))
        return np.asarray(out[:T])
    starts = rng.integers(0, T, size=int(np.ceil(T / block)))
    return np.concatenate([(s + np.arange(block)) % T for s in starts])[:T]
def mcs(L, alpha=0.10, B=2000, block=3, seed=0, elimination=None):
    """Model Confidence Set on a T x K loss matrix (lower loss = better).
    Returns (surviving_indices, p_at_stop): the column indices of the models in the MCS, and the p-value at which
    elimination stopped. |surviving| == 1 => point-identified; > 1 => non-identified (a tied set).
    Notes
    -----
    - A pair whose per-period loss differential is CONSTANT and non-zero (one model beats the other every single
      period) has zero bootstrap variance -- treated as a certain rejection (t -> inf), not skipped. A differential
      that is exactly zero is a genuine tie and is uninformative (skipped).
    - If T <= block the bootstrap has no resampling variability; the block is shrunk with a warning so the test
      retains power.
    - BLOCK LENGTH'S EFFECT ON SIZE UNDER REAL SERIAL DEPENDENCE IS NOT WELL-CHARACTERIZED BY THIS PACKAGE. A round-6
      review (2026-08-27) simulated K=5, T=30, alpha=0.10, a genuine true-best model, and AR(1) loss-differential
      dependence (rho=0.7, realistic, not extreme): P(true best wrongly excluded) was 11.4% at block=3 (already
      above the nominal 10%) and 16.4% at block=12 -- a LARGER block made size WORSE, not better, contradicting the
      "bump the block for more-persistent data" advice this docstring used to give. Independently re-verified with a
      different DGP (varying the true edge from 0 to 0.1): block=12 was worse than block=3 in every configuration
      tested. Do NOT assume a bigger block improves coverage on dependent data -- validate block-length choice
      against your own data via simulation (the same discipline EVALUATION_CARD.md's power table already follows),
      and report an MCS block-length sweep rather than a single number regardless of which block you pick.
    - FIRST-STEP (ELIMINATION) SIZE IS OVERSIZED AT SMALL T. On EXACTLY-NULL panels the first elimination
      step's empirical rejection rate exceeds its nominal alpha: measured ~0.265 (i.i.d. losses) and ~0.367
      (AR(1), rho=0.25) at K=6, T=30, alpha=0.10 -- about 2.6x oversized -- and ~0.179 / ~0.307 at K=4, T=35
      (accompanying paper, Section 4.2). Since |MCS| is non-increasing in alpha, correcting the oversizing can
      only ENLARGE the surviving set, so a non-identification count read off this test is a LOWER BOUND, and a
      singleton on a small panel is weaker evidence of point identification than its p-value suggests.
    - `elimination`: "studentized" (default, HLN's e_max) or "raw" (the pre-2026-07-27 simplification). Pass
      `elimination=None` (the default) to read the module-level `ELIMINATION` flag AT CALL TIME rather than baking
      a value in as a Python default argument -- a plain default argument is evaluated once at function-definition
      time, so setting `selection_fragility.mcs.
ELIMINATION = "raw"` afterwards would silently have no effect.
    """
    if elimination is None:
        elimination = ELIMINATION
    if elimination not in ("studentized", "raw"):
        raise ValueError(f"elimination must be 'studentized' or 'raw'; got {elimination!r}")
    # PARITY (2026-11-25, 10-agent review L2/L3/L5): coerce B/block/seed up front exactly as R's mcs
    # does (R/mcs.R:87-99 suppressWarnings(as.integer(.)) + a worded length/NA/range check), BEFORE
    # `default_rng(seed)` consumes seed. mcs was the one public function never brought to the _r_whole
    # standard the other count args use, so a whole-float/numpy-int B/block/seed raw-crashed where R
    # coerces-and-runs, and B>=2^31 gave the B-ceiling message instead of R's "single positive integer".
    # A whole value out of R's 32-bit range is R's as.integer->NA, worded here the same way. A non-whole
    # B/block/seed (fractional scalar / string / vector) now refuses: E19 whole-number contract, now
    # closed bilingually (R refuses the same non-whole input with the whole-number message). The
    # surviving 32-bit range checks keep R's "single ... integer" wording; the B<1 and B>ceiling checks
    # below run on the coerced int.
    bi = _require_whole(B, "B", "mcs(): ")
    if not (-_I32_MAX <= bi <= _I32_MAX):
        raise ValueError(f"mcs(): B must be a single positive integer; got {_r_echo(B)}.")
    B = bi
    blk = _require_whole(block, "block", "mcs(): ")
    if not (0 <= blk <= _I32_MAX):
        raise ValueError(f"mcs(): block must be a single non-negative integer; got {_r_echo(block)}.")
    block = blk
    si = _require_whole(seed, "seed", "mcs(): ")
    if not (0 <= si <= _I32_MAX):
        raise ValueError(f"mcs(): seed must be a single non-negative integer; got {_r_echo(seed)}.")
    seed = si
    # R/mcs.R:105-111: a data.frame with any non-numeric column refuses with a worded message BEFORE the
    # matrix coercion, otherwise np.asarray(df, float) raw-crashes with "could not convert string to
    # float: 'x'". R's `vapply(L, is.numeric, logical(1))` maps is.numeric over columns POSITIONALLY
    # (as list elements), and is.numeric is FALSE for logical/character/factor AND complex. So we iterate
    # L.dtypes POSITIONALLY (NOT label-lookup L[c]: with duplicate column names L[c] returns a
    # multi-column DataFrame and is_numeric_dtype(DataFrame) is False, false-refusing a legitimate numeric
    # frame that R runs), and a column is "bad" unless its dtype is numeric AND not bool (R
    # is.numeric(TRUE)=FALSE) AND not complex (R is.numeric(complex)=FALSE; pandas calls complex numeric,
    # and np.asarray(..., float) would otherwise SILENTLY drop the imaginary part and run). Checked before
    # the named-container guard to mirror R's order; a DataFrame is not a dict/LossPanel so the two are
    # disjoint. A fully-numeric DataFrame falls through and coerces-and-runs via np.asarray below, exactly
    # as R's as.matrix(data.frame) does.
    import pandas as pd  # local: keep mcs.py's module level numpy-only / arch-free
    if isinstance(L, pd.DataFrame):
        _ptypes = pd.api.types
        _bad = [str(L.columns[_i]) for _i, _dt in enumerate(L.dtypes)
                if not (_ptypes.is_numeric_dtype(_dt)
                        and not _ptypes.is_bool_dtype(_dt)
                        and not _ptypes.is_complex_dtype(_dt))]
        if _bad:
            raise ValueError(f"mcs(): data.frame column(s) {', '.join(_bad)} are not numeric; "
                             f"mcs() needs a numeric matrix.")
    # F-7 (2026-12-01): a named container -- a dict `{model: vector}` or a LossPanel -- belongs in
    # model_confidence_set() (which returns surviving model NAMES), not in mcs(), which takes a plain
    # T x K matrix and returns column indices. R refuses it with a worded pointer (R/mcs.R:109-115,
    # is.list(L) && !is.data.frame(L)); without this guard np.asarray(dict, float) raw-crashes with a
    # numpy TypeError. Caught here before the matrix coercion, matching R's order (after the B/block/seed
    # coercion, before as.matrix). Detected by exact TYPE (dict or LossPanel), NOT by duck-typing on
    # .losses/.labels: pandas resolves df.losses/df.labels as COLUMN attribute-access, so a DataFrame with
    # columns named "losses"/"labels" would be a false-positive refusal -- R's !is.data.frame exclusion runs
    # such a numeric DataFrame, so the twin must too (a numeric DataFrame still coerces-and-runs via
    # np.asarray below, exactly as R's as.matrix(data.frame) does). (6-agent review, planted-bug lens.)
    from .panel import LossPanel  # local import keeps mcs.py's module level numpy-only / arch-free
    if isinstance(L, (dict, LossPanel)):
        raise ValueError(
            "mcs(): L is a list, not a numeric T x K matrix. mcs() takes a plain matrix of losses; a "
            "named list `{model: vector}` (or a LossPanel) goes through model_confidence_set() "
            "instead, which returns surviving model NAMES rather than column indices."
        )
    rng = np.random.default_rng(seed)
    L = np.asarray(L, float)
    # ALPHA VALIDATION. FIXED 2026-09-02 (round-2 10-agent review, CONFIRMED SEVERE). `identify.py`'s
    # `_validate_alpha` was added 2026-08-16 for exactly the practitioner slip below and wired into
    # identify.py and resolution.py -- but never into mcs.py, the one module where `alpha` is actually
    # consumed (`if p >= alpha` below). Verified on a T=20, K=4 panel: alpha=10 (meaning "10%") and
    # alpha=nan both returned a POINT-IDENTIFIED singleton, because `p >= 10` and `p >= nan` are both
    # always False so every model is eliminated; alpha=0.0 and alpha=-1 never eliminate anything.
    # All four are silent, plausible-looking, and wrong. Checked inline rather than imported from
    # identify.py on purpose: identify.py imports `arch`, and mcs.py is deliberately numpy-only.
    # Shape/finite branch FIRST (parity, 2026-12-02), mirroring R/mcs.R:118-124: a non-scalar,
    # non-numeric, or non-finite alpha refuses with "mcs(): alpha must be a single finite number
    # strictly between 0 and 1; got a <type> of length <n>." instead of a raw float()/comparison crash.
    # Requires a genuine scalar number (a Python list/array is not coerced; same rationale as
    # identify._validate_alpha). Class is the Python type name (F-11 class-name idiom; R says "numeric").
    _na = np.size(alpha)
    try:
        _alpha_ok = (isinstance(alpha, (int, float, np.integer, np.floating))
                     and not isinstance(alpha, (bool, np.bool_))
                     and bool(np.isfinite(alpha)))
    except (TypeError, ValueError, OverflowError):
        _alpha_ok = False
    if not _alpha_ok:
        raise ValueError(f"mcs(): alpha must be a single finite number strictly between 0 and 1; got a "
                          f"{type(alpha).__name__} of length {_na}.")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"mcs(): alpha must be strictly between 0 and 1 (it is a significance level, "
                          f"e.g. 0.05 or 0.10, not a percentage); got {alpha}.")
    if L.ndim != 2 or L.shape[1] < 2:
        raise ValueError(f"mcs() needs a 2-D T x K loss matrix with K>=2 models; got shape {L.shape}.")
    if not np.all(np.isfinite(L)):
        raise ValueError("mcs(): loss matrix has non-finite values (NaN/inf); drop or impute those periods first -- "
                         "a NaN silently poisons a model's mean and can crown a spurious point-identified winner.")
    _check_loss_magnitude(L, "the loss matrix")
    if B > _MAX_BOOTSTRAP_B:
        raise ValueError(f"mcs(): B={B} exceeds the {_MAX_BOOTSTRAP_B} bootstrap-resample ceiling. Cost scales "
                          f"with T*B, so a large B on even a small panel can run for a very long time; "
                          f"{_MAX_BOOTSTRAP_B} is already 50x the documented default (2000) and far finer "
                          f"Monte-Carlo resolution than this test's alpha thresholds need. If you have a genuine "
                          f"reason to exceed it, call the bootstrap loop directly rather than through this guard.")
    if B < 1:
        raise ValueError(f"mcs(): B must be a positive integer; got {B}.")
    T, K = L.shape
    # TRANSPOSE GUARD. ADDED 2026-12-01 (pre-release API-footgun review, CONFIRMED): mcs() is the one
    # public entry point that takes a bare T x K array with no LossPanel in between, so it is the single
    # most natural place to pass data the wrong way round. The package's native shape is {model: array(T)};
    # a user who does `mcs(np.array(list(losses.values())))` gets a K x T (models-as-rows) array, i.e.
    # exactly transposed. With the common K < T that silently passes every check above (shape[1]=T>=2) and
    # mcs() computes an MCS over T "models" from K "periods" -- a fully-formed but meaningless survivor set,
    # no error, no warning. Verified directly: a 5-model x 30-period array returned survivor indices up to
    # 28. Every OTHER entry point already warns on K>T via panel._check_K_vs_T; mcs.py is deliberately
    # numpy-only (no panel import), so it carries its own inline K>T warning in the same spirit (worded for
    # the raw T x K array it takes, so a touch more specific than panel's). Warn-and-proceed, not an error,
    # exactly like _check_K_vs_T: a genuine K>T panel is a supported (if unusual) use. The R twin
    # (R/mcs.R) carries the identical guard.
    if K > T:
        warnings.warn(
            f"mcs(): K={K} models but T={T} periods (K > T) -- this looks like it might be a transposed "
            f"loss matrix (mcs() expects a T x K array: periods as rows, models as columns); did you mean "
            f"to pass the data transposed?",
            UserWarning, stacklevel=2,
        )
    # PARITY E16 (2026-11-25): refuse an absurd T*B up front, BEFORE any warning, with a worded message
    # (naming B=) -- not run into a multi-GB allocation / hang (c00895: T=21500 x B=100000 ~ 17 GB; R
    # hit its 16 GB vector limit, Python computed ~685s). The B<=100000 ceiling and this joint T*B
    # ceiling bound the same cost (index = 8 bytes x T x B); 1e9 cells ~ 8 GB, well above every real and
    # documented-slow use (the project's own T*B ~ 1e5; the blessed "supported but slow" max T=200000 x
    # B=2000 = 4e8 still runs). R refuses identically (R/mcs.R), so this closes c00895 in both languages.
    if int(T) * int(B) > 1_000_000_000:
        raise ValueError(
            f"mcs(): T={T} periods x B={B} bootstrap resamples = {float(T) * float(B):,.0f} exceeds the T*B "
            f"cost ceiling of 1,000,000,000 (the bootstrap index needs ~8 bytes per cell, so this would "
            f"allocate many GB). Reduce B= or T so their product is at most 1,000,000,000.")
    # D2 LARGE-K WARNING (R/Python parity, added 2026-12-01): raw-array mcs() bypasses loss_panel()'s
    # large-K warning, so warn here too (threshold 100 = R's .LARGE_K_WARN_THRESHOLD). Before the
    # small-T warning to match R's order. Byte-identical to R's mcs.R text.
    if K > 100:
        warnings.warn(
            f"mcs(): K={int(K)} models -- the native MCS engine's pairwise elimination is super-cubic in K "
            f"(O(K^3 * B)); expect this to be slow for large K. Not an error -- narrow to a candidate "
            f"shortlist if you don't need the full set.",
            UserWarning, stacklevel=2,
        )
    # SMALL-T/RATIO WARNING (R/Python parity, added 2026-12-01). R emitted this static caveat in both
    # mcs() and identified()/mcs_size() (R/mcs.R's .SMALL_T_RATIO_WARN = 10); Python had it in neither
    # -- a parity gap (the twin must emit the same warnings). Byte-identical to R's mcs.R wording, and
    # placed here (after the T*B ceiling, before the large-T*B warning) to match R's warning ORDER.
    if T / K < 10:   # .SMALL_T_RATIO_WARN; ~18% false elimination at T=30/K=3, ~41% at T=12/K=4 under a true null
        warnings.warn(
            f"mcs(): T={int(T)} periods for K={int(K)} models (T/K={T / K:.1f}) is a small-sample regime where this "
            f"procedure's false-elimination rate runs well above the nominal alpha={alpha:.2g} -- under a TRUE "
            f"null with no real difference among models, at alpha=0.10 it was measured at ~18% (not 10%) "
            f"at T=30/K=3 and ~41% at T=12/K=4. This is a blanket caveat tied to T alone, not a diagnosis of "
            f"THIS panel -- a genuinely well-separated panel at this T can still have a reliable VERDICT; "
            f"but if the models are close, treat 'not identified' as noisier than alpha={alpha:.2g} implies, and "
            f"an 'identified' singleton with the same suspicion. Not an error -- small-T panels are "
            f"supported -- but interpret VERDICT accordingly.",
            UserWarning, stacklevel=2,
        )
    # LARGE-T*B COST WARNING. ADDED 2026-09-10 (round-6 stress-review, security_resource_exhaustion
    # lens, CONFIRMED HIGH): the B ceiling above notes "cost scales with T*B" but only ever bounded B
    # -- T (period count) had no corresponding guard anywhere in the package, unlike K, which got
    # exactly this treatment in round 4 (panel.py's _LARGE_K_WARN_THRESHOLD). Since mcs()/
    # model_confidence_set() are public, top-level functions callable directly on a raw array with no
    # LossPanel gate in between, an ordinary-looking large-T input (e.g. a high-frequency eval frame)
    # reaches this cost with zero warning. Measured directly on this package's own boot-index
    # construction (this loop, isolated): T=1000 -> 0.5s, T=10000 -> 5.2s, T=50000 -> 25.7s at the
    # default B=2000 -- roughly linear in T*B, and at T=200000 (B=2000, still the default) 136s
    # wall-clock and 3.2GB from this step alone. Warn (not a hard error, unlike B/loss-magnitude
    # above): a large-but-real T, like a large-but-real K, is a legitimate, supported use case, just a
    # slow and memory-heavy one -- keyed on T*B jointly since cost is driven by their product, not by
    # either alone, and set well above the package's own real usage (T~25-75 throughout this
    # project's own pipeline, T*B~1e5) so it never fires there.
    if T * B > 20_000_000:
        warnings.warn(
            f"mcs(): T={T} periods x B={B} bootstrap resamples = {T * B:,} -- boot-index construction "
            f"cost scales with T*B (measured on this package's own benchmark: ~5s at T=10,000/B=2,000, "
            f"~26s at T=50,000/B=2,000, minutes and multiple GB at T=200,000+). This is not an error "
            f"-- large T is supported -- but expect it to be slow and memory-heavy; consider a smaller "
            f"B if you don't need fine Monte-Carlo p-value resolution.",
            UserWarning, stacklevel=2,
        )
    if T <= block:
        block_eff = max(1, T // 2)
        warnings.warn(f"mcs(): T={T} <= block={block}; shrinking block to {block_eff} so the bootstrap retains power.")
        block = block_eff
    boot = [_block_idx(T, block, rng) for _ in range(B)]
    surv = list(range(K))
    p_stop = 1.0
    while len(surv) > 1:
        sub = L[:, surv]; k = len(surv)
        dbar = sub.mean(0)
        bmeans = np.array([sub[idx].mean(0) for idx in boot])
          # B x k
        pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
        TRb = np.zeros(B); TR = 0.0
        for (a, b) in pairs:
            diff = bmeans[:, a] - bmeans[:, b]
            se = diff.std()
            obs_diff = dbar[a] - dbar[b]
            # DEGENERATE-se TEST, scale-relative -- NOT `se <= 0`. A bootstrap differential that is constant in
            # exact arithmetic does not reliably compute to std()==0: summing and dividing the block means leaves
            # fp residue whose size tracks the LOSS LEVEL. Measured on the T=1 identical-models case: at loss
            # level 1.0 se came out exactly 0.0, but at loss level 0.0 it came out 2.6e-23 -- so the exact-zero
            # test fired for one and missed the other, and the miss produced t_obs = 3.8e15, p = 0.0005 and a
            # "point-identified" verdict from a single period. The guard was magnitude-dependent dead code.
            # Comparing against a relative floor makes it scale-free: se this small relative to the losses being
            # compared carries no information, it is arithmetic noise. Real bootstrap se is O(sd/sqrt(T)), many
            # orders of magnitude above this floor, so no genuine test is caught by it.
            scale = max(abs(dbar[a]), abs(dbar[b]), abs(obs_diff))
            if se <= _SE_REL_FLOOR * scale:
                # A degenerate se means the bootstrap saw NO real variation in this pair's mean difference. That is only
                # evidence of a real gap when there is enough data for the absence of variation to mean
                # something. At tiny T it is an artifact -- with T=1 every resample is the same observation, so
                # se is 0 by construction and ANY non-zero difference, however microscopic, yielded
                # TR = inf => "certain rejection" => |MCS| = 1. A tool whose central claim is that small
                # samples cannot identify a winner must not report point-identification from one period.
                # Below MIN_T_FOR_ZERO_SE we decline to reject on a degenerate standard error.
                if abs(obs_diff) > 0 and T >= MIN_T_FOR_ZERO_SE:
                    TR = np.inf
                                        # deterministic non-zero gap: certain rejection
                continue
                                               # obs_diff == 0: genuine exact tie, skip
            t_obs = abs(obs_diff) / se
            TR = max(TR, t_obs)
            TRb = np.maximum(TRb, np.abs(diff - obs_diff) / se)
        # standard Monte-Carlo p-value (b+1)/(B+1); TR=inf (deterministic dominance) -> p=0 (certain rejection).
        p = float((np.sum(TRb >= TR) + 1) / (B + 1)) if np.isfinite(TR) else 0.0
        if p >= alpha:
            p_stop = p; break
        # ELIMINATION RULE -- see docstring. "studentized" is HLN's e_max: drop argmax of the model's mean-loss
        # deviation from the survivor-set average, studentized by the same bootstrap already drawn.
        # AUDITED 2026-09-10 (structural post-publish sweep for the "raw champion-pick comparison,
        # no relative floor" bug class already found 4 times elsewhere in this package, and a 5th
        # time in pivot.py's _champ_opp_contributions by this same sweep). This argmax is NOT an
        # instance of that class: (1) it is HLN's own published elimination rule (which model to
        # drop next), not an internal "who is the champion" convenience pick this package invented;
        # (2) `mcs()` takes no weight parameter at all -- the entire bug class requires a weight
        # vector whose absolute SCALE can vary while its ratios stay fixed, and there is no such
        # parameter here to rescale; (3) t_dot is already STUDENTIZED (divided by its own bootstrap
        # SE), not a raw unnormalized mean, so it does not share pooled_winner's original failure
        # mode. A tie in t_dot/dbar resolves by array index, which is sorted-name order (`models =
        # sorted(L)` at the top of this function), matching the deterministic convention used
        # elsewhere in this package.
        if elimination == "studentized":
            d_dot = dbar - dbar.mean()
            b_dot = bmeans - bmeans.mean(axis=1, keepdims=True)
            se_dot = b_dot.std(axis=0)
            scale = np.maximum(np.abs(dbar).max(), 1e-300)
            safe = se_dot > _SE_REL_FLOOR * scale
            t_dot = np.where(safe, d_dot / np.where(safe, se_dot, 1.0), np.where(d_dot > 0, np.inf, -np.inf))
            drop = int(np.argmax(t_dot))
        else:
            drop = int(np.argmax(dbar))
                                 # legacy raw-mean rule
        surv.pop(drop)
        p_stop = p
    return surv, p_stop
def model_confidence_set(L: dict, alpha=0.10, B=2000, block=3, seed=0, elimination=None):
    """Convenience wrapper over `mcs` that takes a dict {model_name: array(T)} and returns (surviving_model_names,
    p_at_stop). |surviving| == 1 => the best model is point-identified; > 1 => selection is not identified.
    Note: the returned `p` is the p-value at which elimination STOPPED, not a calibrated confidence in the set; the
    headline quantity is the surviving set (its size), not `p`. See the module caveats on low power at small T.

    TWO INDEPENDENT MCS ENGINES, NOT ONE TUNED TWO WAYS (round-6 foundation-model-researcher
    review, 2026-08-27). This is this package's own native MCS -- `identify.identified()`/
    `mcs_size()` (and `report()`, which calls those) delegate to `arch.bootstrap.MCS` instead, a
    genuinely different implementation kept deliberately separate as an independent cross-check.
    Default bootstrap counts differ on purpose (`B=2000` here vs. `reps=500` there) -- they agree
    once B/reps are matched explicitly. Don't compare their un-matched defaults on the same panel
    and read a difference as a disagreement about the data; pass matching B=/reps= to each if you
    need the same verdict from both.

    Accepts a `LossPanel` directly (FIXED 2026-09-07, round-4 8-lens PyPI-preflight audit): used to
    raise `TypeError: 'LossPanel' object is not iterable` at `list(L)` below -- the same bug class
    already fixed for `identify.identified()`/`mcs_size()` and for `fragility.py`'s
    per_period_winner/condorcet_winner/condorcet_status the same day. `mcs()` itself (the raw T x K
    matrix engine this function wraps) is unaffected and unchanged -- it was never meant to accept a
    LossPanel, only this convenience wrapper is."""
    L, w = _unwrap_panel(L, None)
    # E1 (2026-12-01): the native MCS engine is unweighted. Refuse a loss_panel with NON-uniform weights
    # rather than silently drop them -- computing an unweighted MCS while the panel's pooled champion is
    # computed WITH those weights is exactly the mismatch that produced a model reported as both
    # '(champion)' and 'excluded from the MCS'. Mirrors R/mcs.R:270-277 (up$w + .weights_are_uniform);
    # a raw dict carries no weights (w is None), and uniform weights are a no-op, so both still run.
    from .prop22 import _weights_are_uniform  # local import, matching identify.py's pattern for this helper
    if w is not None and not _weights_are_uniform(np.asarray(w, float)):
        raise ValueError(
            "model_confidence_set(): this loss_panel has non-uniform weights, but the Model Confidence "
            "Set engine is unweighted -- computing it here would silently ignore the weights the panel's "
            "pooled champion is computed with. Pass panel.losses instead if you deliberately want an "
            "unweighted MCS."
        )
    models = list(L)
    if len(models) < 2:
        raise ValueError(f"model_confidence_set needs >=2 models; got {len(models)}.")
    lengths = {int(np.asarray(L[m], float).size) for m in models}
    if len(lengths) != 1:
        raise ValueError(f"all models must share the same number of periods; got lengths {sorted(lengths)}.")
    M = np.column_stack([np.asarray(L[m], float) for m in models])
    surv_idx, p = mcs(M, alpha=alpha, B=B, block=block, seed=seed, elimination=elimination)
    return [models[i] for i in surv_idx], p
