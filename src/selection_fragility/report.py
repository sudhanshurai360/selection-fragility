"""selection_fragility.report — the one-screen report.

Prose lives HERE, never in the returned data structure (prior art: `sensemakr` puts interpretation
only in `print()`; `deepchecks` separates a `Check` that measures from a `Condition` the user writes
at their own call site). No "fragile"/"screen" verdict language anywhere -- that whole design was
retired (§1 of the design doc), not reworded."""
import datetime
import warnings

import numpy as np
from ._exact import _scale_weights, _xsum, _xwmean
from .fragility import (pooled_winner, decision_breakdown, _r_echo,
                        _require_whole, _I32_MAX)
from .identify import _run_mcs, _validate_alpha
from .resolution import resolution_report, mcb_bound
from .prop22 import prop22_certifies, _weights_are_uniform
from .pivot import concentration_share, pivot_agreement
def _has_control_char(s):
    """C5 (R/Python parity): R's .has_control_char -- any C0 control char or DEL, so a model name or
    label cannot inject a fake report line via an embedded newline / ANSI escape."""
    return any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in str(s))
_R_NAMED_ESCAPE = {"\\": "\\\\", "'": "\\'", "\a": "\\a", "\b": "\\b", "\f": "\\f",
                   "\n": "\\n", "\r": "\\r", "\t": "\\t", "\v": "\\v"}
def _r_encode_string(s):
    """C5 (R/Python parity): emulate R's encodeString(x, quote="'") byte-for-byte -- single-quote the
    string, use R's NAMED C escapes (\\a \\b \\f \\n \\r \\t \\v), escape backslash and the embedded
    single quote, and render any other control char (C0 or DEL) as a 3-digit OCTAL escape (R's choice,
    not Python repr()'s \\xHH). Printable chars pass through. Used wherever R applies encodeString:
    control-char or colliding model names (LEADERBOARD) and labels (PIVOT)."""
    out = []
    for ch in str(s):
        if ch in _R_NAMED_ESCAPE:
            out.append(_R_NAMED_ESCAPE[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7f:
            out.append("\\%03o" % ord(ch))
        else:
            out.append(ch)
    return "'" + "".join(out) + "'"
def _escape_control(s):
    """C5: R's .escape_control_chars -- encodeString only when a control char is present, else as-is."""
    return _r_encode_string(s) if _has_control_char(s) else str(s)
def _label_format(labels):
    """C6 (R/Python parity): R's .label_format -- choose a strftime format from the labels' own
    granularity (daily labels get full %Y-%m-%d, not just %Y-%m). Returns None for non-datetime labels
    (ints/strings, which format as themselves)."""
    dt = [l for l in labels if hasattr(l, "strftime")]
    if not dt:
        return None
    try:
        if any(l.strftime("%H:%M:%S") != "00:00:00" for l in dt):
            return "%Y-%m-%d %H:%M"
        return "%Y-%m" if len({l.strftime("%d") for l in dt}) <= 1 else "%Y-%m-%d"
    except Exception:
        return None
def _fmt_label(lbl, fmt=None):
    if hasattr(lbl, "strftime"):
        try:
            return lbl.strftime(fmt or "%Y-%m")
        except Exception:
            return str(lbl)
    return str(lbl)
def _disambiguate_labels(labels_subset, fmt=None):
    """Format a list of period labels for display, the same way _fmt_label does, EXCEPT any labels
    that collide after its "%Y-%m" truncation get a finer "%Y-%m-%d" label instead (or, if that still
    collides, an index suffix). FIXED 2026-08-26 (round-2 review, "does it deliver on its promises"
    lens): PIVOT's "periods responsible" list used bare _fmt_label on every removed period, so two
    genuinely distinct periods landing in the same month printed as an indistinguishable duplicate,
    e.g. `k*=2 of 5 periods (2020-04, 2020-04)` -- reproduced directly. Only labels that actually
    collide in THIS call's own set are expanded; a report with no collision looks exactly as before."""
    base = [_fmt_label(l, fmt) for l in labels_subset]
    if len(set(base)) == len(base):
        return base
    # E/parity (2026-12-01): R's .disambiguate_labels uses a time-aware finer format --
    # "%Y-%m-%d %H:%M:%S" for POSIXt labels that carry a time, else "%Y-%m-%d" -- so intraday labels
    # disambiguate to the second rather than collapsing to the date. Match that.
    # Gate the finer format on TYPE, not value, to match R's .disambiguate_labels
    # (`inherits(labels_subset, "POSIXt") -> "%Y-%m-%d %H:%M:%S"`): a datetime label (incl. a midnight
    # one) disambiguates to the second, a plain date to the day. (_label_format/C6 stays value-based --
    # that one matches R's .label_format, which does use a value check.) Found by the 8-agent review.
    _finer_fmt = ("%Y-%m-%d %H:%M:%S"
                  if any(isinstance(l, datetime.datetime) for l in labels_subset) else "%Y-%m-%d")
    finer = []
    for lbl, txt in zip(labels_subset, base):
        if hasattr(lbl, "strftime"):
            try:
                finer.append(lbl.strftime(_finer_fmt))
                continue
            except Exception:
                pass
        finer.append(txt)
    if len(set(finer)) == len(finer):
        return finer
    seen = {}
    out = []
    for txt in finer:
        seen[txt] = seen.get(txt, 0) + 1
        out.append(txt if finer.count(txt) == 1 else f"{txt} (#{seen[txt]})")
    return out
def _fmt_pct(x):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x * 100:.1f}%"
def _strict_win_counts(L):
    models = sorted(L)
    M = np.vstack([np.asarray(L[m], float) for m in models])
    pmin = M.min(axis=0)
    is_min = (M == pmin[None, :])
    unique_min = is_min & (is_min.sum(axis=0) == 1)
    wins = unique_min.sum(axis=1)
    return {models[i]: int(wins[i]) for i in range(len(models))}
def _prop22_certificate_text(L, w, champ, k, opp, T, disp):
    """The PIVOT certificate line (H1, parity/PARITY.md section 8.6). `k, opp` are the printed weighted
    `decision_breakdown(L, w, a=champ)` result and `disp` the report's name display mapping. Returns
    (text, certificate) with certificate True/False/None. The same helper exists in R
    (`.prop22_certificate_text`); the texts are identical in both languages."""
    if w is not None and not _weights_are_uniform(w):
        return "no constraint from Proposition 2.2 (panel has non-uniform weights)", None
    ku, ru, _ = decision_breakdown(L, a=champ)            # equal weights: what Prop 2.2 is proved for
    if ku == 0:
        return (f"no constraint from Proposition 2.2 (with equal weights, {disp[champ]} does not lead "
                f"{disp[ru]}: k*=0)"), None
    cert = prop22_certifies(ku, T=T)
    if cert is True:
        text = "certifies non-significance at the 5% level (Prop. 2.2, no simulation)"
    elif cert is False:
        text = "does not certify non-significance at the 5% level"
    else:
        text = "no constraint from Proposition 2.2 at this k*"
    if ku == k and ru == opp:
        return text, cert
    return f"for the equal-weights statistic, {disp[champ]} vs {disp[ru]} has k*={ku}: {text}", cert


def report(panel, alpha=0.10, full=False, seed=0):
    """One-screen summary of a LossPanel: VERDICT (identification), LEADERBOARD (mean loss / in-MCS /
    periods won), RESOLUTION (observed edge vs MDE, MCB bound), PIVOT (k*, named periods or largest
    contributor, a Proposition 2.2 certificate computed on the equal-weights decision for the printed
    champion, concentration_share, pivot_agreement). `full=True` is accepted for forward
    compatibility with a future expanded view; the default view is intentionally the compact one.

    First parameter is named `panel`, not `L` (NOTED 2026-09-10, round-6 stress-review,
    api_consistency lens): every other public function names its first parameter `L` and accepts a
    raw {model: array} dict OR a LossPanel; report() specifically REQUIRES a LossPanel (it reads
    `.weights`/`.labels` directly), so `panel` names that requirement rather than implying a raw
    dict would also work. Deliberate, not an oversight -- kept as `panel` rather than renamed to
    avoid a breaking change to the v1.0.0 API for anyone calling `report(panel=...)` by keyword.

    COST SCALES STEEPLY WITH MODEL COUNT (K) -- documented 2026-09-07, round-4 8-lens PyPI-preflight
    audit. The underlying `arch.bootstrap.MCS` elimination is the dominant cost; measured directly on
    this package's own report(): ~1s at K=100, ~3s at K=200, potentially minutes at K=500+.
    `LossPanel.from_losses`/`from_forecasts` already warn once, at construction time, when K exceeds
    ~100 -- see that warning for the up-to-date measured numbers rather than trusting this docstring
    to stay current.

    CORRECTED 2026-09-10 (round-6 stress-review, scale_stress lens): this docstring used to add
    "(T scales fine even to T=5000)" -- FALSE for a panel that reaches a RESOLVED/identified verdict
    and contains at least one decisively-separated model pair (an everyday shape, not a contrived
    edge case): report()'s PIVOT section then runs `pivot_agreement`'s 200-subsample loop, each
    subsample calling `decision_breakdown` -> `breakdown_number`'s O(T) pure-Python greedy loop, once
    per opponent. Measured directly: fixed K=20 (10 competitive models + 10 with an ordinary +4.0
    mean offset), report() cost was non-monotonic/threshold-like as the panel crossed into
    "resolved" -- T=15000 (not yet resolved): 0.43s; T=20000 (now resolved): 10.8-16.1s; T=50000:
    27-29s -- with ZERO warning at any point (K=20 is well under the K>100 threshold above). This is
    precisely the regime a user hits once they have enough data for a real answer, the opposite of
    when the docs promised safety. The K-only cost claim above remains accurate for its own
    benchmark (a panel NOT yet resolved, or with no decisive pair); it is not a bound on cost for a
    resolved panel at large T.

    `seed` ADDED 2026-11-17 (6-reviewer adversarial pass): VERDICT/`fragility_read` run a
    bootstrap-based MCS, and this was previously silently pinned to seed=0 with no way for a
    caller to know how seed-sensitive their one-screen verdict was on a borderline panel (see
    `mcs.py`'s README "Adversarial use" section for a quantified example: identification can swing
    ~37-42 percentage points across seed=1..300 on one borderline panel). Pass a few different
    seeds yourself near a borderline alpha if this matters for your use case."""
    # FIXED 2026-09-02 (10-agent code-review pass, CONFIRMED GAP): report() used to access
    # panel.losses/.labels directly with no type check, so a raw dict (the Core API's fragility()/
    # model_confidence_set() input shape, and what examples/quickstart.py itself teaches) raised a
    # bare AttributeError instead of a clear message. Every sibling raw-array-tier entry point
    # (pooled_winner, decision_breakdown, winner_stability, fragility()) already accepts a
    # LossPanel via _unwrap_panel() -- this is the OPPOSITE direction (report() REQUIRES a
    # LossPanel, since it uses panel-only fields like .labels), so the fix is a clear rejection,
    # not an unwrap. report() is the README's own "recommended entry point" -- the single most
    # plausible mistake for a user coming from the Core API or migrating between entry points.
    if not (hasattr(panel, "losses") and hasattr(panel, "labels") and hasattr(panel, "weights")):
        raise TypeError(
            f"report() expects a LossPanel, got {type(panel).__name__}. Build one first with "
            f"LossPanel.from_losses(...) or LossPanel.from_forecasts(...)."
        )
    # PARITY (2026-11-25): R validates seed at report()'s entry and refuses a string/length!=1-vector/
    # negative/overflow seed with "report(): seed must be a single non-negative integer; got <x>."
    # up front -- it does NOT let report()'s own MCS try/except swallow it into an "undetermined"
    # verdict (which is reserved for a legitimately-failing panel, not a bad seed). Validate here so a
    # bad seed gives R's worded refusal, not a silently-degraded read. A whole float/numpy-int coerces
    # and runs; a non-whole seed refuses: E19 whole-number contract, now closed bilingually.
    _si = _require_whole(seed, "seed", "report(): ")
    if _si < 0 or _si > _I32_MAX:
        raise ValueError(f"report(): seed must be a single non-negative integer; got {_r_echo(seed)}.")
    seed = _si
    # C-j (2026-11-25): hoist the alpha range-check BEFORE the MCS try/except below. An out-of-range/NaN
    # alpha was otherwise swallowed by that broad `except ValueError` (which exists only for the
    # non-uniform-weight MCS refusal) into a bogus "undetermined" VERDICT -- a real malformed --alpha
    # still exited 0 under --exit-code. Validating here makes it REFUSE with R's "alpha must be ..."
    # message (contract E11), mirroring the pattern already in compare.py/mcs.py. Message is byte-
    # identical to R (cases.json c02330): "alpha must be strictly between 0 and 1 ...; got <alpha>."
    _validate_alpha(alpha)
    L = panel.losses
    w = panel.weights
    labels = panel.labels
    models = list(L)
    K = len(models)
    T = len(labels)
    # FIXED 2026-08-26 (independent ML-engineer review): report() used to call identified()/
    # mcs_size()/_run_mcs() with no `w=`, silently computing MCS membership on the UNWEIGHTED panel
    # while the LEADERBOARD means just below use the panel's real weights -- exactly the
    # "champion marked both in-MCS and excluded" inconsistency resolution_report() already refuses
    # to reproduce internally (see identify._validate_mcs_weights). Passing `w=w` here makes VERDICT
    # consistent with LEADERBOARD, and surfaces the same clean refusal `resolution_report` gives
    # for genuinely non-uniform weights -- caught below and reported honestly rather than letting
    # report() crash uncaught partway through (previously: VERDICT/LEADERBOARD rendered on stale
    # unweighted MCS stats, then RESOLUTION crashed with an uncaught ValueError).
    # DEDUPED 2026-09-07 (round-4 8-lens PyPI-preflight audit, CONFIRMED HIGH): this used to call
    # identified(), mcs_size(), AND _run_mcs() separately -- three independent calls with identical
    # arguments, each re-running the same arch bootstrap MCS computation from scratch (on top of a
    # FOURTH, inside resolution_report() below, which is left as-is -- see its own docstring for why
    # that one is harder to dedupe safely without changing a public function's signature). Measured:
    # report() at K=200 models took ~9.3s and the MCS computation alone accounted for the overwhelming
    # majority of it via cProfile. identified()/mcs_size() are both trivial wrappers around
    # _run_mcs()'s own result (identified = len(survivors)==1, msize = len(survivors)), so calling
    # _run_mcs() once and deriving both from its result is a pure speedup with no behavior change --
    # verified byte-identical output on report()'s own existing golden-value test before/after.
    # WARNING DE-DUPLICATION (R/Python parity, 2026-12-01 10-agent review, BUG 2): report() hits the MCS
    # engine TWICE -- directly via _run_mcs here and again inside resolution_report() below (which calls
    # _identified -> _run_mcs). Any warning those calls emit (the small-T/large-K caveats, the block-shrink
    # notice) would therefore fire TWICE. R's report() (R/report.R) wraps BOTH calls in
    # withCallingHandlers(warning=.collect_warning) and then re-signals `unique(warn_msgs)` -- i.e. each
    # DISTINCT warning exactly once. Mirror that here: capture the warnings from those two calls only
    # (later report-building code's warnings pass through untouched, exactly as in R), then re-emit the
    # de-duplicated set once, preserving first-seen order. _run_mcs's own warning text is identical across
    # the two calls, so the duplicate collapses; resolution_report's own D3 weight-volatility warning is
    # distinct and survives once.
    _mcs_warnings = []
    mcs_error = None
    with warnings.catch_warnings(record=True) as _w_mcs:
        warnings.simplefilter("always")
        try:
            m = _run_mcs(L, alpha=alpha, w=w, seed=seed)
            survivors = set(m.included)
            msize = len(survivors)
            ident = bool(msize == 1)
        except ValueError as e:
            ident = msize = None
            survivors = set()
            mcs_error = str(e)
    _mcs_warnings.extend(_w_mcs)
    _u = _scale_weights(w)   # S2 (parity/PARITY.md 8.2): exact means on the scaled weights
    _su = _xsum(_u)
    means = {mm: _xwmean(np.asarray(L[mm], float), _u, _su) for mm in models}
    wins = _strict_win_counts(L)
    champ = pooled_winner(L, w)
    # Moved above VERDICT (round-6 fix, 2026-08-27): a reader trained on significance-testing
    # conventions (e.g. clinical/biostatistics audiences) can read "VERDICT: identified" in
    # isolation and stop before reaching RESOLUTION's power/sample-size caveat several lines below
    # -- MCS identification is a different statistic from RESOLUTION's power-based read and the two
    # CAN disagree. Computing `res` first lets VERDICT carry an inline pointer to RESOLUTION instead
    # of silently relying on the reader to keep scrolling.
    with warnings.catch_warnings(record=True) as _w_res:
        warnings.simplefilter("always")
        try:
            res = resolution_report(L, w, alpha=0.05, power=0.80, mcs_alpha=alpha, mcs_seed=seed)
        except ValueError:
            # Same non-uniform-weight MCS refusal, reached here via R2's `_identified(..., w=ww)` call
            # inside resolution_report() -- `resolved`/`observed_edge`/`mde` don't themselves need MCS,
            # but resolution_report() computes `is_identified` unconditionally before returning. Fall
            # back to the package's own existing "undetermined" contract (below) rather than duplicate
            # R1's formula here; _fmt_pct already renders NaN as "n/a".
            res = {"resolved": False, "observed_edge": np.nan, "mde": np.nan,
                   "significance_boundary": np.nan, "binding_rival": None,
                   "identified": None, "fragility_read": "undetermined"}
    _mcs_warnings.extend(_w_res)
    # Re-emit the de-duplicated MCS-path warnings once (R: `for (m in unique(warn_msgs)) warning(m)`).
    # First-seen order across the two calls is preserved; dedupe on the rendered message text.
    _seen_warn = set()
    for _wm in _mcs_warnings:
        _msg = str(_wm.message)
        if _msg not in _seen_warn:
            _seen_warn.add(_msg)
            warnings.warn(_msg, _wm.category, stacklevel=2)
    lines = []
    if mcs_error is None:
        lines.append(f"VERDICT: {'identified' if ident else 'not identified'} (MCS size {msize} of {K})")
        if not res.get("resolved", False):
            lines.append("  (see RESOLUTION below -- identification alone does not mean the edge is")
            lines.append("   powered at this sample size)")
        elif not ident:
            # PARITY 2026-12-01: R report() carried this resolved-but-not-identified sub-note; Python
            # lacked it (byte-identical report text is the contract). Fires when the edge IS powered
            # but the MCS is still a tie -- VERDICT and RESOLUTION legitimately disagree.
            lines.append("  (see RESOLUTION below -- a powered edge over the binding rival alone does")
            lines.append("   not mean the MCS bootstrap can rule out every other model; VERDICT and")
            lines.append("   RESOLUTION answer different questions and can legitimately disagree)")
    else:
        lines.append(f"VERDICT: not available for this panel -- {mcs_error}")
    lines.append("")
    lines.append("LEADERBOARD")
    ordered = sorted(models, key=lambda x: means[x])
    # FIXED 2026-09-09 (round-5 stress-review, edge_case_fuzz lens): two model names differing only
    # in whitespace (e.g. 'ar1' vs 'ar1 ') pass LossPanel's exact-string duplicate check as
    # legitimately distinct models, but `f"{mm:<15}"` left-justify padding absorbs the difference,
    # so both LEADERBOARD rows printed under a byte-identical label with no way for a reader to tell
    # which line is which -- reproduced directly. Same "distinct data prints as an indistinguishable
    # duplicate" bug class already fixed for PIVOT's period labels (_disambiguate_labels, above);
    # extended here to model names, using repr() for just the colliding names so a non-colliding
    # report's output is byte-identical to before this fix.
    padded = {m: f"{m:<15}" for m in ordered}
    collisions = {m for m in ordered if list(padded.values()).count(padded[m]) > 1}
    # C5 (R/Python parity): escape a model name that COLLIDES after padding OR contains a control
    # char (R: `ordered %in% collisions | has_control_char`), so a name like "evil\nVERDICT: FAKE"
    # cannot inject a fake report line. (_r_encode_string mirrors R's encodeString for both cases.)
    disp = {m: (_r_encode_string(m) if (m in collisions or _has_control_char(m)) else m) for m in ordered}
    for mm in ordered:
        flag = "n/a" if mcs_error is not None else ("in MCS" if mm in survivors else "excluded")
        marker = " (champion)" if mm == champ else ""
        lines.append(f"  {disp[mm]:<15} mean={means[mm]:.4f}  {flag:<9}  periods won={wins[mm]}{marker}")
    lines.append("")
    lines.append("RESOLUTION")
    edge_txt = f"observed edge {_fmt_pct(res['observed_edge'])} vs MDE@80% power {_fmt_pct(res['mde'])}"
    if res["resolved"] and res["observed_edge"] is not None and np.isfinite(res["observed_edge"]) and res["observed_edge"] <= 0:
        # FIXED 2026-08-26 (independent ML-engineer review): on an exact tie (e.g. byte-identical
        # models) the champion is arbitrary, the observed edge is exactly 0, and the same-sample SE
        # is also exactly 0, so R1's `observed_edge >= significance_boundary` is trivially satisfied
        # and `resolved` comes out True -- mathematically defensible (the true edge IS resolved to
        # be exactly zero) but printed next to a named "(champion)" it reads as "we found a real
        # winner," which is the opposite of what a 0% edge means. State the tie explicitly instead
        # of the bare "-- resolved".
        lines.append(f"  {edge_txt} -- resolved: no edge exists (the champion ties its binding rival exactly)")
    elif res["resolved"]:
        lines.append(f"  {edge_txt} -- resolved")
    else:
        lines.append(f"  {edge_txt} -- cannot determine at this sample size")
    try:
        bound = mcb_bound(L, w)
        # FIXED 2026-08-26 (independent ML-engineer review): this text still said "...may be up to
        # X% WORSE than the binding rival" after resolution.py's own mcb_bound() docstring was
        # corrected on 2026-08-17 to say the opposite -- `bound = point + t_crit*SE` is by
        # construction >= the observed (positive) edge, so it is an upper bound on how much
        # BETTER/bigger the champion's true edge could be, never a bound on how much worse the
        # champion could be. Verified against the package's own worked example (edge=6.8%,
        # bound=44.8%, only sensible as "at least this good"). Math unchanged; wording corrected
        # to match what resolution.py's docstring already says was the fix, but was never applied
        # here -- CHANGELOG.md documents this as fixed; the shipped string still said "worse".
        # R1/R2 GATE ADDED 2026-12-01 (pre-release claim-fidelity review, CONFIRMED): mcb_bound is a
        # one-sided UPPER confidence bound (point + t_crit*SE). Printed bare next to a "cannot determine"
        # / "not identified" verdict it reads as "a real, maybe-large edge exists" -- the exact misread
        # the rest of this report works to prevent (PIVOT's interpretive layer is already withheld when
        # the fragility read is undetermined). When the edge is NOT resolved, frame it as an upper limit
        # only and say plainly it does not establish that any edge exists. Mirrored in R (report.R).
        if res["resolved"]:
            lines.append(f"  MCB bound: the champion's true edge over the binding rival may be as large "
                         f"as {_fmt_pct(bound)}, at 95% confidence")
        else:
            lines.append(f"  MCB bound: the champion's true edge over the binding rival is at most "
                         f"{_fmt_pct(bound)} (one-sided 95% upper bound) -- an upper limit only; it does "
                         f"NOT establish that a real edge exists (see VERDICT/RESOLUTION above).")
    except ValueError as e:
        lines.append(f"  MCB bound: not available -- {e}")
    # C2 (R/Python parity, 2026-12-01): always-printed autocorrelation disclosure. Byte-identical to
    # R's report.R -- uniform-weight panels get no other runtime signal of autocorrelation, and a
    # lag-1 ACF check would fire on noise at typical T. The "?resolution_report" reference matches R
    # verbatim (R is source of truth for the report text).
    lines.append("  (RESOLUTION assumes no autocorrelation in the per-period loss differential;")
    lines.append("   see ?resolution_report's Assumption section -- this is NOT checked at runtime)")
    lines.append("")
    lines.append("PIVOT")
    k, opp, removed = decision_breakdown(L, w, a=champ)
    label_fmt = _label_format(labels)   # C6 (parity): daily labels -> %Y-%m-%d, monthly -> %Y-%m
    if k == 0 or opp is None:
        lines.append("  k*=0 -- no strict pooled winner (an exact or effective tie); nothing is pivotal")
    else:
        # WHICH periods are responsible is a DETERMINISTIC FACT about the data (same tier as k* itself
        # -- decision_breakdown's `removed` list, not an interpretation of it), so it is always shown,
        # R1/R2 or not. Only built once and reused in both branches below.
        if k <= 5:
            # FIXED 2026-09-02 (10-agent code-review pass, CONFIRMED UX GAP): `removed` comes back
            # from decision_breakdown() in greedy-removal (largest-contribution-first) order, not
            # period order -- with real date/year labels that reads as a typo (e.g. "2018, 2017,
            # 2019, 2020, 2021"). Periods are stored chronologically by panel index (the same
            # assumption `top_i`/_fmt_label rely on elsewhere in this function), so sorting the
            # removed indices restores chronological display without touching which periods are
            # reported responsible or k* itself.
            resp = ", ".join(_escape_control(x) for x in
                             _disambiguate_labels([labels[i] for i in sorted(removed)], fmt=label_fmt))
            period_txt = f"k*={k} of {T} periods ({resp})"
        else:
            la = np.asarray(L[champ], float)
            lb = np.asarray(L[opp], float)
            c = _u * (lb - la)   # H2 (parity/PARITY.md 8.7.2): the largest-contributor vector uses the scaled weights
            top_i = int(np.argmax(c))
            period_txt = (f"k*={k} of {T} periods (largest single contributor: "
                          f"{_escape_control(_fmt_label(labels[top_i], fmt=label_fmt))})")
        if res["fragility_read"] == "undetermined":
            # R1/R2 REFUSAL, FIXED 2026-08-16 (independent review): this branch used to skip straight
            # to the confident Prop-2.2/concentration_share/pivot_agreement INTERPRETATION regardless
            # of identification or resolution status. Verified directly on every non-identified cell
            # in the real 26-cell panel: the report simultaneously printed "cannot determine at this
            # sample size" in RESOLUTION and a confident "certifies non-significance at the 5% level"
            # in PIVOT for the SAME undetermined decision (see
            # tests/test_stage6_report.py::test_pivot_never_contradicts_resolution_on_undetermined_cases
            # for the gated regression check, not a specific count here that could drift as the real
            # panel's identification status shifts) -- exactly the R2 violation
            # This package's own R1/R2 discipline states in words ("any fragility-adjacent read
            # must refuse... never a number dressed as a verdict"). What's withheld here is the
            # INTERPRETIVE layer (the Prop 2.2 certification claim, concentration_share,
            # pivot_agreement) -- all three answer "is this pivot real/trustworthy", which is exactly
            # what "fragility-adjacent read" means; the period_txt fact above is not. An earlier
            # version of this fix also withheld period_txt, which broke
            # test_small_kstar_lists_named_periods -- caught by running the fix against the suite
            # before trusting it. Reuses resolution_report's own combined R1+R2 flag rather than
            # re-deriving it, so the two sections can never disagree again.
            if mcs_error is not None:
                reason = "MCS unavailable for this panel (see VERDICT above)"
            elif not ident:
                reason = "not identified (MCS size > 1)"
            else:
                reason = "observed edge below MDE at this sample size"
            lines.append(f"  {period_txt} -- fragility read UNDETERMINED ({reason}); see "
                         f"VERDICT/RESOLUTION above before treating this as evidence either way")
        else:
            # H1 (parity/PARITY.md 8.6): Prop 2.2 is proved for the UNWEIGHTED k*, so the certificate is
            # computed by one helper on the equal-weights decision for the printed champion, and names
            # that decision whenever it differs from the printed (weighted) k* and rival.
            cert_txt, cert = _prop22_certificate_text(L, w, champ, k, opp, T, disp)
            lines.append(f"  {period_txt} -- {cert_txt}")
            if cert:
                # C3 (R/Python parity, 2026-12-01): RESOLUTION (sample variance, one-sided t) and Prop
                # 2.2 (population variance, two-sided z) are different tests and can disagree on the same
                # pair -- disclose that this is not a contradiction. Byte-identical to R's report.R.
                lines.append('    (not a contradiction -- RESOLUTION\'s "resolved" and this certificate use '
                             'different variance conventions and critical values; see ?prop22_certifies)')
            cs = concentration_share(L, w)
            pa = pivot_agreement(L, w, seed=seed)   # C4 (parity): thread the report's own seed (was hardcoded 0)
            lines.append(f"  concentration_share: {_fmt_pct(cs)} of the margin comes from the single "
                         f"largest-contribution period")
            if pa is not None:
                lines.append(f"  pivot_agreement: {_fmt_pct(pa)} of subsamples name the same pivotal period")
    return "\n".join(lines)
