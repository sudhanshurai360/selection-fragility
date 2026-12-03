"""Reduction scanner (parity/PARITY.md 8.7.5, "Reduction scanner"; 8.1 "Banned built-ins"; 8.2 sites).

Starting from every export registered in parity/tools/sites.json with py = true (skipping entries flagged
`unchanged`, stopping at phase-4 code), this test walks the package's call graph with `ast` and fails on any
float reduction, scan or matrix product that is not an exact primitive, a core, or an exemption listed below
by its exact `ast.unparse` text. The exemption and allow lists ARE the documentation: read them to see every
reduction the package performs outside S, and why it is exact.

How a call is resolved, inside a scanned function `f` (nested defs and lambdas are scanned as part of `f`):
- `name(...)`: a def nested in `f` (scanned in place); a name imported inside `f` or at module level (a
  package function becomes an edge of the graph, an external one is checked against the lists); a
  module-level def of the same module (an edge); a builtin (checked against the lists). Any other name is a
  local or module-level variable: a call through a variable, which fails.
- `a.b.c(...)` rooted at an imported module or name (`np.add.reduce`, `math.fsum`, `tdist.ppf`): the
  qualified external name is checked against the lists.
- `obj.m(...)` on any other object (`x.sum()`, `rng.integers(...)`, `"".join(...)`): a method call; `m` must not
  be banned and must be on METHOD_ALLOW.
- any other callee (`fs[0](x)`, `f()(x)`, `(lambda: 0)()`): fails.
Also failing: `@`, every `**` (ast cannot tell float from integer powers), `getattr` with a non-literal name,
dunder calls, ufunc `.at` / `.outer` / `.reduce` / `.accumulate` / `.reduceat`, references to banned names
even when not called (`map(np.mean, ...)`), and `x += ...` / `x = x + ...` / `x[i] = x[i] + ...` inside a loop
(or `acc := acc + x` in a comprehension).
A package function passed as a value (`map(_f, xs)`, `key=_f`) is followed like a call.
Every finding not listed in EXEMPT fails, and every EXEMPT entry must still match something (no stale entries).

Known blind spots (documented, not silently accepted): the type of a method's receiver is not known, so a
method on METHOD_ALLOW is allowed on any object (a pandas `.mean` is banned by name, but a package object's
method with an allowed name would not be followed); package classes are not scanned (only those named in
PACKAGE_CLASSES may be constructed); module-level statements of reached modules are scanned, but values a
caller passes in from outside the package are not.
"""
import ast
import builtins
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.path.join(HERE, "..", "parity", "tools", "sites.json")
PKG = "selection_fragility"
pytestmark = pytest.mark.skipif(not os.path.exists(REGISTRY), reason="parity tools not present")


def _package_dir():
    src = os.path.join(HERE, "..", "src", PKG)
    if os.path.isdir(src):
        return os.path.abspath(src)
    import selection_fragility  # noqa: PLC0415  (installed layout)
    return os.path.dirname(os.path.abspath(selection_fragility.__file__))


# ------------------------------------------------------------------------------------------------------------
# Where the walk stops (8.2 "Not changed": the bootstrap and MCS engine are phase 4). Qualified as module:func.
PHASE4_STOP = {
    "identify:identified": "phase 4 (MCS)",
    "identify:mcs_size": "phase 4 (MCS)",
    "identify:_run_mcs": "phase 4 (MCS engine; arch's MCS)",
    "mcs:mcs": "phase 4 (MCS)",
    "mcs:model_confidence_set": "phase 4 (MCS)",
    "fragility:exchangeable_benchmark": "phase 4 (percentiles of a simulated null)",
}

# Package classes that may be constructed; they are not scanned (sites.json flags them unchanged, or they
# carry no arithmetic).
PACKAGE_CLASSES = {
    "panel:LossPanel": "sites.json: unchanged",
    "compare:ChangeReport": "sites.json: unchanged",
    "_exact:SelectionFragilityInternalError": "exception class",
}

# ------------------------------------------------------------------------------------------------------------
# Banned (8.1's list, widened to every float reduction, scan or matrix product NumPy, math, statistics,
# functools and the builtins offer). Matched on the LAST component of a qualified external name, and on the
# name of any method call. Banned beats allowed; only EXEMPT beats banned.
BANNED_LAST = {
    "sum", "nansum", "mean", "nanmean", "average", "var", "nanvar", "std", "nanstd", "median", "nanmedian",
    "dot", "vdot", "inner", "outer", "matmul", "tensordot", "einsum", "cumsum", "nancumsum", "cumprod",
    "nancumprod", "prod", "nanprod", "fsum", "fmean", "sumprod", "trapz", "trapezoid", "percentile",
    "nanpercentile", "quantile", "nanquantile", "norm", "reduce", "accumulate", "reduceat", "at",
    "cumulative_sum", "cumulative_prod", "bincount", "convolve", "correlate", "cov", "corrcoef", "pow",
    "power", "float_power", "fmean", "geometric_mean", "harmonic_mean", "pvariance", "variance", "stdev",
    "pstdev", "agg", "aggregate", "apply", "transform", "rolling", "expanding", "ewm", "describe",
}

# Every external name that a scanned function may call (qualified by where it was imported from). Kept to what
# the reached code uses today; adding a name is a reviewed change.
EXTERNAL_ALLOW = {
    # constructors and conversions
    "builtins.bool", "builtins.float", "builtins.int", "builtins.str", "builtins.list", "builtins.set",
    "builtins.float.fromhex", "builtins.TypeError", "builtins.ValueError", "collections.deque",
    "numpy.array", "numpy.asarray", "numpy.arange", "numpy.empty", "numpy.ones", "numpy.append",
    "numpy.column_stack", "numpy.vstack", "numpy.concatenate",
    # shape and iteration
    "builtins.len", "builtins.range", "builtins.enumerate", "builtins.zip", "builtins.iter", "builtins.next",
    "numpy.size",
    # elementwise arithmetic, order statistics and rounding (no reduction over floats)
    "builtins.abs", "builtins.max", "builtins.min", "builtins.sorted", "builtins.round", "math.frexp",
    "math.sqrt", "numpy.abs", "numpy.sqrt", "numpy.maximum", "numpy.ceil", "numpy.max", "numpy.argmax",
    "numpy.argsort", "numpy.sort", "numpy.flatnonzero",
    # shape coercion (not a reduction): atleast_1d wraps a scalar/0-d bool so the E6 logical-weights
    # echo can iterate it; it never reduces losses.
    "numpy.atleast_1d",
    # predicates and conditions
    "builtins.isinstance", "builtins.hasattr", "builtins.type", "builtins.all", "builtins.any", "math.isfinite", "math.isinf",
    "math.isnan", "numpy.isfinite", "numpy.isnan", "numpy.any", "numpy.all", "numpy.allclose", "numpy.count_nonzero",
    "numpy.errstate",
    # strings
    "builtins.repr", "builtins.ord",   # ord: C5 control-char detection (not a float reduction over losses)
    # RNG and the t quantile
    "numpy.random.default_rng", "scipy.stats.t.ppf",
    # warning emission (side effect, never a numeric reduction over losses)
    "warnings.warn",
    # warning capture/de-dup machinery in report() (mirrors R's withCallingHandlers + unique(warn_msgs));
    # pure control-flow over the warnings subsystem, never a numeric reduction over losses
    "warnings.catch_warnings", "warnings.simplefilter",
}

# Methods allowed on any receiver (the receiver's type is not known to ast). Kept to what the reached code uses.
METHOD_ALLOW = {
    "astype", "copy", "tolist", "ravel", "max", "min", "bit_length",          # arrays and numbers
    "integers", "choice", "permutation",                                         # RNG
    "append", "extend", "add", "get", "items", "values", "index", "count",      # containers (list.count: ints)
    "popleft",
    "join", "strftime",                                                          # strings
}

# ------------------------------------------------------------------------------------------------------------
# Exemptions: exact `ast.unparse` text of the finding, per scanned function (module:func). Each is an exact
# computation; the reason says why.
INT_COUNT = "integer count of booleans (8.2 'Exact already')"
EXEMPT = {
    # --- D3 (R/Python parity): weight-volatility SCREENING heuristic correlation ---
    "resolution:resolution_report": {
        "np.corrcoef(ww, resid2)": "D3 (parity): Pearson r for the weight-volatility SCREENING WARNING only -- "
        "gates at r>0.2 and is displayed to 2 decimals, never a decision value over losses. R emits the same "
        "warning using the same non-exact Pearson (stats::cor), so there is nothing to make exact here.",
    },
    # --- the exact primitive S itself (8.1, 8.7.1) ---
    "_exact:_combine": {
        "math.fsum(totals)": "8.1: CPython's msum combines the exact pass totals",
    },
    "_exact:_extract": {
        "np.add.reduce(q)": "8.1: each pass's extracted q sums exactly in any order",
        "math.fsum(totals + [-beta])": "8.7.1: certified early exit, msum over the pass totals and -beta",
        "math.fsum(totals + [beta])": "8.7.1: certified early exit, msum over the pass totals and +beta",
        "p = p - q": "8.1: the extraction loop's remainder (exact: q is p's high part on sigma's grid)",
    },
    "_exact:_xsum_inner": {
        "math.fsum(x.tolist())": "8.1: Python's S below 256 elements is math.fsum on finite input",
    },
    # --- the k* search (8.1 B1): the hint only brackets the exact search ---
    "fragility:_kstar_search": {
        "np.cumsum(cs[::-1])": "8.7.5: the k* hint; every remainder used is verified by S",
    },
    # --- scalar type coercion mirroring R's as.integer() (NOT float reductions) ---
    "fragility:_r_whole": {
        "x.item()": "8.2: extracts the single value of a 0-d / 1-element array (R treats a length-1 vector as a scalar); a scalar coercion, not a reduction over floats",
        "xf.is_integer()": "8.2: whole-number test on one scalar float (mirrors R as.integer's truncation/NA); not a reduction over floats",
    },
    # --- refusal-message value echo (mirrors R's paste(format(x), collapse=", "); string formatting, NOT a reduction) ---
    "fragility:_r_echo": {
        "f.is_integer()": "8.2: whole-number test on one scalar (drops R's to-be-formatted '.0'); not a reduction over floats",
        "p.rjust(width)": "8.2: right-justifies one formatted element to the common width (mirrors R format()'s vector padding); a string op",
    },
    # --- the default block length (not a reduction; integer-rounded) ---
    "fragility:winner_stability": {
        "T ** (1 / 3)": "8.7.5: the default block length round(T ** (1 / 3))",
        "counts[_pooled_winner_core(Lb, w[idx])] += 1": INT_COUNT + ": bootstrap win tally",
    },
    # --- integer counts of booleans (8.1 'Integer counts of booleans are exempt') ---
    "fragility:per_period_winner": {
        "np.sum(M == per_period_min[None, :], axis=0)": INT_COUNT + ": models at the per-period minimum",
        "is_unique_min.sum(axis=1)": INT_COUNT + ": strict per-period wins",
    },
    "fragility:condorcet_winner": {
        "(M[a] < M[b]).sum()": INT_COUNT + ": pairwise period wins",
        "(M[b] < M[a]).sum()": INT_COUNT + ": pairwise period wins",
    },
    "fragility:condorcet_status": {
        "(M[x] < M[y]).sum()": INT_COUNT + ": pairwise period wins",
        "(M[y] < M[x]).sum()": INT_COUNT + ": pairwise period wins",
        "indeg[y] += 1": "integer in-degree (topological sort)",
        "indeg[v] -= 1": "integer in-degree (topological sort)",
        "ordered += 1": "integer counter (topological sort)",
    },
    "report:_strict_win_counts": {
        "is_min.sum(axis=0)": INT_COUNT + ": models at the per-period minimum",
        "unique_min.sum(axis=1)": INT_COUNT + ": strict per-period wins",
    },
    "compare:compare": {
        "sum(is_new)": INT_COUNT + ": newly added periods",
    },
    "compare:_churn_base_rate": {
        "changes += 1": "integer counter of winner changes",
    },
    "pivot:pivot_agreement": {
        "valid += 1": "integer counter of valid resamples",
        "agree += 1": "integer counter of agreeing resamples",
    },
    "prop22:_prop22_threshold": {
        "k += 1": "integer search over k",
    },
    "report:_disambiguate_labels": {
        "seen[txt] = seen.get(txt, 0) + 1": "integer occurrence counter of a label",
    },
}


# ------------------------------------------------------------------------------------------------------------
class Module:
    def __init__(self, name, path):
        self.name = name
        with open(path, encoding="utf-8") as fh:
            self.tree = ast.parse(fh.read(), filename=path)
        self.defs = {}      # module-level functions
        self.classes = set()
        self.imports = {}   # local name -> ("pkg", module, attr) | ("ext", qualified name)
        self.variables = set()
        for node in self.tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.defs[node.name] = node
            elif isinstance(node, ast.ClassDef):
                self.classes.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imports.update(_import_bindings(node))
            else:
                for t in ast.walk(node):
                    if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                        self.variables.add(t.id)


def _import_bindings(node):
    out = {}
    if isinstance(node, ast.Import):
        for a in node.names:
            if a.asname:
                out[a.asname] = ("ext", a.name)
            else:
                out[a.name.split(".")[0]] = ("ext", a.name.split(".")[0])
    else:
        for a in node.names:
            local = a.asname or a.name
            if node.level >= 1:  # relative: a package module (from . import m) or a package name (from .m import f)
                if node.module is None:
                    out[local] = ("pkgmod", a.name)
                else:
                    out[local] = ("pkg", node.module, a.name)
            elif node.module == PKG or (node.module or "").startswith(PKG + "."):
                rest = node.module[len(PKG) + 1:]
                out[local] = ("pkg", rest, a.name) if rest else ("pkgmod", a.name)
            else:
                out[local] = ("ext", f"{node.module}.{a.name}")
    return out


def _attr_chain(node):
    """['np', 'add', 'reduce'] for np.add.reduce; None when the root is not a Name."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return parts[::-1]
    return None


def _root_name(target):
    """'acc' for acc, acc[i] and acc.x; None for tuples and other targets."""
    while isinstance(target, (ast.Subscript, ast.Attribute)):
        target = target.value
    return target.id if isinstance(target, ast.Name) else None


def _local_names(fn):
    """Names bound inside fn (parameters, assignments, loop and comprehension targets, nested defs)."""
    names, nested, local_imports = set(), set(), {}
    for node in ast.walk(fn):
        if isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn:
            nested.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            local_imports.update(_import_bindings(node))
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names - nested - set(local_imports), nested, local_imports


class Scanner:
    def __init__(self, pkg_dir):
        self.modules = {}
        for fname in sorted(os.listdir(pkg_dir)):
            if fname.endswith(".py"):
                name = fname[:-3]
                self.modules[name] = Module(name, os.path.join(pkg_dir, fname))
        self.findings = []      # (function, kind, text)
        self.reached = []
        self.stopped = set()
        self.used_exemptions = set()

    # resolution ------------------------------------------------------------------------------------------
    def resolve_pkg(self, module, attr):
        """A package name: ('func', 'mod:f') | ('class', 'mod:C') | ('var', 'mod:x') | follow re-exports."""
        mod = self.modules.get(module)
        if mod is None:
            return ("missing", f"{module}:{attr}")
        if attr in mod.defs:
            return ("func", f"{module}:{attr}")
        if attr in mod.classes:
            return ("class", f"{module}:{attr}")
        if attr in mod.imports:
            b = mod.imports[attr]
            if b[0] == "pkg":
                return self.resolve_pkg(b[1], b[2])
            if b[0] == "pkgmod":
                return ("module", b[1])
            return ("ext", b[1])
        if attr in self.modules:
            return ("module", attr)
        return ("var", f"{module}:{attr}")

    def binding(self, mod, fn_locals, name):
        names, nested, local_imports = fn_locals
        if name in nested:
            return ("nested", name)
        if name in local_imports:
            b = local_imports[name]
        elif name in names:
            return ("local", name)
        elif name in mod.defs:
            return ("func", f"{mod.name}:{name}")
        elif name in mod.classes:
            return ("class", f"{mod.name}:{name}")
        elif name in mod.imports:
            b = mod.imports[name]
        elif name in mod.variables:
            return ("var", f"{mod.name}:{name}")
        elif hasattr(builtins, name):
            return ("ext", f"builtins.{name}")
        else:
            return ("unknown", name)
        if b[0] == "pkg":
            return self.resolve_pkg(b[1], b[2])
        if b[0] == "pkgmod":
            return ("module", b[1])
        return ("ext", b[1])

    # scanning --------------------------------------------------------------------------------------------
    def flag(self, fq, kind, node):
        text = ast.unparse(node)
        if text in EXEMPT.get(fq, {}):
            self.used_exemptions.add((fq, text))
            return
        self.findings.append((fq, kind, text, getattr(node, "lineno", 0)))

    def check_external(self, fq, qual, node, called):
        last = qual.rsplit(".", 1)[-1]
        if last in BANNED_LAST or qual in ("builtins.sum", "functools.reduce", "math.prod", "operator.matmul"):
            self.flag(fq, f"banned reduction {qual}", node)
        elif last.startswith("__"):
            self.flag(fq, f"dunder {qual}", node)
        elif called and qual not in EXTERNAL_ALLOW:
            self.flag(fq, f"external call not on EXTERNAL_ALLOW: {qual}", node)

    def resolve_callee(self, mod, fn_locals, func):
        """('edge', 'mod:f') | ('ext', qual) | ('ok', why) | ('class', 'mod:C') | ('method', name) | ('bad', why)."""
        if isinstance(func, ast.Name):
            b = self.binding(mod, fn_locals, func.id)
            if b[0] in ("func", "ext", "class"):
                return ("edge" if b[0] == "func" else b[0], b[1])
            if b[0] == "nested":
                return ("ok", "nested def")
            if b[0] == "module":
                return ("bad", f"package module {b[1]} called")
            return ("bad", f"call through a variable ({b[0]} {b[1]})")
        chain = _attr_chain(func)
        if chain is not None:
            b = self.binding(mod, fn_locals, chain[0])
            if b[0] == "ext":
                return ("ext", ".".join([b[1]] + chain[1:]))
            if b[0] == "module" and len(chain) == 2:
                r = self.resolve_pkg(b[1], chain[1])
                return ("edge", r[1]) if r[0] == "func" else (r[0], r[1])
            if b[0] == "class" and len(chain) == 2:
                return ("bad", f"class attribute call {'.'.join(chain)}")
        if isinstance(func, ast.Attribute):
            return ("method", func.attr)
        return ("bad", "call through a subscript or expression")

    def scan_function(self, fq, mod, fn):
        """Scan fn (a FunctionDef, or a module's top-level statements); return the package functions it calls."""
        fn_locals = _local_names(fn)
        edges = set()
        loops = []
        for node in ast.walk(fn):
            if isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
                loops.append(node)
            elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                loops.append(node)
        in_loop = set()
        for lp in loops:
            for inner in ast.walk(lp):
                if inner is not lp:
                    in_loop.add(id(inner))

        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id == "getattr":
                    if len(node.args) < 2 or not (isinstance(node.args[1], ast.Constant)
                                                  and isinstance(node.args[1].value, str)):
                        self.flag(fq, "getattr with a non-literal name", node)
                    elif node.args[1].value in BANNED_LAST or node.args[1].value.startswith("__"):
                        self.flag(fq, f"getattr of banned name {node.args[1].value!r}", node)
                    continue
                kind, what = self.resolve_callee(mod, fn_locals, func)
                if kind == "edge":
                    edges.add(what)
                elif kind == "ext":
                    self.check_external(fq, what, node, called=True)
                elif kind == "class":
                    if what not in PACKAGE_CLASSES:
                        self.flag(fq, f"package class not in PACKAGE_CLASSES: {what}", node)
                elif kind == "method":
                    if what in BANNED_LAST:
                        self.flag(fq, f"banned method .{what}()", node)
                    elif what.startswith("__"):
                        self.flag(fq, f"dunder call .{what}()", node)
                    elif what not in METHOD_ALLOW:
                        self.flag(fq, f"method not on METHOD_ALLOW: .{what}()", node)
                elif kind == "bad":
                    self.flag(fq, what, node)
                elif kind in ("var", "missing", "module"):
                    self.flag(fq, f"call of {kind} {what}", node)
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                self.flag(fq, "matrix product @", node)
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                self.flag(fq, "** (8.1: squares are d * d; no float pow)", node)
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Pow, ast.MatMult)):
                self.flag(fq, "**= / @=", node)
            elif isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Add, ast.Sub)) \
                    and id(node) in in_loop:
                self.flag(fq, "accumulation inside a loop", node)
            elif isinstance(node, ast.Assign) and id(node) in in_loop and len(node.targets) == 1 \
                    and _root_name(node.targets[0]) is not None and isinstance(node.value, ast.BinOp) \
                    and isinstance(node.value.op, (ast.Add, ast.Sub)) \
                    and any(isinstance(n, ast.Name) and n.id == _root_name(node.targets[0])
                            for n in ast.walk(node.value)):
                self.flag(fq, "accumulation inside a loop", node)
            elif isinstance(node, ast.NamedExpr) and id(node) in in_loop and isinstance(node.value, ast.BinOp) \
                    and isinstance(node.value.op, (ast.Add, ast.Sub)) \
                    and any(isinstance(n, ast.Name) and n.id == node.target.id for n in ast.walk(node.value)):
                self.flag(fq, "accumulation inside a comprehension (:=)", node)
            elif isinstance(node, (ast.Attribute, ast.Name)) and isinstance(node.ctx, ast.Load):
                # references to banned names that are not called (map(np.mean, ...), key=sum, ...)
                parent_call = getattr(node, "_sf_is_callee", False)
                if parent_call:
                    continue
                chain = _attr_chain(node)
                if chain is None:
                    continue
                b = self.binding(mod, fn_locals, chain[0])
                if b[0] == "ext":
                    qual = ".".join([b[1]] + chain[1:])
                    if qual.rsplit(".", 1)[-1] in BANNED_LAST or qual in ("builtins.sum", "functools.reduce"):
                        self.flag(fq, f"reference to banned {qual}", node)
                elif b[0] == "func" and len(chain) == 1:
                    edges.add(b[1])  # a package function passed as a value (map(_f, xs), key=_f): followed
                elif b[0] == "module" and len(chain) == 2:
                    r = self.resolve_pkg(b[1], chain[1])
                    if r[0] == "func":
                        edges.add(r[1])
        return edges

    def run(self, exports):
        for mod in self.modules.values():  # mark callees so bare references can be told apart
            for node in ast.walk(mod.tree):
                if isinstance(node, ast.Call):
                    f = node.func
                    while isinstance(f, ast.Attribute):
                        f._sf_is_callee = True
                        f = f.value
                    f._sf_is_callee = True
        todo, seen = list(exports), set()
        scanned_modules = set()
        while todo:
            fq = todo.pop()
            if fq in seen:
                continue
            seen.add(fq)
            if fq in PHASE4_STOP:
                self.stopped.add(fq)
                continue
            mname, fname = fq.split(":")
            mod = self.modules[mname]
            if mname not in scanned_modules:
                scanned_modules.add(mname)
                top = ast.Module(body=[n for n in mod.tree.body if not isinstance(
                    n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))],
                    type_ignores=[])
                self.scan_function(f"{mname}:<module>", mod, top)
            self.reached.append(fq)
            todo.extend(self.scan_function(fq, mod, mod.defs[fname]))


def _exports():
    with open(REGISTRY, encoding="utf-8") as fh:
        functions = json.load(fh)["functions"]
    return {name: e for name, e in functions.items() if e["py"]}


@pytest.fixture(scope="module")
def scan():
    scanner = Scanner(_package_dir())
    starts, skipped = [], []
    for name, entry in sorted(_exports().items()):
        if entry["unchanged"]:
            skipped.append(name)
            continue
        kind, fq = scanner.resolve_pkg("__init__", name)
        assert kind == "func", f"export {name} does not resolve to a package function ({kind} {fq})"
        if entry["phase4"]:
            assert fq in PHASE4_STOP, f"phase-4 export {name} ({fq}) is missing from PHASE4_STOP"
        starts.append(fq)
    scanner.run(starts)
    scanner.skipped = skipped
    return scanner


def test_no_unexempted_reduction_reachable_from_the_exports(scan):
    lines = [f"  {fq} line {ln}: {kind}\n      ast.unparse: {text}" for fq, kind, text, ln in sorted(set(scan.findings))]
    assert not lines, (
        f"{len(lines)} float reduction(s) or unlisted call(s) outside the exact primitives "
        f"(PARITY.md 8.1, 8.7.5), in {len(scan.reached)} reached functions:\n" + "\n".join(lines)
        + "\nUse the exact primitives (_xsum, _xmean, _xwmean, _xvar, _xmedian), or, for an exact call, add its "
          "ast.unparse text with a reason to EXEMPT (or the name to an allow list) in this file.")


def test_every_exemption_still_matches(scan):
    listed = {(fq, text) for fq, d in EXEMPT.items() for text in d}
    stale = sorted(listed - scan.used_exemptions)
    assert not stale, "EXEMPT entries that no longer match any reached code (remove them):\n" + "\n".join(
        f"  {fq}: {text}" for fq, text in stale)


def test_walk_reaches_the_primitives_and_cores(scan):
    must = {
        "_exact:_xsum", "_exact:_xmean", "_exact:_xwmean", "_exact:_xvar", "_exact:_xmedian",
        "_exact:_scale_weights", "_exact:_frexp_e", "_exact:_ceil_log2", "_exact:_p2",
        "fragility:_pooled_winner_core", "fragility:_breakdown_number_core", "fragility:_decision_breakdown_core",
        "fragility:_kstar_search", "fragility:_kstar_from", "pivot:_champ_opp_contributions_core",
        "fragility:_eff_count",
    }
    missing = sorted(must - set(scan.reached))
    assert not missing, f"the walk from the exports no longer reaches: {missing} (resolution broken?)"
    assert scan.stopped, "no phase-4 stop was reached"
    print(f"\nreduction scanner: {len(scan.reached)} functions reached; stopped at {sorted(scan.stopped)}; "
          f"not scanned (unchanged): {scan.skipped}")
