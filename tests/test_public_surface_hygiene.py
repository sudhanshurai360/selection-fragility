"""Public-surface hygiene guard.

No internal development-process notes, unpublished-paper internal-structure pointers, internal
paper-repo filenames, private contact info, or AI-tooling traces may ship in any PUBLIC-FACING
text: the package's own docstrings and comments (shown by ``help()`` and in the generated API
reference, and readable in the source), or the README / CHANGELOG / EVALUATION_CARD / CITATION
that render on the PyPI project page and GitHub.

This locks in the 2.0.2 documentation-hygiene cleanup so the same class of content cannot
silently reappear in a future release. It scans the shipped first-party source (not the vendored
``arch`` subtree, which is third-party) and the public meta files. It deliberately does NOT scan
``tests/`` (test provenance comments are maintainer-facing and not shipped in the wheel).

The patterns are high-signal by design: they match the specific leak shapes removed in the 2.0.x
cleanup, not ordinary prose, real scholarly citations, per-version release dates, or the
legitimate "please cite the accompanying paper" invitation.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "src" / "selection_fragility"
META = ("README.md", "CHANGELOG.md", "EVALUATION_CARD.md", "CITATION.cff")

PATTERNS = [
    (re.compile(r"round-\d"), "internal review-round marker"),
    (re.compile(r"\d+-(?:agent|reviewer|lens|persona)\b"), "internal review-pass marker"),
    (re.compile(r"stress-review|holistic review|adversarial pass|preflight audit|convergence pass"),
     "internal review-process phrase"),
    (re.compile(r"\b(?:FIXED|CORRECTED|ADDED|NOTED|AUDITED|WIDENED|HOISTED|EXTRACTED)\s+20\d\d-\d\d-\d\d"),
     "dated dev-process marker"),
    (re.compile(r"CONFIRMED (?:CRITICAL|SEVERE|REGRESSION|HIGH)"), "internal severity marker"),
    (re.compile(r"accompanying paper'?s (?:Section|Table)|companion paper'?s|the paper'?s (?:own )?Table|Supplement S\d"),
     "unpublished-paper internal-structure pointer"),
    (re.compile(r"code/gates|code/instrument|the paper repo|paper monorepo|private monorepo"),
     "internal paper-repo reference"),
    (re.compile(r"\b(?:social_choice|run_multiseries|score_multiseries|flagship_fragility|combination_benchmark|differential_test|frozen_manifest)\.py\b"),
     "internal pipeline filename"),
    (re.compile(r"R/[A-Za-z_]+\.R:\d"), "internal R source line pointer"),
    (re.compile(r"parity/PARITY\.md \d|PARITY\.md section"), "internal parity-contract section code"),
    (re.compile(r"task #\d"), "internal task-tracker id"),
    (re.compile(r"sudban6991@gmail\.com"), "private email address"),
    (re.compile(r"\bClaude\b|\bAnthropic\b|Co-Authored|\bCopilot\b"), "AI-tooling trace"),
]


def _scan_files():
    files = sorted(p for p in PKG.rglob("*.py") if "_vendor" not in p.parts)
    files += [ROOT / n for n in META if (ROOT / n).exists()]
    wf = ROOT / ".github" / "workflows"
    if wf.is_dir():
        files += sorted(p for p in wf.iterdir() if p.suffix in (".yml", ".yaml"))
    return files


def test_no_dev_process_leakage_in_public_surfaces():
    problems = []
    for f in _scan_files():
        rel = f.relative_to(ROOT)
        for lineno, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            for rx, label in PATTERNS:
                m = rx.search(line)
                if m:
                    problems.append(f"{rel}:{lineno}: {label}: {m.group(0)!r}  |  {line.strip()[:100]}")
    assert not problems, (
        "Public-surface hygiene breach — internal/leak content found in shipped docs. Remove it "
        "(see the 2.0.2 cleanup). Offenders:\n" + "\n".join(problems)
    )


def test_hygiene_patterns_actually_match_known_bad_samples():
    """Guard against the guard silently going vacuous: every pattern must still fire on a sample
    of the exact leak shapes the 2.0.x cleanup removed."""
    samples = [
        "FIXED 2026-09-07, round-4 8-lens PyPI-preflight audit, CONFIRMED HIGH",
        "see the accompanying paper's Section 4.2 and the paper's Table 1",
        "mirrors R/identify.R:152; see code/instrument/fragility.py in the paper repo",
        "the exact defect fixed pipeline-side, task #64 (6-reviewer adversarial pass)",
        "contact sudban6991@gmail.com  Co-Authored-By: Claude",
        "social_choice.py calls fragility() twice; Supplement S12",
        "the invariant is proved in parity/PARITY.md 8.6 (see PARITY.md section 8)",
    ]
    blob = "\n".join(samples)
    unmatched = [label for rx, label in PATTERNS if not rx.search(blob)]
    assert not unmatched, f"hygiene patterns went stale (no longer match known-bad): {unmatched}"
