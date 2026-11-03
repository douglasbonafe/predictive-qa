"""Just-in-time change features.

The feature set follows Kamei et al. (2013), "A Large-Scale Empirical Study of
Just-in-Time Quality Assurance", grouped the same way the paper groups them:

  size        la, ld, lt
  diffusion   ns, nd, nf, entropy
  purpose     fix
  history     ndev, age, nuc
  experience  exp, rexp, sexp

plus one process metric from Rahman & Devanbu (2013), "How, and Why, Process
Metrics Are Better": `pfix`, the number of earlier bug-fix commits that
touched the same files. Files that keep needing fixes keep needing fixes.

Everything is computed in a single forward pass over history, so a commit's
features only ever use information that existed when it was made. That
matters more than the choice of model.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from .git_log import Commit

FIX_PATTERN = re.compile(
    r"\b(fix(e[sd])?|bug(fix)?|defect|patch|regression|crash|hotfix|resolve[sd]?|broken)\b",
    re.IGNORECASE,
)

FEATURE_COLUMNS = [
    "la", "ld", "lt",
    "ns", "nd", "nf", "entropy",
    "fix",
    "ndev", "age", "nuc",
    "exp", "rexp", "sexp",
    "pfix",
]

SECONDS_PER_DAY = 86_400
SECONDS_PER_YEAR = 365.25 * SECONDS_PER_DAY


def is_fix_message(message: str) -> bool:
    return bool(FIX_PATTERN.search(message))


def subsystem_of(path: str) -> str:
    parts = PurePosixPath(path).parts
    return parts[0] if len(parts) > 1 else "."


def directory_of(path: str) -> str:
    return str(PurePosixPath(path).parent)


def normalized_entropy(changed_lines: list[int]) -> float:
    """Shannon entropy of how the change is spread across files, scaled to [0, 1]."""
    total = sum(changed_lines)
    n = len([c for c in changed_lines if c > 0])
    if total == 0 or n <= 1:
        return 0.0
    h = -sum((c / total) * math.log2(c / total) for c in changed_lines if c > 0)
    return h / math.log2(n)


@dataclass
class _FileState:
    lines: int = 0
    last_change: int | None = None
    authors: set[str] = field(default_factory=set)
    commits: set[str] = field(default_factory=set)
    fixes: set[str] = field(default_factory=set)


def extract_features(commits: list[Commit]) -> list[dict]:
    """Return one feature row per commit. `commits` must be oldest first."""
    files: dict[str, _FileState] = defaultdict(_FileState)
    author_times: dict[str, list[int]] = defaultdict(list)
    author_subsystems: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    rows: list[dict] = []
    for c in commits:
        changed = [f for f in c.files if not f.binary]
        paths = [f.path for f in changed]
        subsystems = {subsystem_of(p) for p in paths}
        author = c.email

        la = sum(f.added for f in changed)
        ld = sum(f.deleted for f in changed)
        lt_values = [files[p].lines for p in paths]
        lt = sum(lt_values) / len(lt_values) if lt_values else 0.0

        prior_authors: set[str] = set()
        prior_commits: set[str] = set()
        prior_fixes: set[str] = set()
        ages: list[float] = []
        for p in paths:
            st = files[p]
            prior_authors |= st.authors
            prior_commits |= st.commits
            prior_fixes |= st.fixes
            if st.last_change is not None:
                ages.append((c.timestamp - st.last_change) / SECONDS_PER_DAY)

        history = author_times[author]
        rexp = float(sum(1.0 / (1.0 + max(0.0, (c.timestamp - t) / SECONDS_PER_YEAR)) for t in history))
        sexp = sum(author_subsystems[author][s] for s in subsystems)

        rows.append({
            "sha": c.sha,
            "timestamp": c.timestamp,
            "author": author,
            "message": c.message,
            "la": la,
            "ld": ld,
            "lt": lt,
            "ns": len(subsystems),
            "nd": len({directory_of(p) for p in paths}),
            "nf": len(paths),
            "entropy": normalized_entropy([f.added + f.deleted for f in changed]),
            "fix": int(is_fix_message(c.message)),
            "ndev": len(prior_authors),
            "age": sum(ages) / len(ages) if ages else 0.0,
            "nuc": len(prior_commits),
            "exp": len(history),
            "rexp": rexp,
            "sexp": sexp,
            "pfix": len(prior_fixes),
            "churn": la + ld,
        })

        # Update state only after the row is written: no peeking at ourselves.
        this_is_fix = is_fix_message(c.message)
        for f in changed:
            st = files[f.path]
            st.lines = max(0, st.lines + f.added - f.deleted)
            st.last_change = c.timestamp
            st.authors.add(author)
            st.commits.add(c.sha)
            if this_is_fix:
                st.fixes.add(c.sha)
        history.append(c.timestamp)
        for s in subsystems:
            author_subsystems[author][s] += 1

    return rows
