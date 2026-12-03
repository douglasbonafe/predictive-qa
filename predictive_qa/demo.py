"""End-to-end demo on a synthetic repository whose bugs are known.

On a real repository nobody knows which commits really introduced bugs, so
SZZ labels can't be checked. Here they can. `build_demo_repo` writes a git
history for a fictional payments service (refunds, ledger, currency, API)
and records, as it goes, which commits introduced a defect and which later
commit fixed it. The demo then runs the normal pipeline on that repository
and compares SZZ's labels with the recorded truth.

The history is generated so that it has the failure modes SZZ has in real
projects, on purpose:

* most fixes say "fix" and edit the line the bug introduced (SZZ finds these),
* some fixes say nothing like "fix" ("Adjust refund cap"), so SZZ misses them,
* some commits say "fix" but fix nothing ("fix lint warnings"), so SZZ blames
  innocent commits,
* sometimes another commit rewrites the defective line before the fix, so
  SZZ blames the wrong commit.

Bug probability grows with change size and is higher for a developer in
their first months, so there is real (but noisy) signal for the model.

Everything is seeded and every commit date is fixed, so the repository, its
SHAs and every number the demo prints are identical on every run.
"""

from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

START_TS = 1_672_531_200  # 2023-01-01T00:00:00Z
DAY = 86_400

MODULES = {
    "payments/refunds.py": "refund",
    "payments/ledger.py": "ledger",
    "payments/currency.py": "fx",
    "payments/api.py": "handler",
}
RULES_PER_MODULE = 120

# name, email, first commit index they may author, share of commits
DEVELOPERS = [
    ("Alice Martins", "alice@payments.example", 0, 0.30),
    ("Bruno Costa", "bruno@payments.example", 0, 0.25),
    ("Carla Nunes", "carla@payments.example", 0, 0.20),
    ("Diego Alves", "diego@payments.example", 200, 0.15),  # joins mid-history
    ("Erin Walsh", "erin@payments.example", 0, 0.10),  # contractor, few commits
]

FEATURE_TOPICS = {
    "refund": ["partial refunds", "refund caps", "refund reason codes", "chargeback reversal"],
    "ledger": ["double-entry posting", "ledger reconciliation", "settlement batches", "fee lines"],
    "fx": ["EUR rounding", "BRL conversion", "rate cache", "minor-unit handling"],
    "handler": ["idempotency keys", "refund endpoint", "webhook retries", "error mapping"],
}


@dataclass
class TruthRecord:
    """What really happened to one commit, known only because we generated it."""

    sha: str
    kind: str  # feature | fix | silent-fix | false-fix | docs
    introduced_bug: bool = False
    fixed_by: str | None = None
    defect_overwritten: bool = False  # another commit rewrote the line before the fix


@dataclass
class _PendingBug:
    commit_index: int
    path: str
    line: int
    due: int  # commit index at which the fix lands
    silent: bool  # fix message without a fix keyword
    overwritten: bool = False


@dataclass
class DemoRepo:
    path: Path
    truth: list[TruthRecord] = field(default_factory=list)
    feature_branch: str = "feature/partial-refunds"

    def truth_frame(self) -> pd.DataFrame:
        return pd.DataFrame([vars(t) for t in self.truth])


class _Git:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, *args: str, author: tuple[str, str] | None = None, ts: int | None = None) -> str:
        env = dict(os.environ)
        if author is not None:
            name, email = author
            env.update(GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email,
                       GIT_COMMITTER_NAME=name, GIT_COMMITTER_EMAIL=email)
        if ts is not None:
            env.update(GIT_AUTHOR_DATE=f"{ts} +0000", GIT_COMMITTER_DATE=f"{ts} +0000")
        proc = subprocess.run(["git", "-C", str(self.path), *args], env=env,
                              capture_output=True, text=True, check=True)
        return proc.stdout.strip()


def _rule_line(prefix: str, k: int, value: int) -> str:
    return f"    {prefix}_rule_{k:02d}: Decimal(\"{value / 1000:.3f}\"),\n"


def _render(prefix: str, values: list[int]) -> str:
    head = f'"""{prefix} rules for the payments service (generated demo code)."""\n\n'
    head += "from decimal import Decimal\n\n"
    head += f"{prefix.upper()}_RULES = {{\n"
    return head + "".join(_rule_line(prefix, k, v) for k, v in enumerate(values)) + "}\n"


class _History:
    def __init__(self, path: Path, seed: int):
        self.git = _Git(path)
        self.path = path
        self.rng = np.random.default_rng(seed)
        self.values = {m: [int(v) for v in self.rng.integers(100, 9_999, RULES_PER_MODULE)] for m in MODULES}
        self.index = 0
        self.ts = START_TS
        self.repo = DemoRepo(path)
        self.author_commits: dict[str, int] = {}
        self.pending: list[_PendingBug] = []

    def _write(self, module: str) -> None:
        target = self.path / module
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_render(MODULES[module], self.values[module]))

    def commit(self, message: str, author: tuple[str, str], kind: str, touched: list[tuple[str, int]]) -> TruthRecord:
        self.ts += int(self.rng.integers(6, 40)) * 3_600
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message, author=author, ts=self.ts)
        sha = self.git("rev-parse", "HEAD")
        for bug in self.pending:
            if (bug.path, bug.line) in touched:
                bug.overwritten = True
        record = TruthRecord(sha=sha, kind=kind)
        self.repo.truth.append(record)
        self.author_commits[author[1]] = self.author_commits.get(author[1], 0) + 1
        self.index += 1
        return record

    def pick_author(self) -> tuple[str, str]:
        eligible = [d for d in DEVELOPERS if d[2] <= self.index]
        weights = np.array([d[3] for d in eligible])
        d = eligible[int(self.rng.choice(len(eligible), p=weights / weights.sum()))]
        return d[0], d[1]

    def edit(self, module: str, n_lines: int) -> list[tuple[str, int]]:
        rules = self.rng.choice(RULES_PER_MODULE, size=n_lines, replace=False)
        for r in rules:
            self.values[module][int(r)] = int(self.rng.integers(100, 9_999))
        self._write(module)
        return [(module, int(r)) for r in rules]


def build_demo_repo(path: str | Path, n_commits: int = 600, seed: int = 11) -> DemoRepo:
    """Write the synthetic payments-service history to `path` (must not exist or be empty)."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError(f"{path} is not empty")
    h = _History(path, seed)
    h.git("init", "-q", "-b", "main")

    for m in MODULES:
        h._write(m)
    (path / "README.md").write_text("# payments-service\n\nRefunds, ledger and FX rules.\n")
    h.commit("Initial payments service skeleton", (DEVELOPERS[0][0], DEVELOPERS[0][1]), "feature",
             [(m, r) for m in MODULES for r in range(RULES_PER_MODULE)])

    pending = h.pending
    bug_of: dict[int, TruthRecord] = {}
    ticket = 100

    while h.index < n_commits:
        due = next((b for b in pending if b.due <= h.index), None)
        if due is not None:
            pending.remove(due)
            ticket += 1
            prefix = MODULES[due.path]
            h.values[due.path][due.line] = int(h.rng.integers(100, 9_999))
            h._write(due.path)
            if due.silent:
                msg = f"Adjust {prefix} rule {due.line:02d} for settlement (PAY-{ticket})"
            else:
                msg = f"Fix {prefix} rule {due.line:02d} rounding in {h.rng.choice(FEATURE_TOPICS[prefix])} (PAY-{ticket})"
            rec = h.commit(msg, h.pick_author(), "silent-fix" if due.silent else "fix", [(due.path, due.line)])
            origin = bug_of[due.commit_index]
            origin.fixed_by = rec.sha
            origin.defect_overwritten = due.overwritten
            continue

        roll = h.rng.random()
        author = h.pick_author()
        if roll < 0.06:
            readme = path / "README.md"
            readme.write_text(readme.read_text() + f"\nNote {h.index}: see the runbook.\n")
            h.commit("Fix typo in README", author, "docs", [])
            continue
        if roll < 0.12:
            module = list(MODULES)[int(h.rng.integers(len(MODULES)))]
            touched = h.edit(module, 1)
            h.commit("Fix lint warnings", author, "false-fix", touched)
            continue

        module = list(MODULES)[int(h.rng.integers(len(MODULES)))]
        n_lines = int(min(RULES_PER_MODULE, max(1, round(math.exp(h.rng.normal(1.3, 0.9))))))
        touched = h.edit(module, n_lines)
        topic = h.rng.choice(FEATURE_TOPICS[MODULES[module]])
        verb = h.rng.choice(["Add", "Support", "Rework", "Extend", "Tune"])
        rec = h.commit(f"{verb} {topic}", author, "feature", touched)

        newcomer = h.author_commits.get(author[1], 0) <= 25
        logit = -3.4 + 0.75 * math.log1p(n_lines) + (1.2 if newcomer else 0.0)
        if h.rng.random() < 1 / (1 + math.exp(-logit)):
            rec.introduced_bug = True
            bug_of[h.index - 1] = rec
            _, line = touched[int(h.rng.integers(len(touched)))]
            pending.append(_PendingBug(
                commit_index=h.index - 1, path=module, line=line,
                due=h.index + int(h.rng.integers(3, 40)), silent=h.rng.random() < 0.15,
            ))

    # Bugs whose fix had not landed when history ends stay unfixed, as in real life.
    _add_feature_branch(h)
    return h.repo


def _add_feature_branch(h: _History) -> None:
    """Three open pull-request commits on top of main, to be scored."""
    h.git("checkout", "-q", "-b", h.repo.feature_branch)
    diego = (DEVELOPERS[3][0], DEVELOPERS[3][1])
    alice = (DEVELOPERS[0][0], DEVELOPERS[0][1])
    h.commit("Support partial refunds across ledger and FX", diego, "feature",
             h.edit("payments/refunds.py", 18) + h.edit("payments/ledger.py", 12) + h.edit("payments/currency.py", 6))
    h.commit("Rename refund reason code constant", alice, "feature", h.edit("payments/refunds.py", 1))
    h.commit("Map refund errors to HTTP 422", alice, "feature", h.edit("payments/api.py", 4))
    h.git("checkout", "-q", "main")


def label_quality(truth: pd.DataFrame, labeled: pd.DataFrame) -> dict[str, float]:
    """Compare SZZ labels (`labeled.buggy`) with the generator's truth.

    Only commits whose bug had a fix by the end of history count as truly
    buggy: a bug nobody fixed is invisible to any labeling method.
    """
    known = truth.set_index("sha")
    df = labeled[["sha", "buggy"]].join(known, on="sha")
    actual = df["introduced_bug"] & df["fixed_by"].notna()
    predicted = df["buggy"] == 1
    tp = int((actual & predicted).sum())
    fix_kind = df["fixed_by"].map(known["kind"])
    traceable = actual & (fix_kind == "fix") & ~df["defect_overwritten"].astype(bool)
    return {
        "commits": len(df),
        "truly buggy (fixed)": int(actual.sum()),
        "SZZ labeled buggy": int(predicted.sum()),
        "SZZ precision": tp / max(1, int(predicted.sum())),
        "SZZ recall": tp / max(1, int(actual.sum())),
        "traceable bugs (fix says 'fix', line not rewritten)": int(traceable.sum()),
        "SZZ recall on traceable bugs": int((traceable & predicted).sum()) / max(1, int(traceable.sum())),
    }
