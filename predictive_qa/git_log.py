"""Thin wrapper around `git` that turns history into plain Python objects.

No pydriller, no GitPython. Everything here is one subprocess call away from
what you'd type in a terminal, which keeps the mining step fast and easy to
debug when a repository does something weird.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

RECORD_SEP = "\x1e"
FIELD_SEP = "\x1f"

# Extensions we treat as "code". Docs, lockfiles and CI config still count
# toward a commit's size features, but SZZ only blames lines in these files.
DEFAULT_CODE_EXTENSIONS = (
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".go", ".rb",
    ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".php", ".scala", ".swift",
)


@dataclass
class FileChange:
    path: str
    added: int
    deleted: int
    binary: bool = False


@dataclass
class Commit:
    sha: str
    author: str
    email: str
    timestamp: int
    message: str
    parents: list[str] = field(default_factory=list)
    files: list[FileChange] = field(default_factory=list)

    @property
    def churn(self) -> int:
        return sum(f.added + f.deleted for f in self.files)


def run_git(repo: str | Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def read_commits(repo: str | Path, rev_range: str | None = None) -> list[Commit]:
    """Return non-merge commits, oldest first, with per-file line counts.

    Renames are disabled on purpose: a rename shows up as delete + add, which
    inflates churn a bit but keeps per-file history unambiguous.
    """
    fmt = f"{RECORD_SEP}%H{FIELD_SEP}%an{FIELD_SEP}%ae{FIELD_SEP}%at{FIELD_SEP}%P{FIELD_SEP}%s"
    args = ["log", "--reverse", "--no-merges", "--no-renames", "--date-order",
            f"--format={fmt}", "--numstat"]
    if rev_range:
        args.append(rev_range)
    out = run_git(repo, *args)

    commits: list[Commit] = []
    for record in out.split(RECORD_SEP):
        record = record.strip("\n")
        if not record:
            continue
        header, _, body = record.partition("\n")
        sha, author, email, ts, parents, subject = header.split(FIELD_SEP, 5)
        commit = Commit(
            sha=sha,
            author=author,
            email=email.lower(),
            timestamp=int(ts),
            message=subject,
            parents=parents.split(),
        )
        for line in body.splitlines():
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            added, deleted, path = parts
            if added == "-" or deleted == "-":
                commit.files.append(FileChange(path, 0, 0, binary=True))
            else:
                commit.files.append(FileChange(path, int(added), int(deleted)))
        commits.append(commit)
    return commits


def is_code_file(path: str, extensions: tuple[str, ...] = DEFAULT_CODE_EXTENSIONS) -> bool:
    return path.endswith(extensions)
