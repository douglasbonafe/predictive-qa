"""SZZ: find the commits that introduced the lines a bug fix had to change.

Algorithm from Śliwerski, Zimmermann & Zeller (2005), "When Do Changes Induce
Fixes?". This is the plain variant with the usual cheap filters:

  * fix commits are found by message keywords (no issue tracker needed),
  * fixes touching too many code files are skipped (usually refactors or
    mass renames that happen to say "fix"),
  * blame ignores whitespace and drops blank lines and comment-only lines.

It is noisy. Herbold et al. (EMSE, 2022) found that only about half of the
commits SZZ treats as bug fixes really are. Treat the labels as a weak
signal, not ground truth, and read the evaluation numbers with that in mind.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .features import is_fix_message
from .git_log import Commit, is_code_file, run_git

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")
SHA_LINE = re.compile(r"^([0-9a-f]{40}) \d+ \d+")
COMMENT_PREFIXES = ("#", "//", "/*", "*", "*/", '"""', "'''")


@dataclass(frozen=True)
class Link:
    inducing: str
    fix: str
    fix_timestamp: int


def deleted_ranges(repo: str, parent: str, sha: str, path: str) -> list[tuple[int, int]]:
    """Line ranges (start, count) in the parent version that the fix removed or edited."""
    diff = run_git(repo, "diff", "-U0", "-w", parent, sha, "--", path, check=False)
    ranges = []
    for line in diff.splitlines():
        m = HUNK.match(line)
        if not m:
            continue
        start = int(m.group(1))
        count = int(m.group(2)) if m.group(2) is not None else 1
        if count > 0:
            ranges.append((start, count))
    return ranges


def blame_lines(repo: str, parent: str, path: str, ranges: list[tuple[int, int]]) -> list[str]:
    args = ["blame", "-w", "--porcelain"]
    for start, count in ranges:
        args += ["-L", f"{start},+{count}"]
    args += [parent, "--", path]
    out = run_git(repo, *args, check=False)

    shas: list[str] = []
    current = None
    for line in out.splitlines():
        m = SHA_LINE.match(line)
        if m:
            current = m.group(1)
            continue
        if line.startswith("\t") and current:
            content = line[1:].strip()
            if content and not content.startswith(COMMENT_PREFIXES):
                shas.append(current)
    return shas


def _links_for_fix(repo: str, fix: Commit, max_files: int) -> list[Link]:
    if not fix.parents:
        return []
    code = [f for f in fix.files if not f.binary and f.deleted > 0 and is_code_file(f.path)]
    if not code or len(code) > max_files:
        return []
    parent = fix.parents[0]
    found: set[str] = set()
    for f in code:
        ranges = deleted_ranges(repo, parent, fix.sha, f.path)
        if ranges:
            found.update(blame_lines(repo, parent, f.path, ranges))
    return [Link(s, fix.sha, fix.timestamp) for s in found]


def find_links(repo: str, commits: list[Commit], max_files: int = 10, workers: int = 8) -> list[Link]:
    fixes = [c for c in commits if is_fix_message(c.message)]
    links: list[Link] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(lambda c: _links_for_fix(repo, c, max_files), fixes):
            links.extend(batch)
    return links


def earliest_fix_time(links: list[Link]) -> dict[str, int]:
    """Map inducing sha -> timestamp of the first fix that implicated it.

    Keeping the timestamp is what lets us build training labels that were
    actually knowable at training time.
    """
    first: dict[str, int] = {}
    for link in links:
        if link.inducing == link.fix:
            continue
        prev = first.get(link.inducing)
        if prev is None or link.fix_timestamp < prev:
            first[link.inducing] = link.fix_timestamp
    return first
