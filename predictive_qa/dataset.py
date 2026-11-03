"""Glue: repository in, labeled feature table out."""

from __future__ import annotations

import pandas as pd

from .features import extract_features
from .git_log import is_code_file, read_commits
from .szz import earliest_fix_time, find_links


def build_dataset(repo: str, max_fix_files: int = 10) -> pd.DataFrame:
    commits = read_commits(repo)
    rows = extract_features(commits)
    fixed_at = earliest_fix_time(find_links(repo, commits, max_files=max_fix_files))

    df = pd.DataFrame(rows)
    df["fixed_at"] = df["sha"].map(fixed_at)
    df["buggy"] = df["fixed_at"].notna().astype(int)

    # SZZ can only label code, so commits that touch no code would all be
    # "clean" by construction. Keeping them makes every model look smarter.
    touches_code = {c.sha for c in commits if any(is_code_file(f.path) for f in c.files)}
    return df[df["sha"].isin(touches_code)].reset_index(drop=True)
