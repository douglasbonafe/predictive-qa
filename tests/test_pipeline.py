import numpy as np
import pandas as pd
import pytest

from predictive_qa.cli import main
from predictive_qa.dataset import build_dataset
from predictive_qa.features import extract_features, is_fix_message, normalized_entropy
from predictive_qa.git_log import read_commits
from predictive_qa.metrics import commits_at_effort, recall_at_commits, recall_at_effort
from predictive_qa.model import labels_as_of
from predictive_qa.szz import earliest_fix_time, find_links


def test_read_commits_counts_lines(bug_story):
    commits = read_commits(bug_story["repo"].path)
    assert [c.sha for c in commits] == list(bug_story["shas"].values())
    bug = commits[1]
    assert bug.author == "Bob"
    assert [(f.path, f.added, f.deleted) for f in bug.files] == [("lib/calc.py", 1, 1)]


def test_szz_blames_the_commit_that_introduced_the_line(bug_story):
    repo, shas = bug_story["repo"], bug_story["shas"]
    links = find_links(str(repo.path), read_commits(repo.path))
    assert {(l.inducing, l.fix) for l in links} == {(shas["bug"], shas["fix"])}


def test_szz_ignores_non_code_files(bug_story):
    repo = bug_story["repo"]
    repo.commit({"README.md": "a calculator\n"}, "fix typo in readme")
    links = find_links(str(repo.path), read_commits(repo.path))
    assert all(l.fix != repo.git("rev-parse", "HEAD") for l in links)


def test_dataset_drops_commits_without_code(bug_story):
    df = build_dataset(str(bug_story["repo"].path))
    assert bug_story["shas"]["docs"] not in set(df["sha"])
    assert df.set_index("sha").loc[bug_story["shas"]["bug"], "buggy"] == 1


def test_features_never_look_ahead(bug_story):
    commits = read_commits(bug_story["repo"].path)
    full = pd.DataFrame(extract_features(commits))
    prefix = pd.DataFrame(extract_features(commits[:2]))
    pd.testing.assert_frame_equal(full.iloc[:2].reset_index(drop=True), prefix)


def test_history_features(bug_story):
    rows = {r["sha"]: r for r in extract_features(read_commits(bug_story["repo"].path))}
    shas = bug_story["shas"]
    assert rows[shas["bug"]]["exp"] == 0          # Bob's first commit
    assert rows[shas["bug"]]["ndev"] == 1         # Alice touched the file before
    assert rows[shas["fix"]]["exp"] == 2          # Alice: init + docs
    assert rows[shas["fix"]]["nuc"] == 2          # init + bug touched calc.py
    assert rows[shas["fix"]]["fix"] == 1
    assert rows[shas["fix"]]["lt"] == 6           # file length before the change


def test_labels_respect_the_training_cutoff():
    df = pd.DataFrame({"fixed_at": [None, 100.0, 500.0]})
    assert labels_as_of(df, cutoff=200).tolist() == [0, 1, 0]
    assert labels_as_of(df, cutoff=600).tolist() == [0, 1, 1]


def test_earliest_fix_wins_and_self_links_are_dropped():
    from predictive_qa.szz import Link
    links = [Link("a", "f2", 20), Link("a", "f1", 10), Link("b", "b", 5)]
    assert earliest_fix_time(links) == {"a": 10}


@pytest.mark.parametrize("msg,expected", [
    ("Fix off-by-one in inc", True),
    ("fixes #123", True),
    ("Prefix the logger name", False),
    ("Add bugfix for timeout", True),
    ("Debugging helpers", False),
])
def test_fix_keywords(msg, expected):
    assert is_fix_message(msg) is expected


def test_entropy_bounds():
    assert normalized_entropy([10]) == 0.0
    assert normalized_entropy([5, 5]) == pytest.approx(1.0)
    assert 0 < normalized_entropy([9, 1]) < 1


def test_effort_metrics_by_hand():
    y = np.array([1, 0, 1, 0])
    score = np.array([0.9, 0.8, 0.1, 0.2])
    effort = np.array([10.0, 10.0, 70.0, 10.0])
    # 20% of 4 commits rounds to 1 commit: the top one is buggy, 1 of 2 found.
    assert recall_at_commits(y, score, effort) == 0.5
    # 20% of 100 lines = 20 lines: first two commits fit, one bug found.
    assert recall_at_effort(y, score, effort) == 0.5
    assert commits_at_effort(score, effort) == 0.5


def test_end_to_end_cli(repo, tmp_path):
    rng = np.random.default_rng(3)
    body = {f"pkg/m{i}.py": "".join(f"v{j} = {j}\n" for j in range(20)) for i in range(4)}
    repo.commit(body, "initial modules")
    for step in range(80):
        name = f"pkg/m{rng.integers(4)}.py"
        lines = (repo.path / name).read_text().splitlines()
        n = int(rng.integers(1, 8))
        for k in rng.choice(len(lines), size=n, replace=False):
            lines[k] = f"v{k} = {int(rng.integers(1000))}"
        author = "Bob" if rng.random() < 0.3 else "Alice"
        msg = "fix regression" if rng.random() < 0.25 else f"tweak {name}"
        repo.commit({name: "\n".join(lines) + "\n"}, msg, author=author)

    data, model = tmp_path / "d.csv", tmp_path / "m.pkl"
    assert main(["mine", "--repo", str(repo.path), "--out", str(data)]) == 0
    assert pd.read_csv(data)["buggy"].sum() > 0
    assert main(["train", "--data", str(data), "--model", str(model), "--maturity-days", "0"]) == 0
    assert main(["score", "--repo", str(repo.path), "--model", str(model), "--range", "HEAD~5..HEAD"]) == 0
