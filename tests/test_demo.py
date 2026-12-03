"""The synthetic payments-service repo: ground truth vs. what SZZ recovers."""

import pandas as pd
import pytest

from predictive_qa.dataset import build_dataset
from predictive_qa.demo import build_demo_repo, label_quality
from predictive_qa.cli import main, score_range
from predictive_qa.git_log import read_commits, run_git
from predictive_qa.model import RiskModel


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo") / "payments-service"
    repo = build_demo_repo(path, n_commits=220)
    return repo, build_dataset(str(path))


def test_szz_recovers_every_traceable_bug(demo):
    """A bug whose fix says "fix" and edits the untouched defective line must be found."""
    repo, df = demo
    truth = repo.truth_frame()
    traceable = truth[truth["introduced_bug"] & ~truth["defect_overwritten"]
                      & truth["fixed_by"].map(truth.set_index("sha")["kind"]).eq("fix")]
    assert len(traceable) >= 5
    labels = df.set_index("sha")["buggy"]
    assert labels.loc[traceable["sha"]].eq(1).all()


def test_szz_misses_silent_fixes_and_blames_false_fixes(demo):
    """The known SZZ failure modes really occur in the generated history."""
    repo, df = demo
    truth = repo.truth_frame().set_index("sha")
    labels = df.set_index("sha")["buggy"]
    silent = truth[truth["fixed_by"].map(truth["kind"]).eq("silent-fix")
                   & ~truth["defect_overwritten"]].index
    assert len(silent) > 0
    assert labels.reindex(silent).eq(0).all()
    clean_but_labeled = labels[(labels == 1) & ~truth.reindex(labels.index)["introduced_bug"]]
    assert len(clean_but_labeled) > 0


def test_feature_branch_is_not_on_main(demo):
    repo, _ = demo
    main_shas = {c.sha for c in read_commits(repo.path)}
    branch = run_git(repo.path, "rev-list", f"main..{repo.feature_branch}").split()
    assert len(branch) == 3
    assert main_shas.isdisjoint(branch)


def test_history_is_deterministic(tmp_path):
    a = build_demo_repo(tmp_path / "a", n_commits=30)
    b = build_demo_repo(tmp_path / "b", n_commits=30)
    assert [t.sha for t in a.truth] == [t.sha for t in b.truth]


def test_refuses_non_empty_directory(tmp_path):
    (tmp_path / "x").write_text("keep me")
    with pytest.raises(FileExistsError):
        build_demo_repo(tmp_path)


def test_label_quality_by_hand():
    truth = pd.DataFrame({
        "sha": ["a", "b", "c", "d", "fa", "fd"],
        "kind": ["feature", "feature", "feature", "feature", "fix", "silent-fix"],
        "introduced_bug": [True, False, True, True, False, False],
        "fixed_by": ["fa", None, None, "fd", None, None],
        "defect_overwritten": [False, False, False, False, False, False],
    })
    labeled = pd.DataFrame({"sha": ["a", "b", "c", "d", "fa", "fd"], "buggy": [1, 1, 0, 0, 0, 0]})
    q = label_quality(truth, labeled)
    # c was never fixed, so it is not counted as truly buggy; d was fixed silently.
    assert q["truly buggy (fixed)"] == 2
    assert q["SZZ precision"] == 0.5
    assert q["SZZ recall"] == 0.5
    assert q["traceable bugs (fix says 'fix', line not rewritten)"] == 1
    assert q["SZZ recall on traceable bugs"] == 1.0


def test_score_flags_the_big_newcomer_change_on_the_feature_branch(demo, tmp_path):
    repo, df = demo
    data, model_path, summary = tmp_path / "d.csv", tmp_path / "m.pkl", tmp_path / "summary.md"
    df.to_csv(data, index=False)
    assert main(["train", "--data", str(data), "--model", str(model_path), "--maturity-days", "30"]) == 0
    text, n_high = score_range(str(repo.path), RiskModel.load(str(model_path)), f"main..{repo.feature_branch}")
    rows = [line for line in text.splitlines() if line.startswith("| `")]
    assert len(rows) == 3
    assert "Support partial refunds" in rows[0] and "**high**" in rows[0]
    assert n_high >= 1
    args = ["score", "--repo", str(repo.path), "--model", str(model_path),
            "--range", f"main..{repo.feature_branch}", "--summary", str(summary)]
    assert main(args) == 0
    assert main(args + ["--fail-on-high"]) == 1
    assert summary.read_text().count("### Change risk") == 2
