"""SZZ on small repositories built in the test, where the inducing commits are known."""

from predictive_qa.git_log import read_commits
from predictive_qa.szz import Link, earliest_fix_time, find_links

BASE = "def a():\n    return 1\n\n\ndef b():\n    return 2\n\n\ndef c():\n    return 3\n"


def links_of(repo, **kw):
    return {(l.inducing, l.fix) for l in find_links(str(repo.path), read_commits(repo.path), **kw)}


def test_one_fix_blames_two_different_inducing_commits(repo):
    repo.commit({"m.py": BASE}, "initial")
    bug_a = repo.commit({"m.py": BASE.replace("return 1", "return 10")}, "tune a", author="Bob")
    bug_c = repo.commit({"m.py": BASE.replace("return 1", "return 10").replace("return 3", "return 30")},
                        "tune c", author="Carol")
    fix = repo.commit({"m.py": BASE}, "fix a and c")
    assert links_of(repo) == {(bug_a, fix), (bug_c, fix)}


def test_untouched_lines_are_not_blamed(repo):
    init = repo.commit({"m.py": BASE}, "initial")
    bug = repo.commit({"m.py": BASE.replace("return 2", "return 20")}, "tune b", author="Bob")
    fix = repo.commit({"m.py": BASE}, "fix b")
    found = links_of(repo)
    assert found == {(bug, fix)}
    assert all(i != init for i, _ in found)


def test_fix_that_only_adds_lines_blames_nobody(repo):
    repo.commit({"m.py": BASE}, "initial")
    repo.commit({"m.py": BASE + "\n\ndef d():\n    return 4\n"}, "fix: add missing d")
    assert links_of(repo) == set()


def test_whitespace_only_change_is_seen_through(repo):
    """`blame -w` skips the reindent commit and finds the real author of the line."""
    repo.commit({"m.py": BASE}, "initial")
    bug = repo.commit({"m.py": BASE.replace("return 2", "return 22")}, "tune b", author="Bob")
    reindent = BASE.replace("return 2", "return 22").replace("    return 22", "        return 22")
    fmt = repo.commit({"m.py": reindent}, "reformat", author="Carol")
    fix = repo.commit({"m.py": reindent.replace("return 22", "return 2")}, "fix b")
    found = links_of(repo)
    assert (bug, fix) in found
    assert all(i != fmt for i, _ in found)


def test_comment_lines_are_not_blamed(repo):
    repo.commit({"m.py": BASE}, "initial")
    doc = repo.commit({"m.py": "# returns one\n" + BASE}, "document a", author="Bob")
    repo.commit({"m.py": "# returns 1\n" + BASE}, "fix comment wording")
    assert all(i != doc for i, _ in links_of(repo))


def test_fix_touching_too_many_files_is_skipped(repo):
    files = {f"f{i}.py": BASE for i in range(3)}
    repo.commit(files, "initial")
    repo.commit({k: v.replace("return 1", "return 9") for k, v in files.items()}, "tune all", author="Bob")
    repo.commit(files, "fix all")
    assert links_of(repo, max_files=2) == set()
    assert len(links_of(repo, max_files=3)) == 1


def test_commit_without_fix_keyword_is_not_a_fix(repo):
    repo.commit({"m.py": BASE}, "initial")
    repo.commit({"m.py": BASE.replace("return 1", "return 10")}, "tune a", author="Bob")
    repo.commit({"m.py": BASE}, "Adjust a for settlement")
    assert links_of(repo) == set()


def test_earliest_fix_time_ignores_later_fixes():
    links = [Link("x", "f9", 900), Link("x", "f1", 100), Link("y", "f2", 200)]
    assert earliest_fix_time(links) == {"x": 100, "y": 200}
