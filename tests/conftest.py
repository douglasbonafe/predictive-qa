import os
import subprocess
from pathlib import Path

import pytest

BASE_TS = 1_600_000_000


class Repo:
    """A throwaway git repository with fully controlled authors and dates."""

    def __init__(self, path: Path):
        self.path = path
        self.tick = 0
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str, author: str = "Alice", email: str = "alice@example.com") -> str:
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": author, "GIT_AUTHOR_EMAIL": email,
            "GIT_COMMITTER_NAME": author, "GIT_COMMITTER_EMAIL": email,
            "GIT_AUTHOR_DATE": f"{BASE_TS + self.tick * 86_400} +0000",
            "GIT_COMMITTER_DATE": f"{BASE_TS + self.tick * 86_400} +0000",
        }
        out = subprocess.run(["git", "-C", str(self.path), *args], env=env,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()

    def commit(self, files: dict[str, str], message: str, author: str = "Alice") -> str:
        for name, content in files.items():
            target = self.path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
            self.git("add", name)
        self.tick += 1
        email = f"{author.lower()}@example.com"
        self.git("commit", "-q", "-m", message, author=author, email=email)
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


@pytest.fixture
def bug_story(repo: Repo) -> dict:
    """init -> bob introduces an off-by-one -> docs change -> alice fixes it."""
    shas = {}
    shas["init"] = repo.commit(
        {"lib/calc.py": "def inc(x):\n    return x + 1\n\n\ndef dec(x):\n    return x - 1\n"},
        "initial calculator",
    )
    shas["bug"] = repo.commit(
        {"lib/calc.py": "def inc(x):\n    return x + 2\n\n\ndef dec(x):\n    return x - 1\n"},
        "speed up inc",
        author="Bob",
    )
    shas["docs"] = repo.commit({"README.md": "calculator\n"}, "add readme")
    shas["fix"] = repo.commit(
        {"lib/calc.py": "def inc(x):\n    return x + 1\n\n\ndef dec(x):\n    return x - 1\n"},
        "fix off-by-one in inc",
    )
    return {"repo": repo, "shas": shas}
