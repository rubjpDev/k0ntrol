"""#228: the run header names the work, the location line says where."""

import subprocess
from pathlib import Path

from k0ntrol.workflow.change import linked_worktree


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _repo(root: Path) -> None:
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@t")
    _git(root, "config", "user.name", "t")
    (root / "a.txt").write_text("a\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")


def test_main_checkout_is_not_a_linked_worktree(tmp_path):
    _repo(tmp_path)
    assert linked_worktree(tmp_path) is None


def test_linked_worktree_reports_its_path(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    _repo(main)
    wt = tmp_path / "wt"
    _git(main, "worktree", "add", "-q", str(wt), "-b", "side")
    assert linked_worktree(wt) == wt.resolve()


def test_outside_git_is_not_a_worktree(tmp_path):
    assert linked_worktree(tmp_path) is None
