"""Tests for scripts/merge-ticket: zero-token clean merges with check gate."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "merge-ticket"


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _make_executable(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _setup_repo(tmp_path: Path, *, check_exit: int = 0) -> tuple[Path, Path, dict[str, str]]:
    bare = tmp_path / "remote.git"
    _git(tmp_path, "init", "--bare", "-q", str(bare))

    wt = tmp_path / "integration"
    _git(tmp_path, "clone", "-q", str(bare), str(wt))
    _git(wt, "config", "user.email", "test@example.com")
    _git(wt, "config", "user.name", "Test")
    _git(wt, "checkout", "-q", "-b", "spec/1-demo")
    (wt / "app.txt").write_text("base\n", encoding="utf-8")
    _make_executable(wt / "scripts" / "check", f"#!/usr/bin/env bash\necho check-ran\nexit {check_exit}\n")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "base")
    _git(wt, "push", "-q", "-u", "origin", "spec/1-demo")

    fake_bin = tmp_path / "bin"
    _make_executable(fake_bin / "uv", "#!/usr/bin/env bash\nexit 0\n")
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}"}
    return bare, wt, env


def _add_ticket_branch(wt: Path, name: str, filename: str, content: str) -> None:
    _git(wt, "checkout", "-q", "-b", name)
    (wt / filename).write_text(content, encoding="utf-8")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", f"change {filename}")
    _git(wt, "checkout", "-q", "spec/1-demo")


def test_clean_merge_with_green_check_commits_and_pushes(tmp_path: Path) -> None:
    bare, wt, env = _setup_repo(tmp_path, check_exit=0)
    _add_ticket_branch(wt, "ticket/10-add", "feature.txt", "hello\n")

    result = subprocess.run(
        [str(SCRIPT), str(wt), "ticket/10-add", "Merge #10: add feature"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (wt / "feature.txt").read_text(encoding="utf-8") == "hello\n"
    head = _git(wt, "rev-parse", "HEAD")
    remote_head = _git(bare, "rev-parse", "refs/heads/spec/1-demo")
    assert head == remote_head
    assert _git(wt, "log", "-1", "--pretty=%s") == "Merge #10: add feature"
    assert len(_git(wt, "rev-list", "--parents", "-n", "1", "HEAD").split()) == 3


def test_conflict_aborts_merge_and_exits_two(tmp_path: Path) -> None:
    _, wt, env = _setup_repo(tmp_path, check_exit=0)
    _add_ticket_branch(wt, "ticket/11-conflict", "app.txt", "from ticket\n")
    (wt / "app.txt").write_text("from integration\n", encoding="utf-8")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", "integration change")
    before = _git(wt, "rev-parse", "HEAD")

    result = subprocess.run(
        [str(SCRIPT), str(wt), "ticket/11-conflict", "Merge #11"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "CONFLICT" in result.stderr
    assert _git(wt, "rev-parse", "HEAD") == before
    assert _git(wt, "status", "--porcelain") == ""


def test_failing_check_aborts_merge_leaving_integration_clean(tmp_path: Path) -> None:
    bare, wt, env = _setup_repo(tmp_path, check_exit=1)
    _add_ticket_branch(wt, "ticket/12-red", "feature.txt", "bad\n")
    before = _git(wt, "rev-parse", "HEAD")

    result = subprocess.run(
        [str(SCRIPT), str(wt), "ticket/12-red", "Merge #12"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "CHECK FAILED" in result.stderr
    assert _git(wt, "rev-parse", "HEAD") == before
    assert _git(bare, "rev-parse", "refs/heads/spec/1-demo") == before
    assert _git(wt, "status", "--porcelain") == ""
    assert not (wt / "feature.txt").exists()


def test_dirty_worktree_refuses_and_exits_three(tmp_path: Path) -> None:
    _, wt, env = _setup_repo(tmp_path, check_exit=0)
    _add_ticket_branch(wt, "ticket/13-dirty", "feature.txt", "hi\n")
    (wt / "stray.txt").write_text("uncommitted\n", encoding="utf-8")

    result = subprocess.run(
        [str(SCRIPT), str(wt), "ticket/13-dirty", "Merge #13"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 3
    assert "DIRTY WORKTREE" in result.stderr
    assert (wt / "stray.txt").read_text(encoding="utf-8") == "uncommitted\n"
