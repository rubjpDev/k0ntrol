"""Repo rules that used to be prose in AGENTS.md, now enforced as tests (#240)."""

import ast
import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"

# The closed list of runtime dependencies (ADR-0005, ADR-0008). Adding one is a
# decision: record it in an ADR, then add it here.
RUNTIME_DEPENDENCIES = {
    "pyyaml",
    "rich",
    "langgraph",
    "langchain",
    "langgraph-checkpoint-sqlite",
    "langchain-quickjs",  # PoC K0-2; a release needs its ADR
}

# ponytail: ratchet baseline. Public functions that predate the check; fix one
# and drop it from this set. New public functions must be fully annotated.
UNTYPED_PUBLIC_BASELINE = {
    "agents.py:agent_tools",
    "providers.py:build_chat_model",
    "providers.py:roster_entries",
    "cli.py:main",
    "otel.py:build_run_trace",
    "otel.py:wrapper",
    "otel.py:on_chain_start",
    "otel.py:on_chat_model_start",
    "otel.py:on_llm_start",
    "otel.py:on_tool_start",
    "otel.py:on_llm_end",
    "otel.py:on_chain_end",
    "otel.py:on_tool_end",
    "otel.py:on_chain_error",
    "otel.py:on_llm_error",
    "otel.py:on_tool_error",
    "web_search.py:redirect_request",
    "terminal.py:gate",
    "session.py:run_session",
    "run.py:start",
    "run.py:resume",
}


def test_runtime_dependencies_are_the_closed_list() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    names = {re.split(r"[<>=!~\[ ]", dep, maxsplit=1)[0].lower() for dep in project["dependencies"]}
    assert names == RUNTIME_DEPENDENCIES


def _untyped_public_functions() -> set[str]:
    found = set()
    for path in (REPO_ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith("_"):
                continue
            args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
            typed = all(a.annotation is not None for a in args if a.arg not in ("self", "cls"))
            if node.returns is None or not typed:
                found.add(f"{path.name}:{node.name}")
    return found


def test_public_functions_have_type_hints() -> None:
    assert _untyped_public_functions() - UNTYPED_PUBLIC_BASELINE == set()


def _guard(command: str) -> subprocess.CompletedProcess[str]:
    payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})
    return subprocess.run([SCRIPTS / "git-guard"], input=payload, capture_output=True, text=True)


@pytest.mark.parametrize(
    "command",
    [
        "git stash",
        "git stash pop",
        "git push --force origin 12-x",
        "git push -f",
        "git push --force-with-lease origin 12-x",
        "git push origin develop",
        "git push origin HEAD:main",
        "git rebase develop",
        "git reset --hard HEAD~1",
        "gh pr merge 12 --squash",
        "cd /tmp && git stash",
        "git -C ../wt stash",
        "git -C ../wt reset --hard HEAD~1",
        "git --no-pager rebase main",
        "git push -uf origin 12-x",
        "git push origin HEAD:refs/heads/main",
        "cat > x <<'EOF'\nhello\nEOF\ngit stash",
    ],
)
def test_git_guard_blocks_history_rewrites_and_protected_pushes(command: str) -> None:
    result = _guard(command)
    assert result.returncode == 2, command
    assert result.stderr


@pytest.mark.parametrize(
    "command",
    [
        "git push -u origin 240-agent-text-audit",
        "git push origin develop-fix",
        "git status",
        "git log --oneline develop..HEAD",
        "git merge --no-ff ticket/12-x",
        "git reset HEAD file.py",
        "uv run pytest -q",
        'git commit -m "#240: docs say never git st' + 'ash"',
        "gh pr create --body 'we never git reb" + "ase'",
        "cat > body.md <<'EOF'\nnever git st" + "ash here\nEOF\ngh pr create --body-file body.md",
        'cat > body.md <<EOF\nnever git reb' + 'ase\nEOF',
    ],
)
def test_git_guard_allows_everyday_commands(command: str) -> None:
    assert _guard(command).returncode == 0, command



def _guard_antigravity(command: str) -> subprocess.CompletedProcess[str]:
    payload = json.dumps({"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": command}}})
    return subprocess.run([SCRIPTS / "git-guard"], input=payload, capture_output=True, text=True)


def test_git_guard_denies_in_antigravity_format() -> None:
    """Antigravity fails open on a non-zero exit: a block must be exit 0 plus a deny decision."""
    result = _guard_antigravity("git st" + "ash")
    assert result.returncode == 0
    decision = json.loads(result.stdout)
    assert decision["decision"] == "deny"
    assert "git-guard" in decision["reason"]


def test_git_guard_allows_in_antigravity_format() -> None:
    result = _guard_antigravity("git status")
    assert result.returncode == 0
    assert json.loads(result.stdout or "{}").get("decision", "allow") == "allow"


def test_antigravity_hooks_config_runs_git_guard() -> None:
    config = json.loads((REPO_ROOT / ".agents" / "hooks.json").read_text())
    (entry,) = config["git-guard"]["PreToolUse"]
    assert entry["matcher"] == "run_command"
    assert "scripts/git-guard" in entry["hooks"][0]["command"]


def _repo_with_commits(tmp_path: Path, subjects: list[str]) -> Path:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q", "-b", "develop")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "base")
    for subject in subjects:
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", subject)
    return tmp_path


def _check_commits(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [SCRIPTS / "check-commits", "develop~0"], cwd=repo, capture_output=True, text=True
    )


def test_check_commits_accepts_issue_prefixed_subjects(tmp_path: Path) -> None:
    repo = _repo_with_commits(tmp_path, [])
    subprocess.run(["git", "-C", str(repo), "switch", "-q", "-c", "12-x"], check=True)
    for subject in ("ENG-12: add the thing", "K0-7: fix it"):
        subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
             "commit", "-q", "--allow-empty", "-m", subject],
            check=True,
        )
    assert _check_commits(repo).returncode == 0


@pytest.mark.parametrize("subject", ["fix stuff", "#12: a GitHub issue", "eng-12: lower case"])
def test_check_commits_rejects_a_subject_without_an_issue(tmp_path: Path, subject: str) -> None:
    repo = _repo_with_commits(tmp_path, [])
    subprocess.run(["git", "-C", str(repo), "switch", "-q", "-c", "12-x"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
         "commit", "-q", "--allow-empty", "-m", subject],
        check=True,
    )
    result = _check_commits(repo)
    assert result.returncode == 1
    assert subject in result.stderr


HOOKS = REPO_ROOT / ".githooks"


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
         "-c", f"core.hooksPath={HOOKS}", *args],
        capture_output=True, text=True, check=check,
    )


@pytest.mark.parametrize("subject", ["ENG-12: add it", "K0-7: fix it", "Merge ENG-12: x", "Revert \"ENG-12: x\""])
def test_commit_msg_hook_accepts_issue_subjects(tmp_path: Path, subject: str) -> None:
    msg = tmp_path / "MSG"
    msg.write_text(subject + "\n\nbody\n")
    assert subprocess.run([HOOKS / "commit-msg", msg], capture_output=True).returncode == 0


@pytest.mark.parametrize("subject", ["fix stuff", "#12: a GitHub issue", "eng-12: lower case"])
def test_commit_msg_hook_rejects_a_subject_without_an_issue(tmp_path: Path, subject: str) -> None:
    msg = tmp_path / "MSG"
    msg.write_text(subject + "\n")
    result = subprocess.run([HOOKS / "commit-msg", msg], capture_output=True, text=True)
    assert result.returncode == 1
    assert "<issue>: " in result.stderr


@pytest.fixture
def pushed(tmp_path: Path) -> Path:
    """A clone of a bare remote, with develop and a feature branch already pushed."""
    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "develop", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "develop", str(repo)], check=True)
    _git(repo, "remote", "add", "origin", str(remote))
    _git(repo, "commit", "-q", "--allow-empty", "-m", "ENG-1: base", "--no-verify")
    _git(repo, "push", "-q", "--no-verify", "origin", "develop")
    _git(repo, "switch", "-q", "-c", "12-x")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "ENG-12: one")
    _git(repo, "push", "-q", "origin", "12-x")
    return repo


def test_pre_push_allows_a_feature_branch(pushed: Path) -> None:
    _git(pushed, "commit", "-q", "--allow-empty", "-m", "ENG-12: two")
    assert _git(pushed, "push", "-q", "origin", "12-x", check=False).returncode == 0


@pytest.mark.parametrize("refspec", ["12-x:develop", "12-x:main"])
def test_pre_push_blocks_protected_branches(pushed: Path, refspec: str) -> None:
    result = _git(pushed, "push", "origin", refspec, check=False)
    assert result.returncode != 0
    assert "pre-push" in result.stderr


def test_pre_push_blocks_a_force_push(pushed: Path) -> None:
    _git(pushed, "commit", "-q", "--amend", "--allow-empty", "-m", "ENG-12: rewritten")
    result = _git(pushed, "push", "--force", "origin", "12-x", check=False)
    assert result.returncode != 0
    assert "pre-push" in result.stderr


def test_pre_rebase_blocks_rebase(pushed: Path) -> None:
    _git(pushed, "switch", "-q", "develop")
    _git(pushed, "commit", "-q", "--allow-empty", "-m", "ENG-2: moves develop on")
    _git(pushed, "switch", "-q", "12-x")
    result = _git(pushed, "rebase", "develop", check=False)
    assert result.returncode != 0
    assert "pre-rebase" in result.stderr
