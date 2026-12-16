"""The GitHub tracker adapter: `gh … --json` / `gh api` plus git for changes.

Shells out through an injected command runner (`argv -> CompletedProcess`)
so contract tests replay recorded output. `gh` reuses the user's auth;
a non-zero exit raises TrackerError (exit 4 means auth, for `k0 doctor`).
"""

from collections.abc import Iterable
import json
import os
import subprocess
from pathlib import Path

from k0ntrol.tracker import local_files
from k0ntrol.tracker.protocol import (
    Change,
    ChildWorkItem,
    Comment,
    TrackerError,
    WorkItem,
    comment_marker,
)

CommandRunner = local_files.CommandRunner

# A ``git fetch`` that outlives this is a stuck credential helper (#228).
FETCH_TIMEOUT_S = 60

_ISSUE_FIELDS = "number,title,state,isDraft,url,headRefOid"


def subprocess_runner(cwd: Path) -> CommandRunner:
    """The real runner: argv in `cwd`, gh prompts disabled."""
    env = {**os.environ, "GH_PROMPT_DISABLED": "1", "GIT_TERMINAL_PROMPT": "0"}

    def run(argv: list[str]) -> subprocess.CompletedProcess:
        timeout = FETCH_TIMEOUT_S if argv[:2] == ["git", "fetch"] else 120
        return subprocess.run(
            argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
        )

    return run


class GhTracker:
    """Tracker over the `gh` CLI and local git, bound to the checkout's repo."""

    def __init__(
        self, runner: CommandRunner, trusted_authors: Iterable[str] = ()
    ) -> None:
        self._runner = runner
        self._login: str | None = None
        # Config-allowlisted App logins whose content is trusted on read
        # (#176, ADR 0016).
        self.trusted_authors = tuple(trusted_authors)

    # -- work items ------------------------------------------------------

    def read_work_item(self, ref: str) -> WorkItem:
        return self._work_item(self._issue(ref))

    def create_work_item(self, title: str, body: str) -> WorkItem:
        out = self._run(["gh", "issue", "create", "--title", title, "--body", body])
        return self.read_work_item(_number_from_url(out.stdout))

    def ensure_work_item(self, title: str, body: str, *, run: str, node: str) -> WorkItem:
        marker = comment_marker(run, node)
        found = self._marked_issue(self._work_items(), marker)
        if found is not None:
            return self._work_item(found)
        return self.create_work_item(title, f"{body}\n\n{marker}")

    def create_child_work_item(
        self, parent: str, title: str, body: str, *, run: str, node: str
    ) -> WorkItem:
        parent = _number(parent, "work item")
        marker = comment_marker(run, node)
        child = self._marked_issue(self._sub_issues(parent), marker)
        if child is not None:
            return self._work_item(child)
        orphan = self._marked_issue(self._work_items(), marker)
        if orphan is not None:
            self._add_sub_issue(parent, orphan["id"])
            return self._work_item(orphan)
        out = self._run(
            ["gh", "issue", "create", "--title", title, "--body", f"{body}\n\n{marker}"]
        )
        issue = self._issue(_number_from_url(out.stdout))
        self._add_sub_issue(parent, issue["id"])
        return self._work_item(issue)

    def list_children(self, parent: str) -> tuple[ChildWorkItem, ...]:
        parent = _number(parent, "work item")
        return tuple(
            _child_work_item(issue) for issue in self._sub_issues(parent)
        )

    def list_blockers(self, ref: str) -> tuple[ChildWorkItem, ...]:
        ref = _number(ref, "work item")
        return tuple(_child_work_item(issue) for issue in self._blocked_by(ref))

    def edit_work_item_body(self, ref: str, body: str) -> None:
        self._run(
            ["gh", "issue", "edit", _number(ref, "work item"), "--body", body]
        )

    def _work_items(self) -> list[dict]:
        return self._paginated_json(
            "repos/{owner}/{repo}/issues?state=all&per_page=100"
        )

    def _sub_issues(self, parent: str) -> list[dict]:
        return self._paginated_json(
            f"repos/{{owner}}/{{repo}}/issues/{parent}/sub_issues?per_page=100"
        )

    def _blocked_by(self, ref: str) -> list[dict]:
        return self._paginated_json(
            f"repos/{{owner}}/{{repo}}/issues/{ref}/dependencies/blocked_by"
        )

    def _paginated_json(self, endpoint: str) -> list[dict]:
        pages = self._gh_json([
            "gh", "api", "--paginate", "--slurp", endpoint,
        ])
        return [item for page in pages for item in page]

    def _marked_issue(self, issues: list[dict], marker: str) -> dict | None:
        for issue in issues:
            if self._has_own_marker(issue, marker):
                return issue
        return None

    def _issue(self, ref: str) -> dict:
        return self._gh_json([
            "gh", "api",
            f"repos/{{owner}}/{{repo}}/issues/{_number(ref, 'work item')}",
        ])

    def _work_item(self, issue: dict) -> WorkItem:
        ref = str(issue["number"])
        return WorkItem(
            ref=ref,
            title=issue["title"],
            body=issue["body"] or "",
            state=issue["state"].lower(),
            url=issue["html_url"],
            author=issue["user"]["login"],
            author_association=issue["author_association"],
            comments=self._comments(ref),
        )

    def _add_sub_issue(self, parent: str, sub_issue_id: int) -> None:
        """Attach by the issue's database `id`, not its number."""
        self._run([
            "gh", "api", "--method", "POST",
            f"repos/{{owner}}/{{repo}}/issues/{parent}/sub_issues",
            "-F", f"sub_issue_id={sub_issue_id}",
        ])

    def _has_own_marker(self, issue: dict, marker: str) -> bool:
        """A body marker counts only on an issue authored by the gh user."""
        if "pull_request" in issue or marker not in (issue.get("body") or ""):
            return False
        return (issue.get("user") or {}).get("login") == self._me()

    def _me(self) -> str:
        """The login `gh` is authenticated as: the author of issues k0 opens."""
        if self._login is None:
            self._login = self._gh_json(["gh", "api", "user"])["login"]
        return self._login

    def comment_work_item(self, ref: str, body: str, *, run: str, node: str) -> None:
        marker = comment_marker(run, node)
        if self.find_comment(ref, marker) is not None:
            return
        self._run(["gh", "issue", "comment", ref, "--body", f"{marker}\n\n{body}"])

    def add_label(self, ref: str, label: str) -> None:
        self._run(["gh", "issue", "edit", ref, "--add-label", label])

    def remove_label(self, ref: str, label: str) -> None:
        if label not in self._label_names(ref):
            return
        self._run(["gh", "issue", "edit", ref, "--remove-label", label])

    def ensure_label(self, name: str) -> None:
        existing = self._gh_json(["gh", "label", "list", "--json", "name"])
        if name in {label["name"] for label in existing}:
            return
        self._run(["gh", "label", "create", name, "--color", "d93f0b"])

    def find_comment(self, ref: str, marker: str) -> Comment | None:
        return _first_with_marker(self._comments(ref), marker)

    def link_blocked_by(self, ref: str, blocker: str) -> None:
        ref = _number(ref, "work item")
        blocker = _number(blocker, "work item")
        blocker_id = self._issue(blocker)["id"]
        if any(dep["id"] == blocker_id for dep in self._blocked_by(ref)):
            return
        self._run([
            "gh", "api", "-X", "POST",
            f"repos/{{owner}}/{{repo}}/issues/{ref}/dependencies/blocked_by",
            "-F", f"issue_id={blocker_id}",
        ])

    def close_work_item(self, ref: str, body: str, *, run: str, node: str) -> None:
        ref = _number(ref, "work item")
        self.comment_work_item(ref, body, run=run, node=node)
        self._run(["gh", "issue", "close", ref])

    def read_labels(self, ref: str) -> set[str]:
        return self._label_names(_number(ref, "work item"))

    # -- changes -----------------------------------------------------------

    def create_branch(self, branch: str, base: str) -> None:
        self._fetch(base)
        if self._has_ref(f"refs/heads/{branch}"):
            self._run(["git", "checkout", branch])
        elif self._has_ref(f"refs/remotes/origin/{branch}"):
            self._run(["git", "checkout", "-b", branch, f"origin/{branch}"])
        else:
            self._run(["git", "checkout", "-b", branch, f"origin/{base}"])

    def _fetch(self, base: str) -> None:
        try:
            self._run(["git", "fetch", "origin", base])
        except subprocess.TimeoutExpired:
            raise TrackerError(
                "git fetch timed out: check gh auth status"
            ) from None

    def commit(self, message: str) -> bool:
        return local_files.commit(self._runner, message)

    def push(self, branch: str) -> None:
        local_files.checked_push(self._runner, branch)
        self._run(["git", "push", "-u", "origin", branch])

    def open_change(self, branch: str, base: str, title: str, body: str) -> Change:
        existing = self.read_change(branch)
        if existing is not None and existing.state == "open":
            return existing
        out = self._run(
            [
                "gh", "pr", "create", "--draft",
                "--base", base,
                "--head", branch,
                "--title", title,
                "--body", body,
            ]
        )
        url = out.stdout.strip()
        return Change(
            ref=_number_from_url(url),
            branch=branch,
            title=title,
            state="open",
            is_draft=True,
            url=url,
            # open_change follows the push: the branch tip is the published head
            head_sha=self._run(["git", "rev-parse", branch]).stdout.strip() or None,
        )

    def mark_change_ready(self, ref: str) -> None:
        self._run(["gh", "pr", "ready", ref])

    def post_review(self, ref: str, body: str, *, run: str, node: str) -> None:
        marker = comment_marker(run, node)
        reviews = self._gh_json(
            ["gh", "api", f"repos/{{owner}}/{{repo}}/pulls/{ref}/reviews"]
        )
        # the marker's node token keys the dedupe — it carries the reviewed
        # head, so another run's post of the same revision does not repeat
        if any(f"node={node} -->" in (review.get("body") or "") for review in reviews):
            return
        self._run(
            ["gh", "pr", "review", ref, "--comment", "--body", f"{marker}\n\n{body}"]
        )

    def comment_change(self, ref: str, body: str, *, run: str, node: str) -> None:
        marker = comment_marker(run, node)
        if self.find_change_comment(ref, marker) is not None:
            return
        self._run(["gh", "pr", "comment", ref, "--body", f"{marker}\n\n{body}"])

    def find_change_comment(self, ref: str, marker: str) -> Comment | None:
        return _first_with_marker(self._comments(ref), marker)

    def read_change(self, branch: str) -> Change | None:
        prs = self._gh_json(
            [
                "gh", "pr", "list",
                "--head", branch,
                "--state", "all",
                "--json", _ISSUE_FIELDS,
            ]
        )
        if not prs:
            return None
        pr = _preferred_pr(prs)
        return Change(
            ref=str(pr["number"]),
            branch=branch,
            title=pr["title"],
            state=pr["state"].lower(),
            is_draft=pr["isDraft"],
            url=pr["url"],
            head_sha=pr.get("headRefOid") or None,
        )

    def read_change_diff(self, ref: str) -> str:
        return self._run(["gh", "pr", "diff", _number(ref, "change")]).stdout

    # -- internals ---------------------------------------------------------

    def _comments(self, ref: str) -> tuple[Comment, ...]:
        raw = self._gh_json(
            ["gh", "api", "--paginate", f"repos/{{owner}}/{{repo}}/issues/{ref}/comments"]
        )
        return tuple(
            Comment(c["user"]["login"], c["author_association"], c["body"])
            for c in raw
        )

    def _has_ref(self, ref: str) -> bool:
        probe = self._runner(["git", "rev-parse", "--verify", "--quiet", ref])
        return probe.returncode == 0

    def _label_names(self, ref: str) -> set[str]:
        issue = self._gh_json(["gh", "api", f"repos/{{owner}}/{{repo}}/issues/{ref}"])
        return {label["name"] for label in issue["labels"]}

    def _run(self, argv: list[str]) -> subprocess.CompletedProcess:
        result = self._runner(argv)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise TrackerError(
                f"{argv[0]} {argv[1]} failed (exit {result.returncode}): {detail}"
            )
        return result

    def _gh_json(self, argv: list[str]):
        return json.loads(self._run(argv).stdout)


def _child_work_item(issue: dict) -> ChildWorkItem:
    return ChildWorkItem(
        ref=str(issue["number"]),
        title=issue["title"],
        state=issue["state"].lower(),
        labels=tuple(label["name"] for label in issue["labels"]),
    )


def _preferred_pr(prs: list[dict]) -> dict:
    """The branch's open PR, else its most recent one (highest number).

    ``gh pr list`` order is not a contract, so the choice never leans on it.
    """
    open_prs = [pr for pr in prs if pr["state"].lower() == "open"]
    return max(open_prs or prs, key=lambda pr: pr["number"])


def _number(ref: str, kind: str) -> str:
    """`42` or `#42` as `42`; a `#` left in a gh api path starts a URL fragment."""
    number = ref.removeprefix("#")
    if not number.isascii() or not number.isdigit():
        raise TrackerError(f"expected a {kind} number like 42 or #42, got {ref!r}")
    return number


def _number_from_url(url: str) -> str:
    return url.strip().rstrip("/").rsplit("/", 1)[-1]


def _first_with_marker(comments: tuple[Comment, ...], marker: str) -> Comment | None:
    for comment in comments:
        if marker in comment.body:
            return comment
    return None
