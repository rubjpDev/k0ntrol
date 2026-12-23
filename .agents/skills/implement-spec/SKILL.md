---
name: implement-spec
description: "Implement the result of /to-spec and /to-tickets in code."
disable-model-invocation: true
---

You have been provided a spec. This spec should have tickets associated with it, describing how to implement the spec.

The issue tracker should have been provided to you. If not, tell the user to run `/setup-matt-pocock-skills`.

The goal is the entire spec implemented on a single **integration branch**, with every ticket resolved the way the issue tracker closes work.

The tickets are not a list of steps. They are a **task graph** with blocking relationships between them. This means there is always a **frontier** of tickets which are ready to be grabbed.

Communication to and from subagents should be sparse. Communicate primarily through **context pointers**: to the spec, tickets, research notes, and previous commits. Don't duplicate information already available via pointers.

**Implementer subagents** should be run in the background where possible for maximum concurrency.

## Repo rules (k0ntrol)

- Integration branch: `spec/<spec-issue>-<slug>` from `develop`, with one draft PR to `develop` that closes the spec and every ticket in scope. Build only the tickets the spec lists as in scope, even if others become unblocked.
- Each ticket: its own worktree and branch `ticket/<issue>-<slug>`, created from the integration branch; run `uv sync` in it before tests; commit as `<ticket>: <what>` with the Linear ID (`K0-12: add x`).
- Implementers and exploration run on the `swe-worker` profile. An implementer may merge the integration tip into its own branch.
- Merge a ticket with `./scripts/merge-ticket <integration-worktree> <ticket-branch> "<message>"`. Spawn the `merger` profile only when it exits `2` (conflict) or a post-merge check failure needs integration judgment. When parallel tickets touched shared files, the merger brief states what each side changed and why.
- Never touch `main` or `develop`; the human merges the PR.
- Never run a reviewer, merger, implementer or exploration subagent on the orchestrator's model. Without a profile or explicit model, run the step inline. Devin model pins and child sessions: `docs/agents/child-sessions.md`.

## Steps

1. Read the spec and tickets to understand the task graph.

2. (optional) Use an **exploration subagent** to conduct any exploration required by the tickets - relevant codebase files or external documentation. Ensure the exploration subagent can save files - it should save its markdown notes in a directory outside the repo, accessible by all future subagents. This lets **implementer subagents** focus on implementation rather than exploration.

3. Create the integration branch. If the issue tracker closes work through PRs, or the user asks for one, open a draft PR after the first merge in step 5 (a branch with no commits ahead of main can't open one), marked as closing the spec and tickets.

4. Use **implementer subagents** to implement each ticket, each in its own worktree on its own branch. Each implementer subagent:
   - confirms its worktree is based on the integration branch before starting, and if not, recreates its branch there with `git switch -C <ticket-branch> <integration-branch>` (`reset --hard` is blocked);
   - calls the Skill tool with `tdd` to build the ticket;
   - merges the integration branch tip into its own branch before reporting done

5. Once an **implementer subagent** completes, merge its work to the integration branch with `./scripts/merge-ticket`; use a **merger subagent** only as the repo rules above say.

6. If this changes the **frontier** of available tickets, kick off more **implementer subagents** to work on the new tickets. This allows for maximum concurrency.

7. Once all tickets are complete, call the Skill tool with `code-review` on the integration branch. Fix all issues raised by the code review in a single **implementer subagent**.

8. If a draft PR exists, mark it ready for review. Otherwise, resolve each ticket the way the issue tracker closes work, and report the integration branch.

9. Clean up all **implementer subagent** worktrees.
