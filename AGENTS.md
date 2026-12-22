# AGENTS.md

k0ntrol (`k0`) is a local harness for coding agents, in Python on LangGraph.

- TDD: write the failing test and see it fail before any production code. While iterating, run only the tests in play (`uv run pytest -q <file or node id>`).
- Done means `./scripts/check` passes (mypy, the full suite with coverage ≥ 90 %, cognitive complexity ≤ 6 per function) and you have shown its output. Setup: `uv sync && git config core.hooksPath .githooks`.
- Stop and ask the human when you are stuck after 2 attempts on the same problem, or when the task leaves a design choice open.
- Git: one issue per branch and PR to `develop`; commit as `#<issue>: <what>`. Never merge a PR, force-push, rebase, stash, `reset --hard`, or push to `main`/`develop`. In an interactive session, show the diff and wait for approval before committing.
- Ask before adding a runtime dependency.

## Agent skills

### Issue tracker

GitHub Issues on `rubjpDev/k0ntrol`, with the title prefixes in `docs/agents/issue-tracker.md`.

### Triage labels

Default role names. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context. See `docs/agents/domain.md`.
