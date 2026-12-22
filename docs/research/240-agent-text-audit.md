# Agent-text audit and ablation (#240)

## 1. Inventory

Agent-facing text at `e4ee34a` (develop before #240), in bytes:

| Group | Files | Bytes | Enters context |
|---|---|---|---|
| `AGENTS.md` (= `CLAUDE.md`) | 1 | 8 771 | always |
| Model-invocable skills: description always, body on use | 15 | 107 779 | description always |
| User-only skills (`disable-model-invocation`) | 22 | 152 936 | only on `/<skill>` |
| Agent profiles (`.claude/agents`, `.devin/agents`) | 16 | 8 550 | description always |
| `docs/agents/*.md` (skill config) | 4 | 11 817 | when a skill opens it |
| `GLOSSARY.md` | 1 | 6 814 | when opened |
| `docs/adr/*.md` | 17 | 44 772 | when opened |
| `docs/research/*.md` | 5 | 91 567 | when opened |
| `skills-lock.json` | 1 | 9 214 | never (provenance) |

Out of scope, because they are product docs for users and stayed constant in the eval: `README.md`, `CHANGELOG.md`, `docs/releases/`.

### AGENTS.md, claim by claim

| # | Claim | Class | Now |
|---|---|---|---|
| 1 | Wayfinder map #2 drives the 0.1.0 pivot | restates history (0.1.0 shipped) | deleted |
| 2 | Glossary / ADR / research pointers; code vs ADR rule | judgment (domain) | condition B |
| 3 | Commit as `#<issue>: <what>` | enforceable | `scripts/check-commits`, CI step |
| 4 | One issue per branch and PR | judgment | root line |
| 5 | TDD: RED before GREEN | judgment | root line |
| 6 | While iterating, run only the tests in play | judgment | root line |
| 7 | Done = `./scripts/check` passes, output shown | CI enforces the pass; "shown" is judgment | root line |
| 8 | `git add -N` before reviewing | belongs to `/code-review` | moved to the skill |
| 9 | Stuck after 2 attempts → stop | judgment | root line |
| 10 | Unsettled design fork → ask | judgment | root line |
| 11 | Own feature branch; never `main`/`develop` | enforceable | `scripts/git-guard` (push to main/develop) |
| 12 | Commit, push, PR to `develop` | judgment (process) | root line |
| 13 | PR body lists changes outside the ticket's new files | belongs to `/pr` | moved to the skill |
| 14 | Never merge / force-push / reset / rebase / rewrite | enforceable | `scripts/git-guard` |
| 15 | Interactive: show diff, wait for approval | judgment | root line |
| 16 | Never discard work | enforceable in part | `git-guard` blocks `reset --hard` |
| 17 | Never `git stash` | enforceable | `scripts/git-guard` |
| 18 | `/implement-spec` exception (1 KB) | only applies inside the skill | moved to `implement-spec/SKILL.md` |
| 19 | Six invariants | judgment (domain); allowlist, guards, events already tested | condition B |
| 20 | Python ≥ 3.11 | restates `pyproject.toml` | deleted |
| 21 | Runtime deps are a closed list | enforceable | `tests/test_repo_rules.py` |
| 22 | Complexity ≤ 6, coverage ≥ 90 % | restates `scripts/check` | numbers kept as a hint on the done line |
| 23 | Small functions, explicit names | generic default | deleted |
| 24 | Type hints on public functions | enforceable | ratchet test in `tests/test_repo_rules.py` |
| 25 | Everything in English | generic default | deleted |
| 26 | Commands block | restates `scripts/check` / `pyproject` | folded into the done line |
| 27 | Skills vendored from mattpocock, pinned | restates `skills-lock.json` | deleted |
| 28 | Subagent routing (2.5 KB) | profile→model pins are enforceable; the rest only applies inside skills | pins tested in `tests/test_devin_agents.py`; routing moved into `/code-review`, `/implement-spec`, `codebase-design` |
| 29 | Devin model pinning, child sessions | judgment, only for Devin orchestration | stays in `docs/agents/child-sessions.md` |
| 30 | Tracker / labels / domain-doc pointers | skill config | one pointer line |

`tests/test_devin_agents.py` asserted that particular *prose strings* exist in AGENTS.md. That locked the text in place without checking any behaviour. It is replaced by structural checks: every profile is pinned to a known model, the Claude profile mirrors its Devin tier, and every profile a skill names exists.

## 2. Ablation results

The pre-registration is in #240. 18 runs of Sonnet: 2 real tasks × 3 conditions × 3 replicates. A blinded Opus judge scored the diffs. Replicates cost $8.02 in total; the judge cost $0.49.

| Condition | Replicate scores (0–20) | Median | Cost | Median turns |
|---|---|---|---|---|
| A: full text (8.7 KB root + 37 skills + docs) | 19, 20, 20 | 20 | $2.96 | 22.5 |
| B: domain-only (1.4 KB root + glossary, ADRs, research) | 18, 20, 20 | 20 | $2.62 | 21.5 |
| C: minimal root (0.8 KB) | 20, 19, 19 | 19 | $2.44 | 22.0 |

- **Prune rule:** A − B = 0 and B − C = 1, so **both larger sets fail** the ≥ 2-point rule. A sensitivity pass corrects two judge claims that the automated evidence refutes (an import the judge doubted, and a check it guessed would fail). It gives the same verdict.
- **The automated rubric hit its ceiling.** All 18 runs scored 8/8: gate, hidden probes and TDD evidence. The only spread came from the judge.

### Leak audit: what was opened

- **Skills:** 0 of 18 runs invoked one, including all 6 condition-A runs.
- **Subagents:** none spawned in any run.
- **ADRs, research notes, `docs/agents`:** never opened in any run.
- **`GLOSSARY.md`:** opened once, in condition A.
- **The root file:** most runs re-`cat` it although it is already in context.
- **Network and `gh`:** never attempted.

### Where extra text hurt or helped

- **Cost:** more text cost more, about +21 % from C to A, with no score gain.
- **Branching:** condition A's process rules made 3 of 6 runs create a feature branch first (`git switch -c`). That behaviour is now enforced in CI rather than by prose.
- **Caveat:** the eval exercises single-ticket implementation only. User-only skills never enter context in such tasks, so the eval cannot reach them. Per the pre-registration, they are judged by usage evidence instead.

### Skill usage in this repo's Claude Code history

- **Used:** grilling, domain-modeling, tdd, pr, wayfinder, implement-spec, research, code-review, triage, codebase-design and retro. Devin history adds implement.
- **Kept as dependencies of those:** setup-matt-pocock-skills, to-spec, to-tickets, prototype.
- **Never used and referenced by no kept skill (20), deleted:** ask-matt, claude-handoff, diagnosing-bugs, git-guardrails-claude-code (superseded by `scripts/git-guard`), grill-me, grill-with-docs, handoff, improve-codebase-architecture, loop-me, migrate-to-shoehorn, scaffold-exercises, setup-pre-commit, setup-ts-deep-modules, teach, to-questionnaire, wait-what, wizard, writing-beats, writing-fragments, writing-shape.
- **Kept although unused:** writing-for-agents, because `/retro` loads it.

## 3. Follow-up rounds

### Round 2: Devin (`swe-2-flash-high`), void

Old text (O, `e4ee34a`) vs the new text (N) staged on this branch, 12 runs, with the model confirmed in the CLI log. 8 of 12 runs stopped to ask "should I proceed?" and wrote no code: 4 in O and 4 in N. That says nothing about the text, so the round was not repeated.

### Round 3: Opus, old vs new

| Setup | Replicate scores (0–20) | Median | Cache reads / run | Cache writes / run | Output / run | Cost of 6 runs |
|---|---|---|---|---|---|---|
| O: old (8.7 KB root, 37 skills) | 18, 18, 20 | 18 | 911 k | 53.5 k | 9.4 k | $4.95 |
| N: new (1.15 KB root, 17 skills) | 20, 17, 20 | 20 | 881 k | 44.9 k | 9.6 k | $4.52 |

- **Rule:** O did not beat N by 2 or more, so N ships. N's 2-point lead is within noise.
- **Tokens:** on Opus, N saved about 3 % of cache reads, 16 % of cache writes and 9 % of total cost. Output tokens were flat.
- **Compared with Sonnet:** Sonnet saved more. Setup A vs C read 17 % fewer cached tokens per run and cost 16 % less per run. C is the 0.8 KB root, slightly smaller than N.
- **Same behaviour as Sonnet:** no Opus run invoked a skill or spawned a subagent.

### Other tools

- **Antigravity (`agy` 1.5.28, Gemini Helium High).** Tested in a scratch repo. It reads `AGENTS.md`, discovers `.agents/skills/`, and runs `.agents/hooks.json`: git-guard blocked `git stash` with its reason. Antigravity fails open on a non-zero hook exit, so git-guard answers there with exit 0 and `{"decision": "deny"}`. It does not read `.claude/agents`; the skills that name a profile fall back to running the step inline. Gemini Neon is untested.
- **Any tool that runs git:** `.githooks/` (pre-push, pre-rebase, commit-msg) once `git config core.hooksPath .githooks` is set. Git has no hook for stash or reset, so those rely on git-guard (Claude Code, Antigravity) or the AGENTS.md line.

## 4. Applied

- **AGENTS.md** went from 8 771 to 1 150 bytes: condition C's root, the git-hooks setup step, and the `## Agent skills` block the tracker skills expect.
- **A \ B removed from context:**
  - The process and routing prose moved into the skills that run it: `/code-review`, `/pr`, `/implement-spec`, codebase-design, and `docs/agents/child-sessions.md`.
  - 15 unused skills were deleted, along with their `skills-lock.json` entries. 22 remain. Five of the 20 listed above were restored at the owner's request: grill-me, grill-with-docs, handoff, diagnosing-bugs and improve-codebase-architecture.
- **B \ C removed from context:** the domain pointers and invariants are no longer in the root file.
- **Deviation from the pre-registration:** `GLOSSARY.md`, `docs/adr/` and `docs/research/` stay as human records. They are product inputs (planner prompts, slice guard), they are cited by 37 source files, and README and CHANGELOG link to them. The eval shows they cost no context unless opened, and none was opened.
- **Rules became checks, not prose:**
  - `scripts/git-guard`, wired for Claude Code (`.claude/settings.json`) and Antigravity (`.agents/hooks.json`). It ignores quoted text, so commit messages and PR bodies can mention the blocked commands.
  - `.githooks/`: pre-push blocks pushes to main/develop and force-pushes, pre-rebase blocks rebases, commit-msg checks the `#<issue>:` subject.
  - `scripts/check-commits`: the same subject check, in CI.
  - `tests/test_repo_rules.py`: the closed dependency list, and no new untyped public functions.
  - `tests/test_devin_agents.py`: no dead profiles.
- **Not done:** branch protection on main and develop. It is a GitHub setting for the owner to turn on.
