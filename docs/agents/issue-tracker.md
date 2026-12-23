# Issue tracker: Linear

Issues and specs for this repo live in Linear, in the `k0ntrol` team (ID prefix `K0`). The workspace's other teams belong to other products. Code, branches, pull requests and CI stay on GitHub (`rubjpDev/k0ntrol`), through the `gh` CLI. Issues up to #244 are on GitHub as history; open no new ones there.

Work starts from a Linear issue. Use one issue per branch and pull request, and commit with `<issue>: <what>`, where `<issue>` is the Linear ID (`K0-12: add x`). `.githooks/commit-msg` and CI enforce it.

Do every issue operation through the Linear MCP tools (the Linear connector, or `https://mcp.linear.app/mcp`). If its tools are missing from your session, stop and ask the human to connect it; never fall back to GitHub Issues.

k0's own `/triage #<issue>`, `/implement #<issue>` and `/product-research` commands only support GitHub Issues, so they do not work on this repo's tickets. Use the contributor skills (`/to-spec`, `/to-tickets`, `/triage`, `/implement`, `/implement-spec`, `/wayfinder`).

## Issue titles

Every issue created for product work carries exactly one title prefix. The prefix says what kind of issue it is. The rest of the title is the outcome, in English.

### Spec

The spec is the parent issue that holds the sub-issues. Title it:

`[MVP - <version>] <title>`

Example: `[MVP - 0.1.0] Agents on LangGraph`

`<version>` is `major.minor.patch` (`0.1.0`). A release file named `0.1.0-unstable.md` still titles the spec `[MVP - 0.1.0]`. Take the version from the human, or from the release already named in the conversation (`docs/releases/`). Keep the spaces around the hyphen, and close the bracket against the version: `[MVP - 0.1.0]`.

### Tickets and small tasks

A sub-issue of a spec, and a small task filed on its own, starts with one of these. Choose the prefix when you create the issue.

- `[FEATURE] <title>` — new behaviour a user of k0ntrol can observe.
- `[CHORE] <title>` — work that keeps the repo healthy and leaves observable behaviour unchanged: tooling, docs, refactor, dependencies, process.
- `[BUG] <title>` — something that should already work and does not.

### Proof of concept

A proof of concept is its own issue, separate from a spec and from a ticket:

`[PoC] <title>`

Use it for an experiment whose job is to learn whether an approach holds, before that approach becomes a spec or a ticket.

### Shape

- One prefix per title. A spec is only `[MVP - x.y.z]`. A ticket is only `[FEATURE]`, `[CHORE]`, or `[BUG]`. A proof of concept is only `[PoC]`.
- Capitalisation is fixed: `MVP`, `FEATURE`, `CHORE`, `BUG`, `PoC`.
- Wayfinder maps and their child tickets keep the titles and labels in [Wayfinding operations](#wayfinding-operations).

The title is done when the Linear issue title matches one of these shapes.

## Ticket body

The title says what kind of issue it is; the body settles what the implementer should not have to invent.

- **Design decisions**: required on every ticket that adds or changes state, filesystem, or rollback behaviour. The section either names the mechanism, or lists each open question as a stop-and-ask point for the implementer to raise before writing code.
- **Entry-point acceptance tests**: every ticket lists an acceptance test for each entry point it touches: `start`, `resume`, `abandon`, and, for working-tree paths, a dirty start.

A ticket missing either is not `ready-for-agent`.

## Conventions

- **Create an issue**: in the `K0` team, with a Markdown description. Set the title from [Issue titles](#issue-titles).
- **Read an issue**: fetch it by ID (`K0-12`), asking for its description, labels, relations and comments; the default result may leave some out.
- **List issues**: filter by team, label and status. To list the sub-issues of one parent, fetch the parent with its sub-issues.
- **Sub-issue**: set the parent when you create the issue.
- **Comment, label, change status**: on the issue. Write tools may want its UUID instead of `K0-12`; reading the issue returns it. Add or remove single labels where the tool allows it; if it only sets the whole list, send the ones to keep as well.
- **Close**: comment, then move the issue to Done, to Canceled when it will not be done, or to Duplicate.

## Pull requests

Open PRs on GitHub with `gh pr create`, to `develop`. Name the branch `<issue>-<slug>` with the ID in lower case (`k0-12-add-x`), and put `Closes K0-12` in the body, one line per issue the PR closes. With Linear's GitHub integration on, that links the PR and moves the issue to Done when it merges. Without it, link the PR in a comment and move the issue by hand after the merge.

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external PRs as feature requests; `/triage` reads this flag.)_

A bare `#42` is a GitHub pull request or an old GitHub issue, never a Linear issue.

## When a skill says "publish to the issue tracker"

Create a Linear issue.

## When a skill says "fetch the relevant ticket"

Read the Linear issue and its comments.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a single issue with **child** issues as tickets.

- **Map**: a single issue labelled `wayfinder:map`, holding the Notes / Decisions-so-far / Fog body.
- **Child ticket**: a sub-issue of the map. Labels: `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`). Once claimed, the ticket is assigned to the driving dev.
- **Blocking**: Linear's native "blocked by" relation, set with the issue UUIDs. A ticket is unblocked when every blocker is Done, Canceled or Duplicate.
- **Frontier query**: fetch the map with its sub-issues, each with status, assignee and relations; keep the open ones and drop any with an open blocker or an assignee; first in map order wins.
- **Claim**: assign the issue to the driving dev, the session's first write.
- **Resolve**: comment the answer, move the issue to Done, then append a context pointer (gist + link) to the map's Decisions-so-far.
- **Research notes**: research tickets save their findings in `docs/research/<topic>.md` and link it from the resolution comment.
