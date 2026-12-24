# Changelog

All notable changes to k0ntrol are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Versioning: a stable release is `x.y.0`, and a patch release `x.y.z` with `z > 0` is unstable.

## [Unreleased]

### Fixed

- **Long agent runs reuse the provider's prompt cache.** Past 32k tokens k0 cleared a few old tool results before every call, which changed the start of the prompt each time, so little was billed at the cached price. It now waits until 252k, clears down to 40k in one go and then leaves the prompt alone. Haiku clears at 90k, before its price goes up, and a model with a smaller window at three quarters of it. Local models keep the 32k limit and clear down to 12k.
- **Encrypted reasoning no longer counts as context.** k0 counted OpenAI's sealed reasoning as text, so it cleared files the agent had just read while the context was still small, and the agent read them again.

## [0.1.2-unstable] - 2026-12-23

Modes and commands named after what they do, plus the Gemini API and MLX providers. Release notes: [docs/releases/0.1.2-unstable.md](docs/releases/0.1.2-unstable.md). Published on PyPI as `k0ntrol-cli` 0.1.2 (PyPI has no `-unstable` suffix) and tagged `v0.1.2`.

### Added

- **`product-research` mode** in `Shift+Tab`, which now visits `codebase-info`, `product-research`, `story-refinement` and `implement` ([#244](https://github.com/rubjpDev/k0ntrol/issues/244)).
- **Gemini API provider** (`gemini`) with a Google AI Studio key ([#242](https://github.com/rubjpDev/k0ntrol/issues/242)).
- **MLX provider** (`mlx`) for local models on Apple silicon, through a running `mlx_lm.server` ([#242](https://github.com/rubjpDev/k0ntrol/issues/242)).
- **Price estimates** for the Gemini models setup offers. Vertex runs use the same Gemini API prices ([#242](https://github.com/rubjpDev/k0ntrol/issues/242)).

### Changed

- **Modes and commands** say what they do: `/ask` is `/codebase-info`, `/research` is `/product-research` and `/plan` is `/story-refinement`. The old commands still work, but help and completion no longer list them ([#244](https://github.com/rubjpDev/k0ntrol/issues/244)).
- **The `chatty` agent** is `codebase-info`. An `agents.chatty` config key is read as `agents.codebase-info`, so existing configs keep working. `/klog` lists past `chatty` spend separately ([#244](https://github.com/rubjpDev/k0ntrol/issues/244)).
- **PLANNER's "Q&A" rounds** are called story refinement, in `/triage` and Map decision tickets too ([#244](https://github.com/rubjpDev/k0ntrol/issues/244)).
- **Vertex setup** asks for the Google Cloud project and location, offers current Gemini models, and points to `gcloud auth application-default login` instead of asking for a key ([#242](https://github.com/rubjpDev/k0ntrol/issues/242)).
- **The `google` extra** needs `langchain-google-genai` 4.6.1 or newer ([#242](https://github.com/rubjpDev/k0ntrol/issues/242)).

### Fixed

- **Google rate limits and server errors** are retried instead of stopping the run ([#242](https://github.com/rubjpDev/k0ntrol/issues/242)).
- **Mixed Google environments** are refused with the fix, instead of sending Gemini calls to Vertex or Vertex calls to a Gemini key ([#242](https://github.com/rubjpDev/k0ntrol/issues/242)).
- **LM Studio calls** show a cost of 0 instead of an unknown one ([#242](https://github.com/rubjpDev/k0ntrol/issues/242)).
- **Missing-extra hints** name the PyPI package, `k0ntrol-cli` ([#242](https://github.com/rubjpDev/k0ntrol/issues/242)).

## [0.1.1-unstable] - 2026-12-16

A polish pass on the 0.1.0 UI and wording, tracked in [#218](https://github.com/rubjpDev/k0ntrol/issues/218). Release notes: [docs/releases/0.1.1-unstable.md](docs/releases/0.1.1-unstable.md). Published on PyPI as `k0ntrol-cli` 0.1.1 (PyPI has no `-unstable` suffix) and tagged `v0.1.1`.

### Added

- **PyPI package** `k0ntrol-cli`: `uv tool install "k0ntrol-cli[openai]"` installs k0 without cloning the repo. PyPI refuses the name `k0ntrol` as too close to `kontrol`. Pushing a release tag publishes it through PyPI Trusted Publishing ([#224](https://github.com/rubjpDev/k0ntrol/issues/224)).
- **Light terminal palette** and a `ui.theme` setup question; `TERM=dumb` gets an ASCII front ([#230](https://github.com/rubjpDev/k0ntrol/issues/230)).
- **Group picker for Mem.md proposals:** two or more pending proposals are offered together as approve all, reject all or pick some, in the UI and in the plain session ([#181](https://github.com/rubjpDev/k0ntrol/issues/181)).
- **Fuller shortcuts list,** opened at once by `?` on an empty prompt ([#227](https://github.com/rubjpDev/k0ntrol/issues/227)).

### Changed

- **Run output names the work:** the header shows the issue and title instead of the branch, the done line prints the PR URL and `/plan`'s published issues, and expected `.k0-mem` denials collapse to one dim line per run ([#228](https://github.com/rubjpDev/k0ntrol/issues/228)).
- **Help, doctor and `/status`** say what k0 will do: the REPL, the route, the effort sent and the `gh` login ([#227](https://github.com/rubjpDev/k0ntrol/issues/227)).
- **Gates and prompts** say what each answer does ([#229](https://github.com/rubjpDev/k0ntrol/issues/229)).
- **Agent prompts** say what good output looks like ([#217](https://github.com/rubjpDev/k0ntrol/issues/217)).
- **Setup suggests pytest** only when `pyproject.toml` declares it (project, optional or group dependencies) or `uv.lock` lists it. `setup.cfg` or `pytest.ini` alone no longer suggest it ([#227](https://github.com/rubjpDev/k0ntrol/issues/227)).

### Fixed

- **Fetch** never prompts and gives up after 60 s, with a spinner while it runs ([#228](https://github.com/rubjpDev/k0ntrol/issues/228)).
- **PLANNER and RESEARCHER** lose `web_search` when no search is configured ([#228](https://github.com/rubjpDev/k0ntrol/issues/228)).

## [0.1.0] - 2026-11-24

The first stable release. k0 moves from a single-pass pipeline to a LangGraph workflow: plan with a human, build one ticket at a time test-first, review twice, and let the human merge. Release evidence: [docs/releases/0.1.0.md](docs/releases/0.1.0.md).

### Added

- **Workflow graph** on LangGraph ([ADR 0002](docs/adr/0002-agents-run-as-a-langgraph-workflow-graph.md)). Code routes between agents, gates are code or the human, every agent run starts with fresh context, and k0 never merges.
- **Agent roster.** PLANNER, RESEARCHER, IMPLEMENTER, REVIEWER and CHATTY each have a tool allowlist enforced in code, and VALIDATOR is a code gate ([ADR 0001](docs/adr/0001-validator-is-a-code-gate-and-agents-get-run-tests-not-a-shell.md)) ([#135](https://github.com/rubjpDev/k0ntrol/pull/135), [#145](https://github.com/rubjpDev/k0ntrol/pull/145)).
- **`/plan`:** Q&A rounds with recommended answers, a question-limit gate, spec and ticket gates, and specs and tickets published on GitHub with blocking links ([ADR 0012](docs/adr/0012-work-is-planned-on-the-tracker-as-a-spec-and-its-tickets.md)) ([#153](https://github.com/rubjpDev/k0ntrol/pull/153), [#156](https://github.com/rubjpDev/k0ntrol/pull/156), [#161](https://github.com/rubjpDev/k0ntrol/pull/161), [#163](https://github.com/rubjpDev/k0ntrol/pull/163)).
- **`/research`:** charts a Map of decision tickets and works them through RESEARCHER, PLANNER or the human, and `/plan #<map>` turns a decided Map into a spec ([#154](https://github.com/rubjpDev/k0ntrol/pull/154), [#157](https://github.com/rubjpDev/k0ntrol/pull/157), [#162](https://github.com/rubjpDev/k0ntrol/pull/162)).
- **`/implement #<ticket>`:** builds on a ticket branch to a draft PR, and REVIEWER posts separate Conventions and Contract reviews before the review gate ([#152](https://github.com/rubjpDev/k0ntrol/pull/152), [#155](https://github.com/rubjpDev/k0ntrol/pull/155), [#160](https://github.com/rubjpDev/k0ntrol/pull/160)).
- **`/implement <task>`:** works in the working tree with a seam gate and a diff gate ([#146](https://github.com/rubjpDev/k0ntrol/pull/146), [#170](https://github.com/rubjpDev/k0ntrol/pull/170), [#171](https://github.com/rubjpDev/k0ntrol/pull/171)).
- **Red-to-green slice guard:** IMPLEMENTER's write tools refuse code before a failing test and tests while one is failing, and a red slice escalates to a human recovery gate ([ADR 0011](docs/adr/0011-one-implementer-builds-red-to-green-slices-under-a-code-guard.md), [ADR 0015](docs/adr/0015-a-red-slice-escalates-to-a-human-recovery-gate.md)) ([#136](https://github.com/rubjpDev/k0ntrol/pull/136), [#184](https://github.com/rubjpDev/k0ntrol/pull/184)).
- **`/triage #<issue>`:** labels a raw issue and posts an agent brief, and untrusted issues are refused with a next step ([#157](https://github.com/rubjpDev/k0ntrol/pull/157), [#186](https://github.com/rubjpDev/k0ntrol/pull/186)).
- **REPL modes:** Chat, Plan and Implement, cycled with Shift+Tab, with a bare `#42` running `/implement #42` ([#164](https://github.com/rubjpDev/k0ntrol/pull/164)).
- **Providers** through LangChain: Anthropic, OpenAI, Amazon Bedrock, Ollama, OpenRouter and Google Vertex, each an optional install extra ([ADR 0004](docs/adr/0004-providers-replace-the-cursor-backend.md), [ADR 0008](docs/adr/0008-the-0-1-0-runtime-dependencies-and-provider-extras.md)).
- **Network tools for PLANNER and RESEARCHER only:** `fetch_url` and `web_search` through Brave ([ADR 0013](docs/adr/0013-planner-and-researcher-get-read-only-network-tools.md)) ([#143](https://github.com/rubjpDev/k0ntrol/pull/143)).
- **Provider-native web search,** opt-in with `search.native: true`: OpenAI's built-in search and Anthropic's server search, capped per call. A model that can't search warns and runs without search, never falling back to Brave ([ADR 0017](docs/adr/0017-planner-and-researcher-can-use-the-providers-own-web-search.md)) ([#195](https://github.com/rubjpDev/k0ntrol/pull/195), [#210](https://github.com/rubjpDev/k0ntrol/pull/210)).
- **Run accounting:** one JSONL event per model call, a per-run cost line, read-only Reflect proposals after rough runs, and the `/klog` HTML report ([#169](https://github.com/rubjpDev/k0ntrol/pull/169), [#172](https://github.com/rubjpDev/k0ntrol/pull/172)).
- **Trusted App logins:** a `trusted_authors` list lets GitHub App identities round-trip their own artifacts ([ADR 0016](docs/adr/0016-repo-configured-app-logins-join-the-trusted-authors.md)) ([#188](https://github.com/rubjpDev/k0ntrol/pull/188)).

### Changed

- **OpenAI is the default provider.** The shipped defaults use `gpt-6.1-terra` for PLANNER, RESEARCHER and REVIEWER, and `gpt-6-luna` for IMPLEMENTER, CHATTY and the helpers. Setup offers OpenAI first.
- **Setup and `k0 doctor`:** OpenAI defaults to the Responses API, effort options keep a fixed order, a missing key prints one line, and a fresh home gets a set-up hint ([#206](https://github.com/rubjpDev/k0ntrol/pull/206)).
- **RESEARCHER** shares the strong model with PLANNER and REVIEWER, and IMPLEMENTER gets its own setup question ([#212](https://github.com/rubjpDev/k0ntrol/pull/212)).
- **Preflight** checks only the services a command uses ([#185](https://github.com/rubjpDev/k0ntrol/pull/185)).
- **Done gate:** the CI gate, `./scripts/check`, is the done gate, and the suite runs in parallel ([ADR 0009](docs/adr/0009-the-suite-runs-in-parallel-and-the-tdd-loop-runs-only-the-tests-in-play.md), [ADR 0014](docs/adr/0014-the-done-gate-is-the-ci-gate.md)).

### Removed

- **`/fast` and `/full`,** replaced by `/plan` and `/implement` ([#165](https://github.com/rubjpDev/k0ntrol/pull/165)).
- **The `spec`, `tester` and `coder` agent keys.** Config that still uses them fails with a message naming `planner` and `implementer` ([#166](https://github.com/rubjpDev/k0ntrol/pull/166)).
- **LM Studio** from the setup menu. A hand-written LM Studio config still loads.

### Fixed

- **Run safety:** pickers ignore keys typed before they open, the review gate lists every file that will be pushed (the refreshed knowledge graph in its own commit), and Ctrl-C pauses a run instead of failing it ([#207](https://github.com/rubjpDev/k0ntrol/pull/207)).
- **Output:** `/ask` renders its answer as one block, `/research` stops at its Map gate, `NO_COLOR` is honoured everywhere, and klog shows run status and prices correctly ([#208](https://github.com/rubjpDev/k0ntrol/pull/208)).
- **Private run files** stay out of k0's commits and pushes, a malformed test can recover under a human decision, and a missing or refused review can't mark a PR ready ([#184](https://github.com/rubjpDev/k0ntrol/pull/184)).
- **Resume:** a reviewed change resumes at its reviews and is never re-implemented ([#189](https://github.com/rubjpDev/k0ntrol/pull/189)).
- **Retries:** Bedrock timeouts and transport breaks retry as transient errors ([#187](https://github.com/rubjpDev/k0ntrol/pull/187)).
- **Config:** output-token caps such as `max_tokens` are no longer refused as secrets ([#198](https://github.com/rubjpDev/k0ntrol/pull/198)).
- **Tests** never read the developer's real home config or credentials ([#201](https://github.com/rubjpDev/k0ntrol/pull/201)).

### Security

- **Tool safety** relies on process hygiene and code guards ([ADR 0006](docs/adr/0006-tool-safety-is-process-hygiene-and-code-guards-not-a-sandbox.md)). Test runs get a scrubbed environment, path guards resolve symlinks and skip ignored files, tracker content is trusted only from repo members, and a CI gate holds back any push that changes `.github/`. Agent-written code runs as you, with no OS sandbox.

### Known limitations

- **GitHub is the only tracker.** GitLab, Linear and Jira are marked "coming soon" in setup.
- **UI polish** from the 0.1.0 pass is tracked for 0.1.1 in [#215](https://github.com/rubjpDev/k0ntrol/issues/215).

[Unreleased]: https://github.com/rubjpDev/k0ntrol/compare/v0.1.2...HEAD
[0.1.2-unstable]: https://github.com/rubjpDev/k0ntrol/releases/tag/v0.1.2
[0.1.1-unstable]: https://github.com/rubjpDev/k0ntrol/releases/tag/v0.1.1
[0.1.0]: https://github.com/rubjpDev/k0ntrol/releases/tag/v0.1.0
